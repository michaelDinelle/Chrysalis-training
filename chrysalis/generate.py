"""Text generation from a checkpoint on CUDA, a Mac (MPS) or a CPU: load the weights, run the prompt once (prefill),
then decode one token at a time, each layer's state carried in a Cache (chrysalis/model.py).

  python -m chrysalis.generate checkpoints/b-chrysalis/step_0002000 "The capital of France is" [--max-tokens 64]
"""
import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

from chrysalis.model import Cache, Config, Model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def load(path, dev=None):
    """(model, meta) from a checkpoint directory (meta.json + model.safetensors), ready to generate. The linear layers'
    weights are stored in bf16: they only ever enter bf16 matmuls under autocast, so the outputs are the same as with
    the fp32 masters, without casting every weight at every step. Everything else stays fp32."""
    meta = json.load(open(os.path.join(path, "meta.json")))
    cfg = {k: tuple(v) if isinstance(v, list) else v for k, v in meta["config"].items()}
    cfg["tokenizer"] = os.path.join(ROOT, cfg["tokenizer"])  # the checkpoint stores it relative to the repo
    model = Model(Config(**cfg))
    model.load_state_dict(load_file(os.path.join(path, "model.safetensors")))
    for m in model.modules():
        if isinstance(m, torch.nn.Linear):
            m.weight.data = m.weight.data.to(torch.bfloat16)
    return model.to(dev or device()).eval(), meta


def compiled(model):
    """(prompt step, decoding step), kept on the model. Decoding is Model.decode compiled once: every shape is static,
    so torch.compile fuses the ~9,000 ops eager PyTorch launches per token into a few hundred kernels (a Mac is
    dispatch-bound: 24 -> 5.6 ms per token, 635M model). Prompts run eagerly in fixed-size chunks (Model.chunk): one
    shape, so the Mac builds its kernels once instead of for every prompt length (250-550 ms each)."""
    if not hasattr(model, "_compiled"):
        model._compiled = model.chunk, torch.compile(model.decode, dynamic=False)
    return model._compiled


def prefill(chunk, ids, cache):
    """The prompt in fixed-size chunks, the last one padded; returns the logits after its last token."""
    C, dev = Cache.CHUNK, ids.device
    for s in range(0, len(ids), C):
        n = min(C, len(ids) - s)
        x = torch.cat([ids[s:s + n], ids.new_zeros(C - n)])
        logits = chunk(x, torch.arange(cache.pos, cache.pos + C, device=dev), torch.tensor([n], device=dev), cache)
        cache.pos += n
    return logits[-1]


def warm(model):
    """Build both steps' kernels now (a two-chunk prompt, then one token), so no request waits for them."""
    dev = next(model.parameters()).device
    cache, (chunk, one) = Cache(len(model.blocks)), compiled(model)
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16):
        prefill(chunk, torch.arange(1, Cache.CHUNK + 4, device=dev), cache)
        one(torch.tensor([4], device=dev), torch.tensor([cache.pos], device=dev), cache)


def tokenizer():
    return Tokenizer.from_file(os.path.join(ROOT, "tokenizer/tokenizer.json"))  # adds <|bos|> in front, as in training


def top_p_top_k(logits, top_p, top_k):
    """Logits with every token outside the top-k and outside the top-p nucleus set to -inf (k = 0, p = 1: no limit)."""
    if top_k > 0:
        kth = logits.topk(min(top_k, logits.shape[-1])).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p < 1.0:
        s, order = logits.sort(descending=True)
        p = s.softmax(-1)
        drop = (p.cumsum(-1) - p) >= top_p  # the more likely tokens before this one already reach p
        logits = logits.masked_fill(torch.zeros_like(drop).scatter(-1, order, drop), float("-inf"))
    return logits


@dataclass
class Sampling:
    temperature: float = 0.8  # 0 = always the most likely token
    top_p: float = 0.95
    top_k: int = 50
    max_tokens: int = 200
    seed: int | None = None
    stop: list[str] = field(default_factory=list)
    alternatives: int = 5  # most likely tokens reported with each step


@dataclass
class Step:
    token: int
    text: str  # the text this token completes; empty while a multi-byte character is still incomplete
    prob: float  # the model's probability for the chosen token, before temperature, top-p and top-k
    top: list[tuple[str, float]]  # the most likely tokens at this step, with their probabilities
    finish: str | None = None  # "stop": a stop string or the end of the text; "length": max_tokens reached


def generate(model, tok, prompt, s: Sampling):
    """Yields a Step per generated token: the first after the prompt's prefill, then one per decoding step."""
    dev = next(model.parameters()).device
    rng = torch.Generator().manual_seed(s.seed if s.seed is not None else int(time.time_ns() % 2**31))
    cache, out, shown = Cache(len(model.blocks)), [], ""
    ids = torch.tensor(tok.encode(prompt).ids[-(cache.max_len - 1):], device=dev)  # the context holds max_len tokens
    chunk, one = compiled(model)
    bos = tok.token_to_id("<|bos|>")
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16):
        logits = prefill(chunk, ids, cache).float().cpu()  # sampling runs on the CPU: one copy per token
        for i in range(s.max_tokens):
            probs = logits.softmax(-1)
            if s.temperature <= 0:
                choice = int(probs.argmax())
            else:
                p = top_p_top_k(logits / s.temperature, s.top_p, s.top_k).softmax(-1)
                choice = int(torch.multinomial(p, 1, generator=rng))
            top = probs.topk(s.alternatives)
            alts = [(tok.decode([int(t)], skip_special_tokens=False), float(v)) for v, t in zip(top.values, top.indices)]
            full_ctx = cache.pos + 1 >= cache.max_len
            finish = "stop" if choice == bos else "length" if i == s.max_tokens - 1 or full_ctx else None  # <|bos|>: a new document
            text = ""
            if choice != bos:
                out.append(choice)
                full = tok.decode(out)
                if not full.endswith("�"):  # hold back half a UTF-8 character until the rest arrives
                    text, shown = full[len(shown):], full
                    hit = min((shown.find(x) for x in s.stop if x and x in shown), default=-1)
                    if hit >= 0:  # cut at the stop string and end
                        text, finish = text[:max(0, len(text) - (len(shown) - hit))], "stop"
            yield Step(choice, text, float(probs[choice]), alts, finish)
            if finish:
                return
            logits = one(torch.tensor([choice], device=dev), torch.tensor([cache.pos], device=dev), cache)[-1].float().cpu()
            cache.pos += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("prompt")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    model, meta = load(args.ckpt)
    tok = tokenizer()
    print(f"step {meta['step']} on {device()}, loaded in {time.time() - t0:.1f}s\n\n{args.prompt}", end="", flush=True)
    t0, first, n = time.time(), None, 0
    for st in generate(model, tok, args.prompt, Sampling(args.temperature, max_tokens=args.max_tokens, seed=args.seed)):
        first, n = first or time.time() - t0, n + 1
        print(st.text, end="", flush=True)
    rate = (n - 1) / max(1e-9, time.time() - t0 - first)
    print(f"\n\n{n} tokens · first after {first * 1000:.0f} ms · then {rate:.1f} tokens/s", file=sys.stderr)


if __name__ == "__main__":
    main()
