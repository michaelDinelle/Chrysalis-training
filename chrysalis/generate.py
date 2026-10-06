"""Text generation from a checkpoint on CUDA, a Mac (MPS) or a CPU: load the weights, run the prompt once (prefill),
then decode one token at a time, each layer's state carried in a Cache (chrysalis/model.py).

  python -m chrysalis.generate checkpoints/chrysalis-1/step_0002000 "The capital of France is" [--max-tokens 64]
"""
import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from chrysalis.model import Cache, Config, Model, Seq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def load(path, dev=None):
    """(model, meta) from a checkpoint directory (meta.json + model.safetensors), ready to generate. Learnable
    multipliers and the PC layer merge into their matrices (Model.merge). The linear layers' weights are stored in bf16:
    they only ever enter bf16 matmuls under autocast, so the outputs are the same as with the fp32 masters, without
    casting every weight at every step. Everything else stays fp32."""
    meta = json.load(open(os.path.join(path, "meta.json")))
    cfg = {k: tuple(v) if isinstance(v, list) else v for k, v in meta["config"].items()}
    cfg["tokenizer"] = os.path.join(ROOT, cfg["tokenizer"])  # the checkpoint stores it relative to the repo
    model = Model(Config(**cfg))
    model.load_state_dict(load_file(os.path.join(path, "model.safetensors")))
    model.merge()
    for m in model.modules():
        if isinstance(m, torch.nn.Linear):
            m.weight.data = m.weight.data.to(torch.bfloat16)
    model = model.to(dev or device()).eval()
    for m in model.moes:  # the bf16 expert weights, which compiled steps read but don't refresh
        m.sync()
    return model, meta


def compiled(model):
    """(prompt step, first draw, decoding step + draw), compiled once per model. Every shape is static, so torch.compile
    fuses the ~9,000 ops eager PyTorch launches per token into a few hundred kernels: a Mac is dispatch-bound (M4 Max,
    635M model: a decoding step 24 -> 5.6 ms, a 64-token prompt chunk 43 -> 23 ms). The sampler (draw) runs in the same
    graph as the decoding step. Prompts run in chunks of a few fixed sizes (Cache.CHUNKS), the last one padded."""
    if not hasattr(model, "_compiled"):
        # Every checkpoint compiles its own steps, and torch.compile keeps 8 versions of a function by default (then
        # runs it eagerly): room for ~30 checkpoints in one server.
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        step = lambda idx, pos, cache, *a: draw(model.decode(idx, pos, cache)[-1].float(), *a)  # noqa: E731
        model._compiled = tuple(torch.compile(f, dynamic=False) for f in (model.chunk, draw, step))
    return model._compiled


def prefill(chunk, ids, cache, model=None):
    """The prompt in fixed-size chunks: 256 tokens while more than 128 remain, then 64 (one shape per size, so each is
    compiled once), the last one padded. Returns the logits after the prompt's last token. A LIFT model prefills as it
    scores, refined once (Model.refine): a first pass over the whole prompt gives each row's prediction, which the
    chunks read; decoding then feeds each step's own (Cache.lift), from these logits on."""
    s, dev, preds = 0, ids.device, None
    if model is not None and model.lift is not None:
        cu = torch.tensor([0, len(ids)], device=dev)
        seq = Seq(cu.int(), cu, torch.arange(len(ids), device=dev), len(ids), cu_cpu=cu.cpu())
        model.refine(ids, seq)
        preds, cache.lift = seq.lift, tuple(t.new_zeros(1, t.shape[1]) for t in seq.lift)
    while s < len(ids):
        C = 256 if len(ids) - s > 128 else 64
        n = min(C, len(ids) - s)
        x = torch.cat([ids[s:s + n], ids.new_zeros(C - n)])
        lift = None
        if preds is not None:  # the first pass's, also across chunks (a chunk leaves its own last prediction)
            for a, t in zip(cache.lift, preds):
                a.copy_(t[s - 1:s] if s else torch.zeros_like(a))
            lift = tuple(F.pad(t[s:s + n], (0, 0, 0, C - n)) for t in preds)
        pos = torch.arange(cache.pos, cache.pos + C, device=dev)
        logits = chunk(x, pos, torch.tensor([n], device=dev), cache, lift)
        cache.pos, s = cache.pos + n, s + n
    return logits[-1]


def warm(model, tok=None):
    """Compile every step now, so no request waits. A prompt chunk compiles once per size and per cache state (a fresh
    cache has fewer entries): a 581-token prompt runs chunks of 256 (fresh), 256, 64 and 64; a short one, 64 (fresh).
    Then decoding."""
    tok = tok or tokenizer()
    for prompt in ("".join(map(str, range(230))), "Hi"):  # one token per digit
        for _ in generate(model, tok, prompt, Sampling(max_tokens=2, stop_loops=False)):
            pass


def tokenizer(path=None):
    """A checkpoint's tokenizer (its config's path, e.g. model.c.tokenizer), by default Chrysalis 1-4's; it adds
    <|bos|> in front, as in training."""
    from chrysalis.tok import load

    return load(path or os.path.join(ROOT, "tokenizer/tokenizer.json"))


@dataclass
class Sampling:
    """One request's sampler. The chain, in this order: repetition penalties (DRY, presence, frequency) -> top-n-sigma ->
    temperature -> top-k -> top-p -> min-p -> eta -> draw. Every filter keeps the most likely token; 0 (top-p: 1) turns
    a filter off. The defaults are PRESETS["faithful"]. Evidence and sources: research/09-sampling.md."""
    temperature: float = 1.0  # 0 = always the most likely token. Below ~0.9 base models loop (Holtzman et al. 2020)
    top_p: float = 0.98
    top_k: int = 0
    min_p: float = 0.0  # keep tokens with p >= min_p * p_max, after temperature (Nguyen et al. 2025)
    top_n_sigma: float = 0.0  # keep logits within n standard deviations of the top one, before temperature (Tang et al. 2025)
    eta: float = 0.0  # eta-sampling (Hewitt et al. 2022): cut tokens below min(eta, sqrt(eta) * e^-entropy)
    presence_penalty: float = 0.0  # OpenAI's: logit -= presence * [count > 0] + frequency * count, over generated tokens
    frequency_penalty: float = 0.0
    dry_multiplier: float = 0.0  # DRY: penalize a token that would extend a verbatim repeat of the context (p-e-w 2024)
    dry_base: float = 1.75
    dry_allowed_length: int = 2
    stop_loops: bool = True  # end when a phrase repeats 3 times in a row over 24+ tokens
    max_tokens: int = 200
    seed: int | None = None
    stop: list[str] = field(default_factory=list)


# Measured on the final checkpoint (eval/sampling.py, research/09-sampling.md). faithful: the model's own
# distribution minus its least likely 2%, the closest to human text (perplexity, repetition, diversity), no loops.
# (The right cut shrank as the model trained: 0.95 suited step 3,250.)
# creative: flatter among the plausible tokens (temperature 1.5, cut by top-n-sigma 2, which temperature doesn't move)
# and never a verbatim repeat (DRY): human-level perplexity, more diverse than human text, never stuck in a loop.
PRESETS = {"faithful": dict(temperature=1.0, top_p=0.98),
           "creative": dict(temperature=1.5, top_p=1.0, top_n_sigma=2.0, dry_multiplier=0.8)}


@dataclass
class Step:
    token: int
    text: str  # the text this token completes; empty while a multi-byte character is still incomplete
    prob: float  # the model's probability for the chosen token, before any penalty or filter
    top: list[tuple[str, float]]  # the 5 most likely tokens at this step, with their probabilities
    finish: str | None = None  # "stop": stop string or end of text; "length": max_tokens; "loop": stop_loops caught one


ALTERNATIVES, DRY_REACH = 5, 50  # DRY_REACH: the longest repeat DRY measures (its reference implementation's cap)


def draw(logits, prm, counts, ctx, n, brk, u):
    """The sampler on the device, so the next decoding step can start before the CPU has seen this token. Fixed shapes:
    one compiled graph serves every setting. logits [V] fp32; prm [11] (params()); counts [V]: times each token was
    generated; ctx [L], n []: the context so far, which DRY reads; brk [V]: DRY's sequence breakers; u [V]: uniform
    noise. Appends the token to ctx and counts. Returns (out: the token, its probability under the model, the 5 most
    likely tokens' probabilities and ids; the token [1]; its position [1])."""
    x = chain(logits, prm, counts, dry(ctx, n, brk, *prm[8:].unbind()))
    gumbel = -(-u.log()).log()  # Gumbel-max: argmax(x + gumbel) is an exact draw from softmax(x)
    choice = torch.where(prm[0] > 0, x + gumbel, x).argmax()  # greedy at temperature 0
    counts.index_put_((choice.view(1),), torch.ones(1, device=counts.device), accumulate=True)
    at = n.clone()
    ctx.index_put_((at.view(1),), choice.view(1))
    n.add_(1)
    raw = logits.softmax(-1)
    top = raw.topk(ALTERNATIVES)
    out = torch.cat([choice.float().view(1), raw.gather(0, choice.view(1)), top.values, top.indices.float()])
    return out, choice.view(1), at.view(1)


def chain(logits, prm, counts, dry_penalty):
    """Penalties, then the filters in order; returns the logits to draw from, -inf where cut. A filter that is off has a
    neutral parameter (params()), and every filter keeps the most likely token."""
    T, k, top_p, min_p, eta, n_sigma, presence, frequency = prm[:8].unbind()
    neg = torch.tensor(float("-inf"), device=logits.device)
    x = logits - frequency * counts - presence * (counts > 0).float() - dry_penalty
    x = torch.where(x >= x.max() - n_sigma * x.std(correction=0), x, neg)  # top-n-sigma: before temperature, so what it
    x = x / T.clamp(min=1e-4)  # keeps doesn't depend on temperature
    xs, order = x.sort(descending=True)  # top-k, then top-p over what top-k kept
    xs = torch.where(torch.arange(x.shape[0], device=x.device) < k, xs, neg)
    ps = xs.softmax(-1)
    xs = torch.where(ps.cumsum(-1) - ps < top_p, xs, neg)  # the tokens before this one haven't reached top-p yet
    x = torch.full_like(x, float("-inf")).scatter(0, order, xs)
    p = x.softmax(-1)  # min-p
    x = torch.where(p >= min_p * p.max(), x, neg)
    p = x.softmax(-1)  # eta: the cut falls as entropy rises
    h = -(p * p.clamp(min=1e-30).log()).sum()
    return torch.where((p >= torch.minimum(eta, eta.sqrt() * (-h).exp())) | (p == p.max()), x, neg)


def dry(ctx, n, brk, mult, base, allowed):
    """DRY ("Don't Repeat Yourself", p-e-w; text-generation-webui #5677, llama.cpp), over the whole context: a token
    that would extend a verbatim repeat of m >= `allowed` tokens loses mult * base^(m - allowed) from its logit.
    Repeats don't run across sequence breakers, and a breaker is never penalized. Returns the penalties [V]."""
    L, R, dev = ctx.shape[0], DRY_REACH, ctx.device
    i, back = torch.arange(L, device=dev), torch.arange(R, device=dev)
    pad = torch.cat([ctx.new_full((R,), -1), ctx])  # pad[R + j] = ctx[j]; -1 (no token) before the start
    end = n - 1 - back  # the context's last tokens, newest first
    tail = pad[R + end]
    same = (pad[R + i[None, :] - back[:, None]] == tail[:, None]) & (end >= 0)[:, None] & ~brk[tail.clamp(min=0)][:, None]
    run = torch.cat([same, same.new_zeros(1, L)]).int().argmin(0)  # how far the match ending at each position reaches
    nxt = torch.cat([ctx[1:], ctx[:1]])  # the token that followed it
    run = torch.where((i < n - 1) & ~brk[nxt], run, 0)
    m = torch.zeros(brk.shape[0], dtype=run.dtype, device=dev).scatter_reduce(0, nxt, run, "amax")
    return torch.where(m >= allowed, (mult * base ** (m - allowed)).clamp(max=1e4), 0)  # 1e4: a ban, still finite


def params(s, vocab, dev):
    """The prm tensor draw() takes, with every filter that is off made neutral. DRY is off unless multiplier > 0 and
    base >= 1, as in llama.cpp."""
    dry_on = s.dry_multiplier > 0 and s.dry_base >= 1
    return torch.tensor([s.temperature, s.top_k if s.top_k > 0 else vocab, s.top_p if 0 < s.top_p < 1 else 2.0,
                         min(s.min_p, 1.0), max(s.eta, 0.0), s.top_n_sigma if s.top_n_sigma > 0 else 1e30,
                         s.presence_penalty, s.frequency_penalty, s.dry_multiplier if dry_on else 0.0,
                         s.dry_base if dry_on else 1.0, s.dry_allowed_length], device=dev)


def breakers(tok, dev, chars="\n:\"*"):
    """DRY's sequence breakers (its defaults: newline, colon, quote, asterisk), as a [V] mask of every token whose text
    contains one."""
    key = (id(tok), str(dev))
    if key not in _BREAKERS:  # keeps tok, so its id stays its own
        _BREAKERS[key] = tok, torch.tensor([any(c in tok.decode([i], skip_special_tokens=False) for c in chars)
                                            for i in range(tok.get_vocab_size())], device=dev)
    return _BREAKERS[key][1]


_BREAKERS = {}


def looping(out, times=3, span=24, longest=64):
    """Whether the output ends in a phrase (1 to `longest` tokens) repeated at least `times` times in a row and over at
    least `span` tokens: a degenerate loop (Holtzman et al. 2020), not a list or a run of digits."""
    n = len(out)
    for k in range(1, min(longest, n // times) + 1):
        m = max(span, times * k)
        if m <= n and out[-1] == out[-1 - k] and out[n - m:n - k] == out[n - m + k:]:
            return True
    return False


class Reader:
    """The device's results, read one step late: wait() returns the last step's while the device runs the next."""

    def __init__(self, dev):
        self.dev, self.pending = dev, []

    def put(self, out):
        if self.dev.type in ("mps", "cuda"):
            host = torch.empty(out.shape, dtype=out.dtype, pin_memory=self.dev.type == "cuda")
            host.copy_(out, non_blocking=True)
            ev = torch.mps.Event() if self.dev.type == "mps" else torch.cuda.Event()
            ev.record()  # on a Mac this also hands the queued work to the GPU
            self.pending.append((host, ev))
        else:
            self.pending.append((out, None))

    def wait(self):
        host, ev = self.pending.pop(0)
        if ev is not None:
            ev.synchronize()
        return host.tolist()


def generate(model, tok, prompt, s: Sampling):
    """Yields a Step per generated token: the first after the prompt's prefill, then one per decoding step. Sampling
    runs on the device, so each step is queued before the CPU reads the one before it: the device never waits for
    the CPU, and a step costs what the device takes to run it (M4 Max: 3.3 ms per token, against 6.9 ms when
    the CPU read each token before queueing the next step)."""
    dev = next(model.parameters()).device
    cache, out, shown = Cache(len(model.blocks)), [], ""
    ids = tok.encode(prompt).ids[-(cache.max_len - 1):]  # the context holds max_len tokens
    chunk, first, step = compiled(model)
    V, rng = model.c.vocab, torch.Generator(device=dev)
    rng.manual_seed(s.seed if s.seed is not None else int(time.time_ns() % 2**31))
    ctx = torch.zeros(cache.max_len + 2, dtype=torch.long, device=dev)  # + the step queued after the last one
    ctx[:len(ids)] = torch.tensor(ids, device=dev)
    state = (params(s, V, dev), torch.zeros(V, device=dev), ctx, torch.tensor(len(ids), device=dev), breakers(tok, dev))
    bos, reader = tok.token_to_id("<|bos|>"), Reader(dev)
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16):
        logits = prefill(chunk, ctx[:len(ids)], cache, model).float()
        r, t, at = first(logits, *state, torch.rand(V, generator=rng, device=dev))
        reader.put(r)
        for i in range(s.max_tokens):
            last = i == s.max_tokens - 1 or cache.pos + 1 >= cache.max_len
            if not last:  # queue the next step now, before knowing whether this token ends the text
                r, t, at = step(t, at, cache, *state, torch.rand(V, generator=rng, device=dev))
                cache.pos += 1
                reader.put(r)
            r = reader.wait()
            choice, prob, A = int(r[0]), r[1], ALTERNATIVES
            alts = [(tok.decode([int(j)], skip_special_tokens=False), v) for v, j in zip(r[2:2 + A], r[2 + A:])]
            finish = "stop" if choice == bos else "length" if last else None  # <|bos|> starts a new document
            text = ""
            if choice != bos:
                out.append(choice)
                full = tok.decode(out)
                if not full.endswith("\ufffd"):  # hold back half a UTF-8 character until the rest arrives
                    text, shown = full[len(shown):], full
                    hit = min((shown.find(x) for x in s.stop if x and x in shown), default=-1)
                    if hit >= 0:  # cut at the stop string and end
                        text, finish = text[:max(0, len(text) - (len(shown) - hit))], "stop"
                if not finish and s.stop_loops and looping(out):
                    finish = "loop"
            yield Step(choice, text, prob, alts, finish)
            if finish:
                return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("prompt")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--preset", choices=PRESETS, default="faithful")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    model, meta = load(args.ckpt)
    tok = tokenizer()
    warm(model, tok)
    print(f"step {meta['step']} on {device()}, loaded and compiled in {time.time() - t0:.1f}s\n\n{args.prompt}", end="",
          flush=True)
    t0, first, n = time.time(), None, 0
    for st in generate(model, tok, args.prompt, Sampling(**PRESETS[args.preset], max_tokens=args.max_tokens, seed=args.seed)):
        first, n = first or time.time() - t0, n + 1
        print(st.text, end="", flush=True)
    rate = (n - 1) / max(1e-9, time.time() - t0 - first)
    print(f"\n\n{n} tokens · first after {first * 1000:.0f} ms · then {rate:.1f} tokens/s", file=sys.stderr)


if __name__ == "__main__":
    main()
