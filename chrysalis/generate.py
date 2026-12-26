"""CUDA inference for rental checkpoints. Recompute the prompt at each step."""

import os, time
from dataclasses import dataclass, field
import torch
from chrysalis.model import TOKENIZER, VOCAB, Seq
from score import load

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAX_LEN = 4096


def device():
    return torch.device("cuda")


def tokenizer(path=None):
    from chrysalis.tok import load

    return load(path or os.path.join(ROOT, TOKENIZER))


@dataclass
class Sampling:
    temperature: float = 1.0
    top_p: float = 0.98
    top_k: int = 0
    min_p: float = 0.0
    top_n_sigma: float = 0.0
    eta: float = 0.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    dry_multiplier: float = 0.0
    dry_base: float = 1.75
    dry_allowed_length: int = 2
    stop_loops: bool = True
    max_tokens: int = 200
    seed: int | None = None
    stop: list[str] = field(default_factory=list)


PRESETS = {
    "faithful": dict(temperature=1.0, top_p=0.98),
    "creative": dict(temperature=1.5, top_p=1.0, top_n_sigma=2.0, dry_multiplier=0.8),
}


@dataclass
class Step:
    token: int
    text: str
    prob: float
    top: list[tuple[str, float]]
    finish: str | None = None


ALTERNATIVES = 5


def looping(out, times=3, span=24, longest=64):
    n = len(out)
    for k in range(1, min(longest, n // times) + 1):
        m = max(span, times * k)
        if m <= n and out[-1] == out[-1 - k] and out[n - m : n - k] == out[n - m + k :]:
            return True
    return False


@torch.no_grad()
def next_token(model, ids, out, tok, s, gen):
    n = len(ids)
    pad = (-n) % 256
    cu = torch.tensor([0, n] + ([n + pad] if pad else []))
    idx = torch.tensor(ids + [0] * pad, device=device())
    pos = torch.tensor(list(range(n)) + list(range(pad)), device=device())
    seq = Seq(cu.int().cuda(), cu.cuda(), pos, max(n, pad), cu_cpu=cu)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = model.trunk(idx, seq)
        logits = model.logits(h[n - 1 : n])
    raw = (
        model.mixture(h, idx, seq)(logits, torch.tensor([n - 1], device=device()))[0].float().log_softmax(-1)
    )
    x = raw.clone()
    if out:
        counts = torch.bincount(torch.tensor(out, device=device()), minlength=VOCAB)
        x -= counts * s.frequency_penalty + (counts > 0).float() * s.presence_penalty
    if s.dry_multiplier > 0 and s.dry_base >= 1:
        penalties = {}
        for i in range(1, len(ids)):
            j = 0
            while (
                j < i
                and ids[i - 1 - j] == ids[-1 - j]
                and not any(c in tok.decode([ids[-1 - j]]) for c in '\n:"*')
            ):
                j += 1
            if j >= s.dry_allowed_length:
                penalties[ids[i]] = max(
                    penalties.get(ids[i], 0),
                    min(1e4, s.dry_multiplier * s.dry_base ** min(64, j - s.dry_allowed_length)),
                )
        for token, amount in penalties.items():
            x[token] -= amount
    if s.top_n_sigma > 0:
        x[x < x.max() - s.top_n_sigma * x.std(unbiased=False)] = -torch.inf
    if s.temperature <= 0:
        choice = x.argmax().item()
    else:
        probs, order = (x / s.temperature).softmax(-1).sort(descending=True)
        keep = torch.ones_like(probs, dtype=torch.bool)
        if s.top_k > 0:
            keep[s.top_k :] = False
        if s.min_p > 0:
            keep &= probs >= probs[0] * s.min_p
        if s.eta > 0:
            entropy = -(probs * probs.clamp_min(1e-30).log()).sum()
            keep &= probs >= min(s.eta, s.eta**0.5 * (-entropy).exp().item())
        if s.top_p < 1:
            keep &= probs.cumsum(0) - probs < s.top_p
        keep[0] = True
        choice = order[torch.multinomial(probs * keep, 1, generator=gen)].item()
    vals, inds = raw.topk(ALTERNATIVES)
    alts = [
        (tok.decode([k], skip_special_tokens=False), v) for k, v in zip(inds.tolist(), vals.exp().tolist())
    ]
    return choice, raw[choice].exp().item(), alts


def generate(eng, tok, prompt, s):
    ids, out, shown = tok.encode(prompt).ids[-(MAX_LEN - 1) :], [], ""
    bos, n = tok.token_to_id("<|bos|>"), len(ids)
    gen = torch.Generator(device=device())
    if s.seed is None:
        gen.seed()
    else:
        gen.manual_seed(int(s.seed))
    for i in range(s.max_tokens):
        last = i == s.max_tokens - 1 or n + len(out) + 1 >= MAX_LEN
        choice, prob, alts = next_token(eng, ids + out, out, tok, s, gen)
        finish = "stop" if choice == bos else "length" if last else None
        text = ""
        if choice != bos:
            out.append(choice)
            full = tok.decode(out)
            if not full.endswith("\ufffd"):
                text, shown = full[len(shown) :], full
                hit = min((shown.find(x) for x in s.stop if x and x in shown), default=-1)
                if hit >= 0:
                    text, finish = text[: max(0, len(text) - (len(shown) - hit))], "stop"
            if not finish and s.stop_loops and looping(out):
                finish = "loop"
        yield Step(choice, text, prob, alts, finish)
        if finish:
            return


def warm(eng, tok=None):
    tok = tok or tokenizer()
    for prompt in ("".join(map(str, range(230))), "Hi"):
        for _ in generate(eng, tok, prompt, Sampling(max_tokens=2, stop_loops=False)):
            pass
