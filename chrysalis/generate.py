import json
import os
import time
from dataclasses import dataclass, field

import torch
from safetensors.torch import load_file

from chrysalis.model import TOKENIZER, VOCAB, Model, MoE, Seq, saved_config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAX_LEN = 4096


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def load(path, dev=None):
    meta = json.load(open(os.path.join(path, "meta.json")))
    model = Model(saved_config(meta["config"])).eval()
    model.load_state_dict(load_file(os.path.join(path, "model.safetensors")))
    model.merge()
    for m in model.modules():
        if isinstance(m, MoE):
            m.drop_masters()
        if isinstance(m, torch.nn.Linear):
            m.weight.data = m.weight.data.to(torch.bfloat16)
            if m.bias is not None:
                m.bias.data = m.bias.data.to(torch.bfloat16)
    return model.to(dev or device()), meta


@torch.no_grad()
def next_logits(model, ids):
    dev, n = next(model.parameters()).device, len(ids)
    pad = -n % 256
    cu = torch.tensor([0, n] + ([n + pad] if pad else []))
    seq = Seq(cu.int().to(dev), cu.to(dev), torch.tensor(list(range(n)) + list(range(pad)), device=dev),
              int((cu[1:] - cu[:-1]).max()), cu_cpu=cu, parent=None, prefix=None)
    tokens, row = torch.tensor(ids + [0] * pad, device=dev), torch.tensor([n - 1], device=dev)
    with torch.autocast(dev.type, dtype=torch.bfloat16):
        h = model.trunk(tokens, seq)
        logits = model.logits(h[row])
    return model.mixture(h, tokens, seq)(logits, row)[0]


def warm(model, tok=None):
    tok = tok or tokenizer()
    for prompt in ("".join(map(str, range(230))), "Hi"):
        for _ in generate(model, tok, prompt, Sampling(max_tokens=2, stop_loops=False)):
            pass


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


PRESETS = {"faithful": dict(temperature=1.0, top_p=0.98),
           "creative": dict(temperature=1.5, top_p=1.0, top_n_sigma=2.0, dry_multiplier=0.8)}


@dataclass
class Step:
    token: int
    text: str
    prob: float
    top: list[tuple[str, float]]
    finish: str | None = None


ALTERNATIVES, DRY_REACH = 5, 50


def draw(logits, prm, counts, ctx, n, brk, u):
    x = chain(logits, prm, counts, dry(ctx, n, brk, *prm[8:].unbind()))
    gumbel = -(-u.log()).log()
    choice = torch.where(prm[0] > 0, x + gumbel, x).argmax()
    counts.index_put_((choice.view(1),), torch.ones(1, device=counts.device), accumulate=True)
    at = n.clone()
    ctx.index_put_((at.view(1),), choice.view(1))
    n.add_(1)
    raw = logits.softmax(-1)
    top = raw.topk(ALTERNATIVES)
    return torch.cat([choice.float().view(1), raw.gather(0, choice.view(1)), top.values, top.indices.float()])


def chain(logits, prm, counts, dry_penalty):
    T, k, top_p, min_p, eta, n_sigma, presence, frequency = prm[:8].unbind()
    neg = torch.tensor(float("-inf"), device=logits.device)
    x = logits - frequency * counts - presence * (counts > 0).float() - dry_penalty
    x = torch.where(x >= x.max() - n_sigma * x.std(correction=0), x, neg)
    x = x / T.clamp(min=1e-4)
    xs, order = x.sort(descending=True)
    xs = torch.where(torch.arange(x.shape[0], device=x.device) < k, xs, neg)
    ps = xs.softmax(-1)
    xs = torch.where(ps.cumsum(-1) - ps < top_p, xs, neg)
    x = torch.full_like(x, float("-inf")).scatter(0, order, xs)
    p = x.softmax(-1)
    x = torch.where(p >= min_p * p.max(), x, neg)
    p = x.softmax(-1)
    h = -(p * p.clamp(min=1e-30).log()).sum()
    return torch.where((p >= torch.minimum(eta, eta.sqrt() * (-h).exp())) | (p == p.max()), x, neg)


def dry(ctx, n, brk, mult, base, allowed):
    L, R, dev = ctx.shape[0], DRY_REACH, ctx.device
    i, back = torch.arange(L, device=dev), torch.arange(R, device=dev)
    pad = torch.cat([ctx.new_full((R,), -1), ctx])
    end = n - 1 - back
    tail = pad[R + end]
    same = (pad[R + i[None, :] - back[:, None]] == tail[:, None]) & (end >= 0)[:, None] & ~brk[tail.clamp(min=0)][:, None]
    run = torch.cat([same, same.new_zeros(1, L)]).int().argmin(0)
    nxt = torch.cat([ctx[1:], ctx[:1]])
    run = torch.where((i < n - 1) & ~brk[nxt], run, 0)
    m = torch.zeros(brk.shape[0], dtype=run.dtype, device=dev).scatter_reduce(0, nxt, run, "amax")
    return torch.where(m >= allowed, (mult * base ** (m - allowed)).clamp(max=1e4), 0)


def params(s, vocab, dev):
    dry_on = s.dry_multiplier > 0 and s.dry_base >= 1
    return torch.tensor([s.temperature, s.top_k if s.top_k > 0 else vocab, s.top_p if 0 < s.top_p < 1 else 2.0,
                         min(s.min_p, 1.0), max(s.eta, 0.0), s.top_n_sigma if s.top_n_sigma > 0 else 1e30,
                         s.presence_penalty, s.frequency_penalty, s.dry_multiplier if dry_on else 0.0,
                         s.dry_base if dry_on else 1.0, s.dry_allowed_length], device=dev)


def breakers(tok, dev, chars="\n:\"*"):
    key = (id(tok), str(dev))
    if key not in _BREAKERS:
        _BREAKERS[key] = tok, torch.tensor([any(c in tok.decode([i], skip_special_tokens=False) for c in chars)
                                            for i in range(tok.get_vocab_size())], device=dev)
    return _BREAKERS[key][1]


_BREAKERS = {}


def looping(out, times=3, span=24, longest=64):
    n = len(out)
    for k in range(1, min(longest, n // times) + 1):
        m = max(span, times * k)
        if m <= n and out[-1] == out[-1 - k] and out[n - m:n - k] == out[n - m + k:]:
            return True
    return False


def generate(model, tok, prompt, s: Sampling):
    dev = next(model.parameters()).device
    ids, out, shown = tok.encode(prompt).ids[-(MAX_LEN - 1):], [], ""
    rng = torch.Generator(device=dev)
    rng.manual_seed(s.seed if s.seed is not None else int(time.time_ns() % 2**31))
    ctx = torch.zeros(MAX_LEN + 2, dtype=torch.long, device=dev)
    ctx[:len(ids)] = torch.tensor(ids, device=dev)
    state = (params(s, VOCAB, dev), torch.zeros(VOCAB, device=dev), ctx, torch.tensor(len(ids), device=dev), breakers(tok, dev))
    bos = tok.token_to_id("<|bos|>")
    for i in range(s.max_tokens):
        last = i == s.max_tokens - 1 or len(ids) + len(out) + 1 >= MAX_LEN
        r = draw(next_logits(model, ids + out).float(), *state, torch.rand(VOCAB, generator=rng, device=dev)).tolist()
        choice, prob, A = int(r[0]), r[1], ALTERNATIVES
        alts = [(tok.decode([int(j)], skip_special_tokens=False), v) for v, j in zip(r[2:2 + A], r[2 + A:])]
        finish = "stop" if choice == bos else "length" if last else None
        text = ""
        if choice != bos:
            out.append(choice)
            full = tok.decode(out)
            if not full.endswith("\ufffd"):
                text, shown = full[len(shown):], full
                hit = min((shown.find(x) for x in s.stop if x and x in shown), default=-1)
                if hit >= 0:
                    text, finish = text[:max(0, len(text) - (len(shown) - hit))], "stop"
            if not finish and s.stop_loops and looping(out):
                finish = "loop"
        yield Step(choice, text, prob, alts, finish)
        if finish:
            return
