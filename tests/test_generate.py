"""Decoding checks: prefill + one token at a time (Model.step with a Cache) must reproduce the full forward pass, and
the PyTorch path must keep packed documents apart. Sampler checks: each filter keeps exactly what its definition
keeps, DRY matches its reference implementation, draws follow the distribution, and the pipelined generation loop
emits what a step-by-step one does. Runs anywhere (CPU; also MPS or CUDA when present): python tests/test_generate.py"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch.nn.functional as F  # noqa: E402

from chrysalis.generate import Sampling, breakers, chain, draw, dry, generate, looping, params, prefill  # noqa: E402
from chrysalis.model import Cache, Config, Model, Seq, chunk_gated_delta, unit_lower_inverse  # noqa: E402

TOK = os.path.join(ROOT, "tokenizer/tokenizer.json")
CONFIGS = {  # every mixer and residual the stack has, tiny
    "chrysalis (gdn, attention, AttnRes, Engram, MoE)": dict(residual="attnres", attnres_blocks=2, engram_rows=101,
                                                             engram_layers=(1, 2), moe_experts=4, moe_topk=2, d_ff=96),
    "kda, MoME memory": dict(linear="kda", mome_rows=97, mome_slots=4),
    "plain transformer": dict(attn_every=1, attn_gate=False, sink=False, gated_norm=False),
}


def tiny(**kw):
    torch.manual_seed(0)
    base = dict(vocab=512, d=64, layers=4, d_ff=128, head_dim=32, kv_heads=1, attn_every=2, tokenizer=TOK)
    m = Model(Config(**{**base, **kw}))
    for p in m.parameters():  # zero-initialized output projections would hide most of the computation
        p.data.normal_(0, 0.05)
    for mo in m.moes:
        mo.bias.normal_(0, 0.01)  # a non-trivial routing bias: selection must still match
    return m.eval()


def one_doc(n):
    cu = torch.tensor([0, n])
    return Seq(cu.int(), cu, torch.arange(n), n)


def test_chunked_delta_rule_matches_recurrence():
    """The chunked gated delta rule (prompts, evaluation) equals the token-by-token recurrence (decoding) in fp32, over
    lengths that aren't multiples of 64, from a non-zero state: for random keys, and for nearly parallel keys with
    beta near 1, as on real text (that case broke an algebraically exact but unstable inverse: NaN by chunk 4)."""
    torch.manual_seed(0)
    T, H, D = 300, 3, 32
    base = torch.randn(1, H, D)
    for name, keys, beta in (("random keys", torch.randn(T, H, D), torch.rand(T, H)),
                             ("nearly parallel keys", base + 0.05 * torch.randn(T, H, D), 0.9 + 0.1 * torch.rand(T, H))):
        q, k = F.normalize(torch.randn(T, H, D), dim=-1) * D ** -0.5, F.normalize(keys, dim=-1)
        v, g, S = torch.randn(T, H, D), -torch.rand(T, H) * 0.5, torch.randn(H, D, D) * 0.1
        o, S1 = chunk_gated_delta(q, k, v, g, beta, S)
        ref = []
        for t in range(T):  # FLA's naive_recurrent_gated_delta_rule
            S = S * g[t].exp()[:, None, None]
            S = S + (beta[t, :, None] * k[t])[:, :, None] * (v[t] - (k[t][:, :, None] * S).sum(1))[:, None, :]
            ref.append(torch.einsum("hk,hkv->hv", q[t], S))
        ref = torch.stack(ref)
        err = max(((o - ref).abs().max() / ref.abs().max()).item(), ((S1 - S).abs().max() / S.abs().max()).item())
        assert err < 1e-4, (name, err)
        print(f"ok  chunked delta rule matches the recurrence ({name}; outputs, final state): max rel. diff {err:.1e}")


def test_unit_lower_inverse():
    """The chunked delta rule's triangular solve, an op of its own for torch.compile: (I + L)^-1 equals the matrix
    inverse, and its gradient passes gradcheck (fp64)."""
    torch.manual_seed(0)
    lower = (torch.randn(2, 3, 16, 16, dtype=torch.float64) * 0.3).tril(-1)
    eye = torch.eye(16, dtype=torch.float64)
    assert torch.allclose(unit_lower_inverse(lower), torch.linalg.inv(eye + lower), atol=1e-10)
    x = lower.clone().requires_grad_()
    assert torch.autograd.gradcheck(lambda a: unit_lower_inverse(a.tril(-1)), (x,))
    print("ok  (I + L)^-1 by triangular solve: matches the inverse; gradient passes gradcheck")


def test_decode_matches_forward():
    """Logits from a 150-token forward pass equal those from prefilling 13 tokens, then 87 more (two 64-token chunks
    that start from the carried state), then decoding 50 one at a time, per architecture. The two schedules sum in a
    different order (attention over 150 keys at once or a few at a time; chunked delta rule or recurrence), and in a
    model with linear attention that ~1e-7 fp32 difference can flip a bf16 rounding it makes on purpose (FLA's input
    rounding, AttnRes sources, experts): those get a bf16-sized bound. The plain transformer has no such rounding and
    is held to fp32, as is the chunked math itself (test above)."""
    for name, kw in CONFIGS.items():
        m = tiny(**kw)
        idx = torch.randint(1, 512, (150,))
        with torch.no_grad():
            full = m(idx, one_doc(150))
        cache = Cache(len(m.blocks))
        steps = [m.step(idx[:13], cache), m.step(idx[13:100], cache)] + [m.step(idx[t:t + 1], cache) for t in range(100, 150)]
        err = ((torch.cat(steps) - full).abs().max() / full.abs().max()).item()
        rounds = kw.get("attn_every", 2) > 1  # has linear-attention layers
        assert err < (2e-2 if rounds else 1e-5), (name, err)
        print(f"ok  decode matches the full forward ({name}): max rel. diff {err:.1e}")


def test_fixed_shape_paths_match_forward():
    """The paths generation compiles, run eagerly: a 100-token prompt as Model.chunk steps (64 real tokens, then 36 real
    and 28 pads), or as one 256-token chunk (156 pads), then Model.decode one token at a time, reproduce the full
    forward pass. Pads must leave no trace."""
    for name, kw in CONFIGS.items():
        m = tiny(**kw)
        idx = torch.randint(1, 512, (150,))
        for C in Cache.CHUNKS:
            with torch.no_grad():
                full = m(idx, one_doc(150))
                cache = Cache(len(m.blocks), max_len=256)
                for s in range(0, 100, C):
                    n = min(C, 100 - s)
                    x = torch.cat([idx[s:s + n], torch.full((C - n,), 7)])
                    last = m.chunk(x, torch.arange(s, s + C), torch.tensor([n]), cache)
                    cache.pos += n
                got = [last]
                for t in range(100, 150):
                    got.append(m.decode(idx[t:t + 1], torch.tensor([t]), cache))
                    cache.pos += 1
            err = ((torch.cat(got) - full[99:]).abs().max() / full.abs().max()).item()
            rounds = kw.get("attn_every", 2) > 1  # bf16 roundings on purpose: see test_decode_matches_forward
            assert err < (2e-2 if rounds else 1e-5), (name, C, err)
            print(f"ok  {C}-token prompt chunks (padded) + fixed-shape decode match the full forward ({name}): max rel. diff {err:.1e}")


def test_packed_documents_stay_apart():
    """Without Triton, attention, the delta rule and Engram run one document at a time. Exact test, as in
    tests/test_model.py: the gradient from document B's logits into document A's inputs is exactly zero. (Comparing
    outputs is not exact: AttnRes keeps its sources in bf16, and fp32 noise from a different batch shape can flip one
    rounding.)"""
    for name, kw in CONFIGS.items():
        m = tiny(**kw)
        a, b = torch.randint(1, 512, (30,)), torch.randint(1, 512, (20,))
        cu = torch.tensor([0, 30, 50])
        grab = {}

        def keep(mod, inp, out):  # returns None: a forward hook's return value would replace the output
            out.retain_grad()
            grab["x"] = out

        hook = m.embed.register_forward_hook(keep)
        logits = m(torch.cat([a, b]), Seq(cu.int(), cu, torch.cat([torch.arange(30), torch.arange(20)]), 30))
        hook.remove()
        logits[30:].pow(2).sum().backward()
        g = grab["x"].grad
        assert g[30:].abs().sum() > 0 and g[:30].abs().max().item() == 0.0, (name, g[:30].abs().max().item())
        print(f"ok  no leakage between packed documents ({name}): gradient into document A is exactly 0")


def test_prefix_sharing():
    """Evaluation's prefix sharing (Seq.parent, eval/core.py's Pack): a prompt runs once as a document, and each
    continuation as a document that continues it (positions, the delta rule's state and convolution window, attention
    into the prompt, across 64-token chunk boundaries, Engram's n-grams and convolution). Every row's logits must equal
    those of its full sequence run alone. Packed with an unrelated document and a second prompt shorter than the
    lookbacks (2 tokens: Gated DeltaNet's convolution and Engram reach past its start)."""
    for name, kw in CONFIGS.items():
        m = tiny(**{**kw, "linear": "gdn"})
        P, C1, C2, X, P2, C3 = (torch.randint(1, 512, (n,)) for n in (70, 5, 80, 30, 2, 10))
        parts = [(P, 0, -1), (C1, 70, 0), (C2, 70, 0), (X, 0, -1), (P2, 0, -1), (C3, 2, 4)]
        cu = torch.tensor([0] + [len(t) for t, _, _ in parts]).cumsum(0)
        pos = torch.cat([torch.arange(a, a + len(t)) for t, a, _ in parts])
        with torch.no_grad():
            got = m(torch.cat([t for t, _, _ in parts]), Seq(cu.int(), cu, pos, 150, parent=[u for _, _, u in parts])).split(
                [len(t) for t, _, _ in parts])
            alone = [m(s, one_doc(len(s))) for s in (torch.cat([P, C1]), torch.cat([P, C2]), X, torch.cat([P2, C3]))]
        pairs = [(got[0], alone[0][:70]), (got[1], alone[0][70:]), (got[2], alone[1][70:]), (got[3], alone[2]),
                 (got[4], alone[3][:2]), (got[5], alone[3][2:])]
        err = max(((a - b).abs().max() / b.abs().max()).item() for a, b in pairs)
        rounds = kw.get("attn_every", 2) > 1  # bf16 roundings on purpose: see test_decode_matches_forward
        assert err < (2e-2 if rounds else 1e-5), (name, err)
        print(f"ok  prefix sharing matches each full sequence run alone ({name}): max rel. diff {err:.1e}")


def test_prompt_cache():
    """A cached prompt (Seq.prefix, eval/core.py's prompt_cache): the prompt runs once, and a pack's documents all
    continue it: a question that continues it, its choices that continue the question, another document that continues
    the prompt directly, and a 2-token question whose choice looks back through it into the prompt (Gated DeltaNet's
    convolution, Engram). Every row's logits must equal those of its full sequence run alone."""
    for name, kw in CONFIGS.items():
        m = tiny(**{**kw, "linear": "gdn"})
        Q, P, C1, C2, X, S, C4 = (torch.randint(1, 512, (n,)) for n in (128, 70, 5, 80, 30, 2, 12))
        with torch.no_grad():
            seq = one_doc(len(Q))
            seq.capture = {"n": len(Q)}
            m(Q, seq)
            del seq.capture["n"]
            parts = [(P, 128, -1), (C1, 198, 0), (C2, 198, 0), (X, 128, -1), (S, 128, -1), (C4, 130, 4)]
            cu = torch.tensor([0] + [len(t) for t, _, _ in parts]).cumsum(0)
            pos = torch.cat([torch.arange(a, a + len(t)) for t, a, _ in parts])
            got = m(torch.cat([t for t, _, _ in parts]), Seq(cu.int(), cu, pos, 80, parent=[u for _, _, u in parts],
                                                             prefix=seq.capture)).split([len(t) for t, _, _ in parts])
            alone = [m(torch.cat(s), one_doc(sum(len(t) for t in s))) for s in ((Q, P, C1), (Q, P, C2), (Q, X), (Q, S, C4))]
        pairs = [(got[0], alone[0][128:198]), (got[1], alone[0][198:]), (got[2], alone[1][198:]), (got[3], alone[2][128:]),
                 (got[4], alone[3][128:130]), (got[5], alone[3][130:])]
        err = max(((a - b).abs().max() / b.abs().max()).item() for a, b in pairs)
        rounds = kw.get("attn_every", 2) > 1  # bf16 roundings on purpose: see test_decode_matches_forward
        assert err < (2e-2 if rounds else 1e-5), (name, err)
        print(f"ok  a cached prompt's continuations match each full sequence run alone ({name}): max rel. diff {err:.1e}")


OFF = dict(top_p=1.0)  # every filter off (the defaults have top-p 0.98)


def kept(logits, **kw):
    """Which tokens the filter chain keeps for these settings."""
    s = Sampling(**{**OFF, **kw})
    x = chain(logits, params(s, len(logits), "cpu"), torch.zeros(len(logits)), torch.zeros(len(logits)))
    return (x > float("-inf")).tolist()


def test_filters():
    """Each filter keeps exactly the set its definition gives; off keeps everything; every filter keeps the top token."""
    logits = torch.tensor([4.0, 3.0, 2.5, 1.0, 0.0, -1.0, -3.0])
    p = logits.softmax(-1)
    assert kept(logits) == [True] * 7
    assert kept(logits, top_k=2) == [True, True] + [False] * 5
    assert kept(logits, top_p=0.9) == ((p.cumsum(-1) - p) < 0.9).tolist()  # stays if the ones before haven't reached p
    assert kept(logits, min_p=0.1) == (p >= 0.1 * p.max()).tolist()
    pt = (logits / 2).softmax(-1)  # min-p and top-p act after temperature
    assert kept(logits, temperature=2.0, min_p=0.1) == (pt >= 0.1 * pt.max()).tolist()
    h = -(p * p.log()).sum()
    eta = 0.05
    assert kept(logits, eta=eta) == (p >= min(eta, eta ** 0.5 * torch.exp(-h))).tolist()
    sd = logits.std(correction=0)
    for T in (0.5, 1.0, 3.0):  # top-n-sigma acts before temperature: the same set at any temperature
        assert kept(logits, top_n_sigma=1.0, temperature=T) == (logits >= logits.max() - sd).tolist()
    for kw in (dict(top_k=1), dict(top_p=1e-6), dict(min_p=1.0), dict(eta=0.99), dict(top_n_sigma=1e-6)):
        assert kept(logits, **kw) == [True] + [False] * 6, kw
    print("ok  top-k, top-p, min-p, eta and top-n-sigma keep exactly their sets; off keeps all; the top token stays")


def test_penalties():
    """Presence and frequency follow OpenAI's formula over generated tokens: logit -= frequency * count + presence."""
    logits, counts = torch.zeros(4), torch.tensor([0.0, 1.0, 3.0, 0.0])
    s = Sampling(**OFF, presence_penalty=0.5, frequency_penalty=0.25)
    x = chain(logits, params(s, 4, "cpu"), counts, torch.zeros(4))
    assert torch.allclose(x, torch.tensor([0.0, -0.75, -1.25, 0.0])), x
    print("ok  presence and frequency penalties")


def dry_reference(ids, brk, mult, base, allowed, cap=50):
    """text-generation-webui's DRYLogitsProcessor (PR #5677), one row: {token: penalty}."""
    last = ids[-1]
    if brk[last]:
        return {}
    lengths = {}
    for i in range(len(ids) - 1):
        if ids[i] != last or brk[ids[i + 1]]:
            continue
        m = 1
        while m < cap:
            j = i - m
            if j < 0 or ids[j] != ids[-(m + 1)] or brk[ids[-(m + 1)]]:
                break
            m += 1
        lengths[ids[i + 1]] = max(m, lengths.get(ids[i + 1], 0))
    return {t: mult * base ** (m - allowed) for t, m in lengths.items() if m >= allowed}


def test_dry_matches_reference():
    """The vectorized DRY gives the reference implementation's penalties, on contexts full of planted repeats (some
    longer than its 50-token reach, some across sequence breakers)."""
    g = torch.Generator().manual_seed(0)
    V, L = 40, 400
    brk = torch.rand(V, generator=g) < 0.1
    for trial in range(200):
        n = int(torch.randint(2, L - 2, (1,), generator=g))
        ids = torch.randint(0, V, (n,), generator=g)
        for _ in range(int(torch.randint(0, 6, (1,), generator=g))):  # copy earlier spans to the end and elsewhere
            a, ln = int(torch.randint(0, n, (1,), generator=g)), int(torch.randint(2, 80, (1,), generator=g))
            b = int(torch.randint(0, n, (1,), generator=g)) if trial % 2 else n - ln
            if 0 <= b and a + ln <= n and b + ln <= n:
                ids[b:b + ln] = ids[a:a + ln].clone()
        ctx = torch.cat([ids, torch.randint(0, V, (L - n,), generator=g)])  # junk after the end must be ignored
        mult, base, allowed = 0.8, 1.75, int(torch.randint(1, 4, (1,), generator=g))
        got = dry(ctx, torch.tensor(n), brk, torch.tensor(mult), torch.tensor(base), torch.tensor(float(allowed)))
        ref = torch.zeros(V)
        for t, v in dry_reference(ids.tolist(), brk.tolist(), mult, base, allowed).items():
            ref[t] = v
        assert torch.allclose(got, ref.clamp(max=1e4), rtol=1e-5), (trial, (got - ref).abs().max())
    print("ok  DRY matches the reference implementation (200 contexts with planted repeats)")


def test_draws_follow_the_distribution():
    """Gumbel-max draws land on each token at its probability after temperature (8,000 draws, within 4.5 sigma), and
    temperature 0 always takes the top token."""
    logits = torch.tensor([2.0, 1.5, 1.0, 0.0, -1.0])
    g, N, V = torch.Generator().manual_seed(1), 8000, 5
    for T in (0.7, 1.3):
        prm = params(Sampling(**OFF, temperature=T), V, "cpu")
        hits = torch.zeros(V)
        for _ in range(N):
            out = draw(logits, prm, torch.zeros(V), torch.zeros(4, dtype=torch.long), torch.tensor(0),
                       torch.zeros(V, dtype=torch.bool), torch.rand(V, generator=g))[0]
            hits[int(out[0])] += 1
        p = (logits / T).softmax(-1)
        z = (hits / N - p).abs() / (p * (1 - p) / N).sqrt()
        assert z.max() < 4.5, (T, hits / N, p)
    prm = params(Sampling(temperature=0.0), V, "cpu")
    for _ in range(50):
        out = draw(logits, prm, torch.zeros(V), torch.zeros(4, dtype=torch.long), torch.tensor(0),
                   torch.zeros(V, dtype=torch.bool), torch.rand(V, generator=g))[0]
        assert int(out[0]) == 0
    print("ok  draws follow softmax(logits / T); temperature 0 is greedy")


def test_draw_applies_dry():
    """draw() applies DRY: with the context ending in a repeat of "1 2 3", the token that would extend it is banned
    even when it is the most likely."""
    V = 6
    logits = torch.tensor([0.0, 0.0, 0.0, 0.0, 5.0, 1.0])  # 4 would extend "1 2 3 4" -> repeat of "1 2 3" + 4
    ctx = torch.tensor([1, 2, 3, 4, 0, 1, 2, 3, 0, 0])
    s = Sampling(temperature=0.0, dry_multiplier=8.0)
    out = draw(logits, params(s, V, "cpu"), torch.zeros(V), ctx, torch.tensor(8), torch.zeros(V, dtype=torch.bool),
               torch.rand(V))[0]
    assert int(out[0]) == 5, out
    print("ok  draw() applies DRY")


def test_looping():
    """Loops end generation; lists, digits and short repeats don't."""
    assert looping([5, 6, 7] * 8) and looping(list(range(10)) * 3) and looping([9] * 24)
    assert not looping([9] * 23) and not looping([1] + [0] * 12) and not looping([5, 6, 7] * 7)
    assert not looping([1, 46, 2, 47, 3, 48, 4, 49, 5, 50, 6, 51, 7, 52, 8, 53, 9, 54, 10, 55, 11, 56, 12, 57])
    print("ok  loop detection")


class CharTokenizer:
    """generate() needs encode/decode/token_to_id/get_vocab_size; one token per character, <|bos|> = 0."""

    def __init__(self, vocab):
        self.vocab = vocab

    def encode(self, text):
        return type("E", (), {"ids": [0] + [1 + ord(c) % (self.vocab - 1) for c in text]})

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(32 + i % 90) for i in ids if i or not skip_special_tokens)

    def token_to_id(self, t):
        return 0

    def get_vocab_size(self):
        return self.vocab


def test_pipelined_generation():
    """generate() queues each step before reading the one before it (the device's results come back one step late).
    It must emit exactly what a step-by-step loop does: greedy, with penalties, and with DRY, on every device here."""
    devs = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []) + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devs:
        m = tiny(**CONFIGS["chrysalis (gdn, attention, AttnRes, Engram, MoE)"]).to(dev)
        step = lambda idx, pos, cache, *a: draw(m.decode(idx, pos, cache)[-1].float(), *a)  # noqa: E731
        m._compiled = m.chunk, draw, step  # eager: this checks the loop, not the compiler
        tok, prompt = CharTokenizer(512), "the cat sat on the mat. the cat sat on the"
        for s in (Sampling(temperature=0.0, max_tokens=40, stop_loops=False),
                  Sampling(temperature=0.0, max_tokens=40, frequency_penalty=0.7, presence_penalty=0.3, stop_loops=False),
                  Sampling(temperature=0.0, max_tokens=40, dry_multiplier=2.0, stop_loops=False)):
            got = [st.token for st in generate(m, tok, prompt, s)]
            ids = tok.encode(prompt).ids
            cache, V = Cache(len(m.blocks)), 512
            counts = torch.zeros(V, device=dev)
            ref = []
            with torch.no_grad(), torch.autocast(torch.device(dev).type, dtype=torch.bfloat16):
                logits = prefill(m.chunk, torch.tensor(ids, device=dev), cache).float()
                for i in range(s.max_tokens):
                    ctx = torch.tensor(ids + ref + [0, 0], device=dev)
                    t = int(draw(logits, params(s, V, dev), counts, ctx, torch.tensor(len(ids) + len(ref), device=dev),
                                 breakers(tok, dev), torch.rand(V, device=dev))[0][0])
                    ref.append(t)
                    if t == 0:
                        break
                    logits = m.decode(torch.tensor([t], device=dev), torch.tensor([cache.pos], device=dev), cache)[-1].float()
                    cache.pos += 1
            assert got == ref, (dev, s, got, ref)
        print(f"ok  pipelined generation emits what a step-by-step loop does ({dev}: greedy, penalties, DRY)")


if __name__ == "__main__":
    test_chunked_delta_rule_matches_recurrence()
    test_unit_lower_inverse()
    test_decode_matches_forward()
    test_fixed_shape_paths_match_forward()
    test_packed_documents_stay_apart()
    test_prefix_sharing()
    test_prompt_cache()
    test_filters()
    test_penalties()
    test_dry_matches_reference()
    test_draws_follow_the_distribution()
    test_draw_applies_dry()
    test_looping()
    test_pipelined_generation()
