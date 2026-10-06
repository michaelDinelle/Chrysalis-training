"""Decoding checks: prefill + one token at a time (Model.step with a Cache) must reproduce the full forward pass, and
the PyTorch path must keep packed documents apart. Sampler checks: each filter keeps exactly what its definition
keeps, DRY matches its reference implementation, draws follow the distribution, and the pipelined generation loop
emits what a step-by-step one does. CPLM: every path predicts the copy-pointer mixture, and the scorer's numbers and
the Mac's mixture match their references. Runs anywhere (CPU; also MPS or CUDA when present):
python tests/test_generate.py"""
import atexit
import functools
import os
import shutil
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch.nn.functional as F  # noqa: E402

from chrysalis.generate import Sampling, breakers, chain, draw, dry, generate, looping, params, prefill  # noqa: E402
from chrysalis.model import COPY, Cache, Config, Model, Seq, chunk_gated_delta, unit_lower_inverse  # noqa: E402

TOK = os.path.join(ROOT, "tokenizer/tokenizer.json")
CONFIGS = {  # every mixer and residual the stack has, tiny
    "chrysalis (gdn, attention, AttnRes, Engram, MoE)": dict(residual="attnres", attnres_blocks=2, engram_rows=101,
                                                             engram_layers=(1, 2), moe_experts=4, moe_topk=2, d_ff=96),
    "kda, MoME memory, KHA, anchors, value residual": dict(linear="kda", mome_rows=97, mome_slots=4, kha=True, exo=True,
                                                          value_residual=True),
    "MoME memory in token pairs": dict(mome_rows=256, mome_slots=8, mome_group=2),
    "Engram-lite bigram table": dict(bigram=True),
    "plain transformer": dict(attn_every=1, attn_gate=False, sink=False, gated_norm=False),
    "chrysalis with CPLM": dict(residual="attnres", attnres_blocks=2, engram_rows=101, engram_layers=(1, 2),
                                moe_experts=4, moe_topk=2, d_ff=96, cplm=True),
    "Dual Attention Residuals, Engram": dict(residual="dar", engram_rows=101, engram_layers=(1, 2)),
    "Memory Grafting (Engram)": dict(engram_rows=101, engram_layers=(1, 2), graft=True),
}


def synthetic_graft(folder, grams, seed=0):
    """A Memory Grafting table as prep/graft.py lays it out (ngrams.npz: per order the n-grams' sorted hashes,
    chrysalis/data.ngram_hashes, and each one's row; states.npy [rows, 2 donor layers, 512] as bf16 bits), with random
    states, for grams {n: distinct n-grams [K, n]}. Rows: the 2-grams', then the 3-grams', then the 4-grams'."""
    from chrysalis.data import ngram_hashes
    out, row = {}, 0
    for n in (2, 3, 4):
        t = np.asarray(grams[n], dtype=np.int64).reshape(-1, n)
        h = ngram_hashes(t.reshape(-1), np.tile(np.arange(n), len(t)), n)[n - 1::n]
        o = np.argsort(h)
        out |= {f"h{n}": h[o], f"r{n}": (row + o).astype(np.int32)}
        row += len(t)
    os.makedirs(folder, exist_ok=True)
    np.savez(f"{folder}/ngrams.npz", **out)
    states = torch.randn(row, 2, 512, generator=torch.Generator().manual_seed(seed)).bfloat16()
    np.save(f"{folder}/states.npy", states.view(torch.int16).numpy().view(np.uint16))


@functools.cache
def graft_dir():
    """The grafted configs' table: 16,384 of the 262,144 possible 2-grams of tiny()'s vocabulary (a random sequence
    hits ~6% of its positions) and a few 3- and 4-grams."""
    rng, d = np.random.default_rng(0), tempfile.mkdtemp(prefix="chrysalis_graft_")
    atexit.register(shutil.rmtree, d, True)
    pairs = rng.choice(512 * 512, 16384, replace=False)
    synthetic_graft(d, {2: np.stack([pairs // 512, pairs % 512], 1), 3: rng.integers(1, 512, (64, 3)),
                        4: rng.integers(1, 512, (64, 4))})
    return d


def tiny(**kw):
    torch.manual_seed(0)
    base = dict(vocab=512, d=64, layers=4, d_ff=128, head_dim=32, kv_heads=1, attn_every=2, tokenizer=TOK)
    m = Model(Config(**{**base, **kw}))
    for p in m.parameters():  # zero-initialized output projections would hide most of the computation
        p.data.normal_(0, 0.05)
    for mo in m.moes:
        mo.bias.normal_(0, 0.01)  # a non-trivial routing bias: selection must still match
    if m.pointer is not None:  # CPLM: a gate from ~0 to ~1 over the rows, and a pointer that tells sources apart
        m.head.weight.data[COPY] = F.normalize(torch.randn(m.c.d), dim=0) * 10
        m.pointer.gain.data.fill_(1.0)
    if m.c.graft:
        m.graft_dir = graft_dir()
    return m.eval()


def one_doc(n, dev="cpu"):
    cu = torch.tensor([0, n], device=dev)
    return Seq(cu.int(), cu, torch.arange(n, device=dev), n)


def gap(m, a, b):
    """max |a - b| / max |b| over next-token logits, or for CPLM the mixture's log-probabilities but <copy>'s column,
    which holds a floor (log 1e-30), not a token's."""
    if m.pointer is not None:
        a, b = (torch.cat([x[..., :COPY], x[..., COPY + 1:]], -1) for x in (a, b))
    return ((a - b).abs().max() / b.abs().max()).item()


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
        err = gap(m, torch.cat(steps), full)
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
            err = gap(m, torch.cat(got), full[99:])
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
        err = max(gap(m, a, b) for a, b in pairs)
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
        err = max(gap(m, a, b) for a, b in pairs)
        rounds = kw.get("attn_every", 2) > 1  # bf16 roundings on purpose: see test_decode_matches_forward
        assert err < (2e-2 if rounds else 1e-5), (name, err)
        print(f"ok  a cached prompt's continuations match each full sequence run alone ({name}): max rel. diff {err:.1e}")


def test_dar_devices():
    """Dual Attention Residuals compute the same function wherever the model runs. On each accelerator here (CUDA: the
    training path, kernels/depth_attn.py; MPS: the Mac's scoring path, its Metal kernels), against the CPU, at d 384:
    the history pass over 12 stacked bf16 stream pairs in fp32, and a 2,600-token pack's logits under autocast as both
    run them (against the CPU's fp32: bf16 roundings move any of these tiny models' logits by up to ~4e-2, prenorm and
    AttnRes alike). Run on the box and on the Mac, so the Mac's agree with CUDA's through the CPU's."""
    import copy

    import chrysalis.model as cm
    from kernels.reference import dar_attn

    devs = [d for d, ok in (("cuda", torch.cuda.is_available()), ("mps", torch.backends.mps.is_available())) if ok]
    m = tiny(**{**CONFIGS["Dual Attention Residuals, Engram"], "d": 384})
    with torch.no_grad():  # tiny()'s weights at its d 64's activation scale (unscaled, bf16 moves these logits by ~0.1)
        for p in m.parameters():
            p.mul_((64 / 384) ** 0.5)
    idx, cu = torch.randint(1, 512, (2600,)), torch.tensor([0, 1500, 2600])
    pos = torch.cat([torch.arange(1500), torch.arange(1100)])
    src = (torch.randn(12, 3000, 2, 384) * torch.rand(12, 3000, 2, 1) * 4).bfloat16()
    qs = torch.randn(2, 2, 384) * 0.3
    with torch.no_grad():
        want, (out, lse) = m(idx, Seq(cu.int(), cu, pos, 1500)), dar_attn(src, qs)
    errs = {}
    for dev in devs:
        seq = Seq(cu.int().to(dev), cu.to(dev), pos.to(dev), 1500, cu_cpu=cu)
        with torch.no_grad():
            o, ls, _ = cm.dar_attn(src.to(dev), qs.to(dev))
            o, ls = torch.stack(list(o)), torch.stack(list(ls))  # (CUDA's: a tensor per query pair)
            with torch.autocast(dev, dtype=torch.bfloat16):
                got = copy.deepcopy(m).to(dev)(idx.to(dev), seq).float().cpu()
        errs[dev + " history"] = max(((o.cpu() - out).abs().max() / out.abs().max()).item(),
                                     (ls.cpu() - lse).abs().max().item())
        errs[dev + " logits"] = ((got - want).abs().max() / want.abs().max()).item()
        assert errs[dev + " history"] < 1e-5 and errs[dev + " logits"] < 5e-2, errs
    print("ok  DAR on " + (", ".join(f"{d} {e:.1e}" for d, e in errs.items()) or "no accelerator") +
          " (max rel. diff from the CPU)")


def lift_dense(m, s):
    """LIFT's refined scoring (Model.refine) written out for one sequence alone: the head's logits without states
    (<copy> left out with CPLM), each row's 12 likeliest next tokens by sorting, a softmax over them, then a forward fed
    those (its output: logits, or CPLM's mixture)."""
    with torch.no_grad():
        z = m.logits(m.trunk(s, one_doc(len(s))))
        if m.pointer is not None:
            z[:, COPY] = float("-inf")
        v, i = z.sort(-1, descending=True)
        seq = one_doc(len(s))
        seq.lift = (i[:, :12], v[:, :12].softmax(-1))
        return m(s, seq)


def test_lift_refined_scoring():
    """LIFT scores refined once (Model.refine: eval/core.py, train.py's validation), as lift_dense computes each
    sequence alone: one sequence; a pack whose documents continue others (Seq.parent: a continuation's first state is
    its parent's last prediction), with an unrelated document and a 2-token prompt; and a pack that continues a cached
    prompt captured with both passes (Seq.prefix), questions with choices among them. Without and with CPLM (its
    mixture the output; the states from the head's logits). fp32 on the CPU, the plain transformer: bf16 roundings on
    purpose (the other configurations') would move near-ties among the 12 likeliest. CPLM's pointer rounds its queries
    and keys to bf16 (Pointer.project): its cached prompt differs from alone by 2.5e-4 without LIFT (measured)."""
    errs = {}
    for name, kw in (("", {}), (" with CPLM", dict(cplm=True))):
        m = tiny(**CONFIGS["plain transformer"], **kw, lift=True)
        with torch.no_grad():
            s = torch.randint(1, 512, (150,))
            seq = one_doc(150)
            m.refine(s, seq)
            errs["alone" + name] = gap(m, m(s, seq), lift_dense(m, s))
            P, C1, C2, X, P2, C3 = (torch.randint(1, 512, (n,)) for n in (70, 5, 80, 30, 2, 10))
            parts = [(P, 0, -1), (C1, 70, 0), (C2, 70, 0), (X, 0, -1), (P2, 0, -1), (C3, 2, 4)]
            cu = torch.tensor([0] + [len(t) for t, _, _ in parts]).cumsum(0)
            seq = Seq(cu.int(), cu, torch.cat([torch.arange(a, a + len(t)) for t, a, _ in parts]), 150,
                      parent=[u for _, _, u in parts])
            idx = torch.cat([t for t, _, _ in parts])
            m.refine(idx, seq)
            got = m(idx, seq).split([len(t) for t, _, _ in parts])
            alone = [lift_dense(m, torch.cat(s)) for s in ((P, C1), (P, C2), (X,), (P2, C3))]
            errs["prefix sharing" + name] = max(gap(m, a, b) for a, b in [
                (got[0], alone[0][:70]), (got[1], alone[0][70:]), (got[2], alone[1][70:]), (got[3], alone[2]),
                (got[4], alone[3][:2]), (got[5], alone[3][2:])])
            Q, S, C4 = (torch.randint(1, 512, (n,)) for n in (128, 2, 12))
            cap = one_doc(128)
            cap.capture = {"n": 128}
            m.refine(Q, cap)
            m(Q, cap)
            del cap.capture["n"]
            parts = [(P, 128, -1), (C1, 198, 0), (C2, 198, 0), (X, 128, -1), (S, 128, -1), (C4, 130, 4)]
            cu = torch.tensor([0] + [len(t) for t, _, _ in parts]).cumsum(0)
            seq = Seq(cu.int(), cu, torch.cat([torch.arange(a, a + len(t)) for t, a, _ in parts]), 80,
                      parent=[u for _, _, u in parts], prefix=cap.capture)
            idx = torch.cat([t for t, _, _ in parts])
            m.refine(idx, seq)
            got = m(idx, seq).split([len(t) for t, _, _ in parts])
            alone = [lift_dense(m, torch.cat(s)) for s in ((Q, P, C1), (Q, P, C2), (Q, X), (Q, S, C4))]
            errs["cached prompt" + name] = max(gap(m, a, b) for a, b in [
                (got[0], alone[0][128:198]), (got[1], alone[0][198:]), (got[2], alone[1][198:]),
                (got[3], alone[2][128:]), (got[4], alone[3][128:130]), (got[5], alone[3][130:])])
    assert all(e < (2e-3 if "CPLM" in k else 1e-5) for k, e in errs.items()), errs
    print("ok  LIFT's refined scoring matches the dense reference, each sequence alone: "
          + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))


def test_lift_decode():
    """LIFT generation (chrysalis/generate.py, serve.py): a 300-token prompt prefilled refined once in fixed-size chunks
    (256, then 64 with pads), each chunk's first row reading the first pass's prediction before it, then 19 tokens
    decoded one at a time, each reading the prediction of the step before it (Cache.lift), equal a full forward fed the
    same states: the first pass's along the prompt, then the prefill's last and every step's. Per architecture (with
    CPLM, the mixture's log-probabilities; its states: test_lift_cplm_state), with the decoding tests' bounds (bf16
    roundings on purpose: see test_decode_matches_forward)."""
    for name, kw in CONFIGS.items():
        m = tiny(**kw, lift=True)
        idx = torch.randint(1, 512, (319,))
        with torch.no_grad():
            cache = Cache(len(m.blocks), max_len=512)
            got, preds = [prefill(m.chunk, idx[:300], cache, m)], [tuple(t.clone() for t in cache.lift)]
            for t in range(300, 319):
                got.append(m.decode(idx[t:t + 1], torch.tensor([t]), cache)[-1])
                cache.pos += 1
                preds.append(tuple(t.clone() for t in cache.lift))
            for g, p in zip(got, preds if m.pointer is None else ()):  # the state each next token reads: from these
                assert all(torch.equal(a, b) for a, b in zip(p, m.lift_state(g[None]))), name  # logits
            first = one_doc(300)
            m.refine(idx[:300], first)  # the prompt's first pass, as prefill ran it
            seq = one_doc(319)
            seq.lift = tuple(torch.cat([f[:299]] + [p[j] for p in preds]) for j, f in enumerate(first.lift))
            full = m(idx, seq)[299:]
        err = gap(m, torch.stack(got), full)
        rounds = kw.get("attn_every", 2) > 1
        assert err < (2e-2 if rounds else 1e-5), (name, err)
        print(f"ok  LIFT decoding (refined prefill in chunks, then each step's state) matches a full forward fed the "
              f"same states ({name}): max rel. diff {err:.1e}")


def test_lift_cplm_state():
    """With CPLM, LIFT's own state (Model.lift_state) comes from the LM distribution over the real vocabulary, not the
    mixture: <copy> is never one of its tokens, even where its logit (the gate) is the largest, and the rest are the
    head's 12 likeliest; decoding takes it from the head's logits, not from its output (the mixture). Without CPLM,
    that token is one like any other."""
    logits = torch.randn(50, 512)
    logits[:, COPY] = 100.0
    m = tiny(**CONFIGS["plain transformer"], lift=True, cplm=True)
    ids, w = m.lift_state(logits)
    v, i = logits.index_fill(1, torch.tensor([COPY]), float("-inf")).topk(12)
    assert (ids != COPY).all() and torch.equal(ids, i) and torch.allclose(w, v.softmax(-1))
    cache, h = Cache(len(m.blocks)), torch.randn(1, 64)
    m._carry(cache, h, torch.zeros(1, 512))  # a decoding step's output, here no distribution at all
    assert all(torch.equal(a, b) for a, b in zip(cache.lift, m.lift_state(m.logits(h))))
    assert (tiny(**CONFIGS["plain transformer"], lift=True).lift_state(logits)[0][:, 0] == COPY).all()
    print("ok  LIFT's state with CPLM: the LM distribution's 12 likeliest, never <copy>, taken from the head's logits")


def test_lift_decode_devices():
    """test_lift_decode on each accelerator here, at a width whose decoding runs the Metal kernels on a Mac (head_dim
    128: the delta rule's and attention's decoding steps; the packs' kernels for the full forward), as generate.load
    stores the weights (bf16 linear layers), under bf16 autocast; on CUDA, FLA's and flash attention's for the full
    forward. Decoding with LIFT's states equals the full forward fed the same states within those kernels' own bf16
    differences (the same model without LIFT: up to 3.6e-2 on MPS over 3 seeds, measured; a wrong state moves it by
    ~0.5). No MoE: a random router's near-ties flip experts between the two paths (0.25 without LIFT)."""
    devs = [dev for dev, ok in (("mps", torch.backends.mps.is_available()), ("cuda", torch.cuda.is_available())) if ok]
    out = []
    for dev in devs:
        torch.manual_seed(0)
        m = Model(Config(vocab=512, d=256, layers=4, d_ff=768, head_dim=128, kv_heads=2, attn_every=2,
                         residual="attnres", attnres_blocks=2, engram_rows=101, engram_layers=(1,), tokenizer=TOK,
                         lift=True))
        for p in m.parameters():
            p.data.normal_(0, 0.05)
        for mod in m.modules():
            if isinstance(mod, torch.nn.Linear):
                mod.weight.data = mod.weight.data.to(torch.bfloat16)
        m = m.to(dev).eval()
        idx = torch.randint(1, 512, (339,), device=dev)
        with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16):
            cache = Cache(len(m.blocks), max_len=512)
            got, preds = [prefill(m.chunk, idx[:300], cache, m)], [tuple(t.clone() for t in cache.lift)]
            for t in range(300, 339):
                got.append(m.decode(idx[t:t + 1], torch.tensor([t], device=dev), cache)[-1])
                cache.pos += 1
                preds.append(tuple(t.clone() for t in cache.lift))
            first = Seq(torch.tensor([0, 300], device=dev).int(), torch.tensor([0, 300], device=dev),
                        torch.arange(300, device=dev), 300)
            m.refine(idx[:300], first)
            seq = Seq(torch.tensor([0, 339], device=dev).int(), torch.tensor([0, 339], device=dev),
                      torch.arange(339, device=dev), 339)
            seq.lift = tuple(torch.cat([f[:299]] + [p[j] for p in preds]) for j, f in enumerate(first.lift))
            full = m(idx, seq)[299:]
        err = ((torch.stack(got) - full).abs().max() / full.abs().max()).item()
        assert err < 5e-2, (dev, err)
        out.append(f"{dev} {err:.1e}")
    print("ok  LIFT decoding on the accelerators' kernels matches their full forward fed the same states: "
          + (", ".join(out) or "no accelerator here"))


def test_mult_merge():
    """Learnable multipliers and the PC layer: chrysalis.generate.load merges each W_eff into its matrix (as eval/core.load
    does), with every lever whose matrices carry multipliers (ExoFormer's anchors, LIFT, CPLM's pointer, Engram), and KHA
    beside them.
    On the CPU the merged model's outputs equal the unmerged model's (its W_eff caches) bit for bit, both under the
    decoding autocast; on the other devices here (a Mac: the Metal kernels, which read weights as stored) they match to
    bf16 precision, on a dense model without CPLM (with experts, bf16 noise can flip a near-tie top-k pick; CPLM's
    log-probabilities would hide the logits' differences under its -69 floor)."""
    import json
    import tempfile

    from safetensors.torch import save_file

    from chrysalis.generate import load
    from chrysalis.model import mults, power_iters
    devs = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []) + (["cuda"] if torch.cuda.is_available() else [])
    idx, cu = torch.randint(2, 512, (150,)), torch.tensor([0, 90, 150])
    pos = torch.cat([torch.arange(90), torch.arange(60)])
    levers = dict(act="polynorm", kha=True, exo=True, value_residual=True, lift=True, mult=True, pc=True)
    for experts in (4, 0):
        m = tiny(**{**CONFIGS["chrysalis (gdn, attention, AttnRes, Engram, MoE)"], "moe_experts": experts, "cplm": experts > 0},
                 **levers)
        with torch.no_grad():
            for _, mu in mults(m):
                mu.r.normal_(0, 0.3)
                mu.c.normal_(0, 0.3)
        power_iters(mults(m))
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            want = m(idx, Seq(cu.int(), cu, pos, 90)).float()
        with tempfile.TemporaryDirectory() as d:
            save_file(m.state_dict(), f"{d}/model.safetensors")
            json.dump(dict(config=vars(m.c)), open(f"{d}/meta.json", "w"))
            for dev in devs if not experts else ["cpu"]:
                merged, _ = load(d, torch.device(dev))
                assert not any(".mult" in k for k in merged.state_dict())
                with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16):
                    got = merged(idx.to(dev), Seq(cu.int().to(dev), cu.to(dev), pos.to(dev), 90, cu_cpu=cu)).float().cpu()
                err = ((got - want).abs().max() / want.abs().max()).item()
                assert err == 0 if dev == "cpu" else err < 2e-2, (experts, dev, err)
                print(f"ok  multipliers and PC merged at load ({'MoE, CPLM' if experts else 'dense'}, {dev}) give the "
                      f"unmerged model's outputs: max rel. diff {err:.1e}")


def test_width_growth_load():
    """Width growth's checkpoints through the Mac's loader (chrysalis.generate.load, from each checkpoint's meta.json):
    the narrow model before the growth (2 heads of 128 at d 128: heads no longer follow d) and the model width growth
    makes of it (chrysalis/model.widen: d 256, the FFNs twice as wide), with DAR, PolyNorm, Engram with Memory Grafting,
    KHA, ExoFormer, the value residual, MoME in pairs, the bigram table, Canon, CPLM, LIFT, learnable multipliers and PC.
    On the CPU each loaded model gives its saved model's outputs bit for bit; on each device here (a Mac: MPS, with the
    Metal kernels at head_dim 128) the grown model gives the narrow one's outputs within bf16."""
    import dataclasses
    import json

    from safetensors.torch import save_file

    from chrysalis.generate import load
    from chrysalis.model import mults, power_iters, widen
    devs = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []) + (["cuda"] if torch.cuda.is_available() else [])
    small = tiny(d=128, heads=2, head_dim=128, kv_heads=2, d_ff=256, residual="dar", act="polynorm", engram_rows=101,
                 engram_layers=(1, 2), graft=True, kha=True, exo=True, value_residual=True, mome_rows=256, mome_slots=8,
                 mome_group=2, bigram=True, canon=True, gdn_h0=True, cplm=True, lift=True, mult=True, pc=True)
    with torch.no_grad():
        for mo in small.momes:  # MoME's slots picked with clear margins: random gates leave many near-ties
            mo.gate.bias.normal_(0, 4.0)
    power_iters(mults(small))
    c = dataclasses.replace(small.c, d=256, d_ff=512)
    wide = Model(c).eval()
    wide.graft_dir = small.graft_dir
    with torch.no_grad():
        old = small.state_dict()
        for k, v in wide.state_dict().items():
            v.copy_(widen(k, old[k], v.shape, c))
    idx, cu = torch.randint(2, 512, (300,)), torch.tensor([0, 180, 300])
    pos = torch.cat([torch.arange(180), torch.arange(120)])
    centred = lambda t: t - t.mean(-1, keepdim=True)  # noqa: E731  (CPLM's log-probabilities sit near -log V)
    errs = []
    with tempfile.TemporaryDirectory() as d:
        for name, m in (("narrow", small), ("wide", wide)):
            os.makedirs(f"{d}/{name}")
            save_file({k: v.contiguous() for k, v in m.state_dict().items()}, f"{d}/{name}/model.safetensors")
            json.dump(dict(config=vars(m.c)), open(f"{d}/{name}/meta.json", "w"))
        for dev in devs:
            out = {}
            for name, m in (("narrow", small), ("wide", wide)):
                mac, _ = load(f"{d}/{name}", torch.device(dev))
                assert (mac.c.d, mac.c.heads) == (m.c.d, 2)
                mac.graft_dir = small.graft_dir
                seq = Seq(cu.int().to(dev), cu.to(dev), pos.to(dev), 180, cu_cpu=cu)
                with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16):
                    out[name] = mac(idx.to(dev), seq).float().cpu()
                    if dev == "cpu":
                        assert torch.equal(out[name], m(idx, Seq(cu.int(), cu, pos, 180)).float()), name
            errs.append((dev, ((centred(out["wide"]) - centred(out["narrow"])).norm() / centred(out["narrow"]).norm()).item()))
            assert errs[-1][1] < 3e-2, errs
    print("ok  width growth's checkpoints through generate.load (narrow: 2 heads of 128 at d 128; grown: d 256): bit for "
          "bit on the CPU, and the grown model's outputs the narrow one's within bf16: "
          + ", ".join(f"{dev} {e:.1e}" for dev, e in errs))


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
    It must emit exactly what a step-by-step loop does: greedy, with penalties, and with DRY, on every device here,
    for a model and for one that samples from the CPLM mixture."""
    devs = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []) + (["cuda"] if torch.cuda.is_available() else [])
    names = ("chrysalis (gdn, attention, AttnRes, Engram, MoE)", "chrysalis with CPLM")
    for dev, name in ((d, n) for d in devs for n in names):
        m = tiny(**CONFIGS[name]).to(dev)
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
        print(f"ok  pipelined generation emits what a step-by-step loop does ({dev}, {name}: greedy, penalties, DRY)")


def test_cplm_scorer():
    """eval/core.py's scorer on a CPLM model, packed as it packs: four questions whose choices share their prompt, all
    continuing a cached prompt (off CUDA; on CUDA, whole documents). Each choice's mean answer loss equals the training
    definition's (kernels.reference: the pointer's mass on the target, copy_mix) from its full sequence run alone, and
    its every-token-the-argmax flag that of the mixture over the whole vocabulary (Model.forward) for that sequence:
    each question's first choice is that mixture's greedy continuation, so those flags are true."""
    sys.path.insert(0, os.path.join(ROOT, "eval"))
    import core
    from kernels.reference import copy_mix, copy_pointer

    dev, g = core.DEVICE, torch.Generator().manual_seed(0)
    m = tiny(**{**CONFIGS["chrysalis with CPLM"], "linear": "gdn"}).to(dev)
    rnd = lambda n: torch.randint(16, 48, (n,), generator=g).tolist()  # noqa: E731  (32 ids: answers repeat earlier ones)
    share = dev.type != "cuda"  # as core.core
    base, prompt, units = 128 if share else 0, rnd(128), []
    for i in range(4):
        question = greedy = prompt + rnd(60 + 30 * i)
        for _ in range(3):
            with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16):
                greedy = greedy + [int(m(torch.tensor(greedy, device=dev), one_doc(len(greedy), dev))[-1].argmax())]
        choices = [greedy] + [question + rnd(2 + j) for j in range(2)]
        units.append((choices, [(len(question), len(c)) for c in choices]))
    pack = core.Pack(share)
    for toks, spans in units:
        pack.add(toks, spans, base)
    losses, hits = core.forward_packed(m, pack, prefix=core.prompt_cache(m, prompt) if base else None)
    want_l, want_h = [], []
    for toks, spans in units:
        for t, (s, e) in zip(toks, spans):
            x, seq = torch.tensor(t, device=dev), one_doc(len(t), dev)
            y = torch.cat([x[1:], x.new_full((1,), -1)])
            with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16):
                h, full = m.trunk(x, seq), m(x, seq)
                lp = m.logits(h).log_softmax(-1)
                q, k = m.pointer.project(h)
            p_copy, a_sink = copy_pointer(q, k, m.pointer.sink, x, y, seq.cu32)
            p = copy_mix(lp.gather(1, y.clamp(min=0)[:, None])[:, 0].exp(), lp[:, COPY].exp(), p_copy, a_sink)
            want_l.append(-p[s - 1:e - 1].log().mean().item())
            want_h.append(bool((full[s - 1:e - 1].argmax(-1) == x[s:e]).all()))
    err = max(abs(a - b) / b for a, b in zip(losses, want_l))
    assert err < 2e-2 and hits == want_h, (err, hits, want_h)  # bf16 roundings: see test_decode_matches_forward
    how = "shared prompts, cached prompt" if share else "whole documents"
    print(f"ok  CPLM scorer ({dev}, {how}): answer losses vs the training definition max rel. diff {err:.1e}; argmax "
          f"flags equal the dense mixture's ({sum(hits)} of {len(hits)} true)")


REF = os.path.join(ROOT, "data", "cplm_cuda.safetensors")


def test_cplm_matches_cuda(path=REF):
    """The Mac's CPLM mixture equals CUDA's. With CUDA, writes `path`: a seeded CPLM model's weights, a pack of four
    documents, CUDA's final states (trunk under autocast) and the training path's log-probability of each next token
    (K9's pointer, the head's logits, copy_mix), from fp32 logits and from autocast's. On a Mac, with the file copied
    over (rsync), checks the mixture the scorer and sampler use (Model.mixture): from CUDA's states with fp32 logits,
    to fp32 rounding; from CUDA's states under autocast, as scoring runs, to the bf16 rounding of the logits; end to end
    (the trunk on the Mac's fast path), to bf16 rounding. The gate's head row is 3x a unit vector (alpha up to ~0.9),
    about 4x the other rows: a larger one magnifies the trunks' own bf16 difference in the gate logit."""
    from safetensors.torch import load_file, save_file
    from kernels.reference import copy_mix

    c, lengths = Config(vocab=512, d=256, layers=4, d_ff=512, cplm=True, tokenizer=TOK), [300, 1, 200, 523]
    cu = torch.tensor([0] + lengths).cumsum(0)
    pos = torch.cat([torch.arange(n) for n in lengths])
    if torch.cuda.is_available():
        torch.manual_seed(0)
        m = Model(c)
        for p in m.parameters():
            p.data.normal_(0, 0.05)
        m.head.weight.data[COPY] = F.normalize(torch.randn(c.d), dim=0) * 3
        m.pointer.gain.data.fill_(1.0)
        m = m.cuda().eval()
        idx = torch.randint(16, 80, (len(pos),))
        y = torch.where(pos[1:] > 0, idx[1:], -1)
        y = torch.cat([y, y.new_full((1,), -1)])
        x, yc, seq = idx.cuda(), y.cuda(), Seq(cu.int().cuda(), cu.cuda(), pos.cuda(), max(lengths), cu_cpu=cu)

        def training(logits, h):  # K9's p_copy and a_sink, the head's distribution, copy_mix
            lp = logits.log_softmax(-1)
            p_copy, a_sink = m.pointer(h, x, yc, seq)
            return copy_mix(lp.gather(1, yc.clamp(min=0)[:, None])[:, 0].exp(), lp[:, COPY].exp(), p_copy, a_sink).log()

        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = m.trunk(x, seq)
                e2e = training(m.logits(h), h)
            exact = training(m.logits(h), h)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        save_file({**{f"w.{k}": v.contiguous().cpu() for k, v in m.state_dict().items()}, "idx": idx, "y": y,
                   "h": h.float().cpu(), "exact": exact.cpu(), "e2e": e2e.cpu()}, path)
        print(f"ok  CPLM reference written on CUDA: {path} (copy it to a Mac's data/ for the check there)")
    elif torch.backends.mps.is_available() and os.path.exists(path):
        f, dev = load_file(path), torch.device("mps")
        m = Model(c)
        m.load_state_dict({k[2:]: v for k, v in f.items() if k.startswith("w.")})
        m = m.to(dev).eval()
        x, y, h = f["idx"].to(dev), f["y"].to(dev), f["h"].to(dev)
        seq, ok = Seq(cu.int().to(dev), cu.to(dev), pos.to(dev), max(lengths), cu_cpu=cu), f["y"] >= 0
        at = lambda lp: lp.gather(1, y.clamp(min=0)[:, None])[:, 0].float().cpu()  # noqa: E731
        with torch.no_grad():
            got = at(m.mixture(h, x, seq)(m.logits(h), torch.arange(len(x), device=dev)))
            with torch.autocast("mps", dtype=torch.bfloat16):
                scored, e2e = at(m.predict(h, x, seq)), at(m(x, seq))
        gap = lambda a, b: ((a - b)[ok].abs().max() / b[ok].abs().max()).item()  # noqa: E731
        exact, same, end = gap(got, f["exact"]), gap(scored, f["e2e"]), gap(e2e, f["e2e"])
        assert exact < 1e-4 and same < 1e-2 and end < 2e-2, (exact, same, end)  # end: see test_decode_matches_forward
        print(f"ok  the Mac's CPLM mixture equals CUDA's: from CUDA's states max rel. diff {exact:.1e} (fp32 logits), "
              f"{same:.1e} (autocast, as scoring runs); end to end (Metal trunk) {end:.1e}")
    else:
        print(f"skip  CPLM against CUDA: needs CUDA (writes {path}) or a Mac with that file")


def test_lift_devices():
    """LIFT's input layer (chrysalis.model.Lift: the state input and the SwiGLU fusion), forward, at Chrysalis 6's width,
    with and without the teacher's states: on each accelerator here (MPS on a Mac, CUDA on the box) as generate.load
    stores the weights (bf16 linear layers) under bf16 autocast, against fp32 on the CPU. Both match it to bf16
    precision, so they compute the same function: a Mac scores what CUDA trained."""
    import copy

    from chrysalis.model import Embedding, Lift
    torch.manual_seed(0)
    vocab, d, lengths = 4096, 768, [700, 300, 1]
    embed, lift = Embedding(vocab, d), Lift(d)
    with torch.no_grad():
        lift.down.weight.normal_(0, 0.02)  # zero at init: the fusion would add nothing to compare
        for norm in (lift.hn, lift.en):
            norm.w.normal_(0, 0.1)
    n, cu = sum(lengths), torch.tensor([0] + lengths).cumsum(0)
    pos, idx = torch.cat([torch.arange(k) for k in lengths]), torch.randint(0, vocab, (n,))
    ids, cnt = torch.randint(0, vocab, (n, 12)), torch.randint(0, 4, (n, 12)).float()
    devs = [dev for dev, ok in (("mps", torch.backends.mps.is_available()), ("cuda", torch.cuda.is_available())) if ok]
    errs = []
    for states in (True, False):
        out = {}
        for dev in ["cpu"] + devs:
            e, f = copy.deepcopy(embed).to(dev), copy.deepcopy(lift).to(dev)
            if dev != "cpu":
                for lin in (f.s, f.gate, f.up, f.down):
                    lin.weight.data = lin.weight.data.to(torch.bfloat16)
            seq = Seq(cu.int().to(dev), cu.to(dev), pos.to(dev), max(lengths),
                      lift=(ids.to(dev), cnt.to(dev)) if states else None)
            with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=dev != "cpu"):
                h = e(idx.to(dev))
                out[dev] = (f(h, f.states(seq, e.weight)) - h).float().cpu()  # what the fusion adds (h is exact everywhere)
        for dev in devs:
            err = ((out[dev] - out["cpu"]).norm() / out["cpu"].norm()).item()
            assert err < 2e-2, (dev, states, err)  # bf16 roundings of every operand and output: ~7e-3
            errs.append(f"{dev} {'with' if states else 'without'} states {err:.1e}")
    print("ok  LIFT's input layer in bf16 vs fp32 on the CPU (relative error): " + (", ".join(errs) or "no accelerator here"))


if __name__ == "__main__":
    test_width_growth_load()
    test_chunked_delta_rule_matches_recurrence()
    test_unit_lower_inverse()
    test_decode_matches_forward()
    test_fixed_shape_paths_match_forward()
    test_packed_documents_stay_apart()
    test_prefix_sharing()
    test_prompt_cache()
    test_dar_devices()
    test_mult_merge()
    test_filters()
    test_penalties()
    test_dry_matches_reference()
    test_draws_follow_the_distribution()
    test_draw_applies_dry()
    test_looping()
    test_pipelined_generation()
    test_lift_devices()
    test_cplm_scorer()
    test_cplm_matches_cuda()
    test_lift_refined_scoring()
    test_lift_decode()
    test_lift_cplm_state()
    test_lift_decode_devices()
