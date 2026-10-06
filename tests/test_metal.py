"""Metal kernels (kernels/metal.py) against the PyTorch paths they replace, on the MPS device: the decoding kernels
eager and compiled, and the evaluation-pack kernels. Runs on a Mac: python tests/test_metal.py"""
import dataclasses
import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "eval"))
import core  # noqa: E402  (eval/core.py: first, so its MPS allocator settings apply before any MPS tensor exists)
import chrysalis.model as M  # noqa: E402
from kernels import metal, reference  # noqa: E402
from chrysalis.model import Attention, Config, LinearAttention, MoE, Seq  # noqa: E402

TOK = os.path.join(ROOT, "tokenizer/tokenizer.json")
DEV = torch.device("mps")  # the tests run only where MPS exists (see __main__)


def fast(test):
    """Runs a test of the evaluation fast path (chrysalis.model.FAST_EVAL) with it on, whatever the environment says."""
    def run():
        was, M.FAST_EVAL = M.FAST_EVAL, True
        try:
            test()
        finally:
            M.FAST_EVAL = was
    run.__name__ = test.__name__
    return run


def both(f, *args):
    """f(*args) with the Metal kernels and with the PyTorch paths, under the decoding step's autocast."""
    out = []
    for on in (True, False):
        M.METAL = on
        with torch.no_grad(), torch.autocast("mps", dtype=torch.bfloat16):
            out.append(f(*args).float())
    M.METAL = True
    return out


def close(a, b):
    return ((a - b).abs().max() / b.abs().max()).item()


def test_moe_decode():
    """One token through a MoE layer: router, top-k, the chosen and shared experts. Every routing decision must match
    and the output agree to bf16 precision (each matmul output is rounded to bf16 on both paths, but their fp32 sums
    run in different orders), eager and compiled, for 40 tokens and two shapes."""
    for d, d_ff, E, k in ((768, 2048, 32, 3), (256, 768, 8, 2)):
        torch.manual_seed(0)
        c = Config(vocab=512, d=d, layers=2, d_ff=d_ff, moe_experts=E, moe_topk=k, moe_shared=1, tokenizer=TOK)
        m = MoE(c).eval()
        assert metal.moe_fits(E, k, d, m.f), "this shape would test the PyTorch path against itself"
        for p in m.parameters():
            p.data.normal_(0, 0.05)
        m.bias.normal_(0, 0.1)
        for lin in (m.router, m.shared.gate, m.shared.up, m.shared.down):  # as generate.load() stores them
            lin.weight.data = lin.weight.data.to(torch.bfloat16)
        m = m.to(DEV)
        m.sync()
        compiled = torch.compile(m, dynamic=False)
        worst = 0.0
        for t in range(40):
            x = torch.randn(1, d, device=DEV)
            for f in (m, compiled):
                got, ref = both(f, x)
                worst = max(worst, close(got, ref))
        assert worst < 1e-2, (d, E, worst)
        print(f"ok  MoE decoding step (d {d}, {E} experts, top-{k} + shared), eager and compiled: max rel. diff {worst:.1e}")


def test_attend_decode():
    """A full-attention layer decoding 300 tokens one at a time from its cache (GQA 6:2, head dim 128, sink, output
    gate, KHA values, ExoFormer's anchors): the Metal attention reads only the keys so far, PyTorch masks the whole
    buffer. Every step must agree to bf16 precision, eager and compiled."""
    torch.manual_seed(0)
    c = Config(vocab=512, d=768, layers=2, d_ff=2048, head_dim=128, kv_heads=2, kha=True, exo=True, tokenizer=TOK)
    m = Attention(c).eval()
    for p in m.parameters():
        p.data.normal_(0, 0.05)
    m.exo.lam.data.normal_(1, 0.2)
    for lin in (m.qkv, m.gate, m.o, m.kha.up, m.kha.down, m.exo.w1, m.exo.w2):
        lin.weight.data = lin.weight.data.to(torch.bfloat16)
    m = m.to(DEV)
    compiled = torch.compile(m, dynamic=False)
    worst = {}
    for name, f in (("eager", m), ("compiled", compiled)):
        caches, cu = [{"cap": 512}, {"cap": 512}], torch.tensor([0, 1], device=DEV)
        for t in range(300):
            x, anchors = torch.randn(1, 768, device=DEV), torch.randn(1, 14, 128, device=DEV).bfloat16()
            seq = Seq(cu.int(), cu, torch.tensor([t], device=DEV), 512, anchors=anchors)
            out = []
            for on, cache in zip((True, False), caches):
                M.METAL = on
                with torch.no_grad(), torch.autocast("mps", dtype=torch.bfloat16):
                    out.append(f(x, seq, cache).float())
            M.METAL = True
            worst[name] = max(worst.get(name, 0.0), close(*out))
    assert max(worst.values()) < 1e-2, worst
    print(f"ok  attention decoding over 300 cached tokens: max rel. diff eager {worst['eager']:.1e}, compiled {worst['compiled']:.1e}")


def test_gdn_decode():
    """Two Gated DeltaNet layers with the value residual, the first handing its values on and the second mixing them in:
    a 40-token prompt through the PyTorch path, then 300 decoding steps on both paths from copies of their caches.
    Outputs, the delta-rule states and the convolution windows must agree, eager and compiled."""
    torch.manual_seed(0)
    c = Config(vocab=512, d=768, layers=2, d_ff=2048, head_dim=128, value_residual=True, tokenizer=TOK)
    layers = [LinearAttention(c, first=True).eval(), LinearAttention(c).eval()]
    for m in layers:
        for p in m.parameters():
            p.data.normal_(0, 0.05)
        m.conv.weight.data.normal_(0, 0.5)
        for lin in (m.qkv, m.b, m.a, m.gate, m.o):
            lin.weight.data = lin.weight.data.to(torch.bfloat16)
    layers[1].vres.data.normal_(0.5, 0.2)
    layers = [m.to(DEV) for m in layers]
    cu = torch.tensor([0, 40], device=DEV)
    prompt, seq = [{}, {}], Seq(cu.int(), cu, torch.arange(40, device=DEV), 40)
    with torch.no_grad(), torch.autocast("mps", dtype=torch.bfloat16):
        for m, cache in zip(layers, prompt):
            m(torch.randn(40, 768, device=DEV), seq, cache)
    cu = torch.tensor([0, 1], device=DEV)
    for name, fs in (("eager", layers), ("compiled", [torch.compile(m, dynamic=False) for m in layers])):
        caches, worst = [[{k: v.clone() for k, v in p.items()} for p in prompt] for _ in range(2)], 0.0
        for t in range(300):
            xs = torch.randn(2, 1, 768, device=DEV)
            out = []
            for on, cs in zip((True, False), caches):
                M.METAL = on
                seq = Seq(cu.int(), cu, torch.tensor([40 + t], device=DEV), 41 + t)
                with torch.no_grad(), torch.autocast("mps", dtype=torch.bfloat16):
                    out.append(torch.cat([f(x, seq, cache).float() for f, x, cache in zip(fs, xs, cs)]))
            M.METAL = True
            worst = max(worst, close(*out))
        state = max(close(a["state"], b["state"]) for a, b in zip(*caches))
        conv = max(close(a["conv"].float(), b["conv"].float()) for a, b in zip(*caches))
        assert worst < 1e-2 and state < 1e-2 and conv == 0, (name, worst, state, conv)
        print(f"ok  Gated DeltaNet decoding, 300 steps ({name}): max rel. diff output {worst:.1e}, final state {state:.1e}")


@fast
def test_gdn_pack():
    """A Gated DeltaNet layer over an evaluation pack (LinearAttention._packed) with its Metal kernels (convolution and
    normalization into the chunk layout, the triangular solve, the recurrence) against its PyTorch path, under autocast
    as scoring runs it: documents of 1 to 300 tokens, and continuations of a shared prompt (Seq.parent) that start
    from its state. To bf16 precision: the convolution and solve sum in another order."""
    torch.manual_seed(0)
    c = Config(vocab=512, d=768, layers=2, d_ff=2048, head_dim=128, tokenizer=TOK)
    m = LinearAttention(c).eval()
    for p in m.parameters():
        p.data.normal_(0, 0.05)
    m.conv.weight.data.normal_(0, 0.5)
    m = m.to(DEV)
    lens, parent = [300, 1, 130, 70, 5, 80, 64], [-1, -1, -1, -1, 3, 3, -1]
    pos = torch.cat([torch.arange(70 if up >= 0 else 0, (70 if up >= 0 else 0) + n) for n, up in zip(lens, parent)])
    cu = torch.tensor([0] + lens).cumsum(0)
    seq = Seq(cu.int().to(DEV), cu.to(DEV), pos.to(DEV), 300, cu_cpu=cu, parent=parent)
    x = torch.randn(sum(lens), 768, device=DEV)
    got, ref = both(lambda x: m._packed(x, seq), x)
    err = close(got, ref)
    assert err < 1e-2, err
    print(f"ok  Gated DeltaNet over a pack with shared prompts (Metal prep, solve and recurrence): max rel. diff {err:.1e}")


@fast
def test_attend_pack():
    """Attention over an evaluation pack (Attention._attend_packed: documents batched by size, a continuation over its
    prompt's keys) against _attend on each document's full sequence, as the scorer ran it."""
    torch.manual_seed(0)
    c = Config(vocab=512, d=768, layers=2, d_ff=2048, head_dim=128, kv_heads=2, tokenizer=TOK)
    m = Attention(c).to(DEV)
    lens, parent = [300, 40, 130, 128, 5, 80, 33], [-1, -1, -1, -1, 3, 3, -1]  # real documents: 15 tokens and up
    pos = torch.cat([torch.arange(128 if up >= 0 else 0, (128 if up >= 0 else 0) + n) for n, up in zip(lens, parent)])
    cu = torch.tensor([0] + lens).cumsum(0)
    seq = Seq(cu.int().to(DEV), cu.to(DEV), pos.to(DEV), 300, cu_cpu=cu, parent=parent)
    q = torch.randn(sum(lens), 6, 128, device=DEV).to(torch.bfloat16)
    k, v = (torch.randn(sum(lens), 2, 128, device=DEV).to(torch.bfloat16) for _ in range(2))
    same, worst = 0, 0.0
    with torch.no_grad(), torch.autocast("mps", dtype=torch.bfloat16):
        y, lse = m._attend_packed(q, k, v, seq)
        for i, (s0, s1) in enumerate(zip(cu.tolist(), cu[1:].tolist())):
            rows = torch.arange(s0, s1)
            if parent[i] >= 0:  # the full sequence: the prompt, then this continuation
                rows = torch.cat([torch.arange(int(cu[parent[i]]), int(cu[parent[i] + 1])), rows])
            p = pos[rows].to(DEV)
            ry, rl = m._attend(q[rows], k[rows], v[rows], p, p)
            n = s1 - s0
            same += torch.equal(y[s0:s1], ry[-n:]) and torch.equal(lse[:, s0:s1], rl[:, -n:])
            worst = max(worst, close(y[s0:s1].float(), ry[-n:].float()), (lse[:, s0:s1] - rl[:, -n:]).abs().max().item())
    assert worst < 1e-2, worst  # bitwise for long documents; MPS picks other matmul kernels for short ones
    print(f"ok  attention over a pack with shared prompts against _attend per document: {same} of {len(lens)} bitwise, "
          f"max rel. diff {worst:.1e}")


@fast
def test_levers_pack():
    """An attention layer with KHA values, ExoFormer's anchors (non-zero weights) and MoME over an evaluation pack with
    shared prompts, as scoring runs it: the fast path (Metal norm and RoPE, MoME values, attention and gates, which get
    KHA's and the anchor mix's outputs, not views of the projections) against the PyTorch path. To bf16 precision."""
    torch.manual_seed(0)
    c = Config(vocab=512, d=768, layers=2, d_ff=2048, head_dim=128, kv_heads=2, mome_rows=512, kha=True, exo=True,
               tokenizer=TOK)
    m = Attention(c).eval()
    for p in m.parameters():
        p.data.normal_(0, 0.05)
    m.exo.lam.data.normal_(1, 0.2)
    m = m.to(DEV)
    lens, parent = [300, 40, 130, 128, 5, 80, 33], [-1, -1, -1, -1, 3, 3, -1]
    pos = torch.cat([torch.arange(128 if up >= 0 else 0, (128 if up >= 0 else 0) + n) for n, up in zip(lens, parent)])
    cu = torch.tensor([0] + lens).cumsum(0)
    seq = Seq(cu.int().to(DEV), cu.to(DEV), pos.to(DEV), 300, cu_cpu=cu, parent=parent,
              anchors=torch.randn(sum(lens), 14, 128, device=DEV).bfloat16())
    idx = torch.randint(0, 512, (sum(lens),), device=DEV)
    got, ref = both(lambda x: m(x, seq, idx=idx), torch.randn(sum(lens), 768, device=DEV))
    err = close(got, ref)
    assert err < 1e-2, err
    print(f"ok  attention with KHA values, anchors and MoME over a pack with shared prompts, fast path vs PyTorch: max "
          f"rel. diff {err:.1e}")


@fast
def test_unit_lower_inverse():
    """The chunked delta rule's (I + L)^-1 for 64 x 64 chunks against an fp64 triangular solve, for nearly parallel
    keys with beta near 1, as on real text."""
    torch.manual_seed(0)
    k = F.normalize(torch.randn(48, 1, 128) + 0.3 * torch.randn(48, 64, 128), dim=-1)
    g = (-torch.rand(48, 64) * 0.1).cumsum(-1)
    decay = (g[..., :, None] - g[..., None, :]).tril().exp()
    lower = ((k * (0.5 + 0.5 * torch.rand(48, 64, 1))) @ k.mT * decay).tril(-1)
    eye = torch.eye(64, dtype=torch.float64)
    ref = torch.linalg.solve_triangular(eye + lower.double(), eye.expand(48, 64, 64), upper=False, unitriangular=True)
    err = ((metal.unit_lower_inverse(lower.to(DEV)).cpu().double() - ref).abs().max() / ref.abs().max()).item()
    assert err < 1e-6, err
    print(f"ok  (I + L)^-1 for 64 x 64 chunks: max rel. diff from fp64 {err:.1e}")


@fast
def test_depth_attn():
    """Depth attention over a pack's stacked bf16 sources (one to 13, of very different scales), one and two queries:
    the Metal kernel against the reference in fp32, as the CUDA path's K7 computes it."""
    torch.manual_seed(0)
    for S, NQ in ((1, 2), (6, 1), (13, 2)):
        src = (torch.randn(S, 3000, 768) * torch.rand(S, 3000, 1) * 4).to(torch.bfloat16).to(DEV)
        qs = torch.randn(NQ, 768, device=DEV) * 0.2
        (out, lse, _), (ref_out, ref_lse) = M.depth_attn(src, qs), reference.depth_attn(src, qs)
        e1, e2 = close(out, ref_out), (lse - ref_lse).abs().max().item()
        assert e1 < 1e-5 and e2 < 1e-5, (S, NQ, e1, e2)
        print(f"ok  depth attention over {S} stacked sources, {NQ} queries: max rel. diff {e1:.1e}, lse {e2:.1e}")


def test_dar():
    """Dual Attention Residuals' Metal kernels over a pack's stacked bf16 stream pairs (one to 13 sources, of very
    different scales), at D 384 and 768 (Chrysalis 6 before and after its width growth), against kernels/reference.py
    in fp32, as the CUDA path's kernels compute them: the history pass for one and two query pairs; the layer pass, the
    mixer's read fused in; the MLP's read, with and without Engram's y; the layer's output pair from a bf16 and an fp32
    (the MoE's mix) MLP output. Outputs kept in bf16 are held to one bf16 rounding."""
    torch.manual_seed(0)
    N, errs = 3000, {}
    rnd = lambda *shape, k=1.0: torch.randn(*shape, device=DEV) * k  # noqa: E731
    bf = lambda *shape, k=1.0: rnd(*shape, k=k).to(torch.bfloat16)  # noqa: E731
    err = lambda key, *e: errs.__setitem__(key, max(errs.get(key, 0), *e))  # noqa: E731
    for D in (384, 768):
        for S, NQ in ((1, 2), (6, 1), (13, 2)):
            src = (torch.randn(S, N, 2, D) * torch.rand(S, N, 2, 1) * 4).to(torch.bfloat16).to(DEV)
            qs = rnd(NQ, 2, D, k=0.2)
            (out, lse), (ref_out, ref_lse) = metal.dar_attn(src, qs, 1e-5), reference.dar_attn(src, qs)
            err("history pass", close(out, ref_out), (lse - ref_lse).abs().max().item())
        w, bias, scale = rnd(4, 2 * D, k=0.05), rnd(4, k=0.5), rnd(2, k=0.5)
        got = metal.dar_layer(src, qs, w, bias, scale, 1e-5)
        want = reference.dar_layer(src, qs, w, bias, scale, torch.float32)
        err("layer pass x, out_1", close(got[0].float(), want[0]), close(got[2].float(), want[2]))
        err("layer pass beta, lse_1", close(got[1], want[1]), (got[3] - want[3]).abs().max().item())
        out, lse, u = got[2], got[3], bf(N, D)
        beta, beta2, rho = rnd(N, 2).sigmoid() * 2, rnd(N, 2).sigmoid() * 2, rnd(N).sigmoid()
        kw, kbias, kscale = rnd(2 * D, k=0.05), rnd((), k=1.0), rnd((), k=0.5)
        for y in (None, bf(N, D)):
            args = (lse, u, beta, y, qs[1], w, bias, scale, kw, kbias, kscale)
            got, want = metal.dar_read2(out, *args, 1e-5), reference.dar_read2(out.float(), *args)
            err("MLP read x", close(got[0].float(), want[0]))
            err("MLP read beta, rho", close(got[1], want[1]), close(got[2], want[2]))
            for m in (bf(N, D), rnd(N, D)):
                want = reference.dar_write(u, beta, y, rho, beta2, m, torch.float32)
                err("output pair", close(metal.dar_write(u, beta, y, rho, beta2, m).float(), want))
    rounded = ("layer pass x, out_1", "MLP read x", "output pair")
    assert all(v < (5e-3 if k in rounded else 1e-5) for k, v in errs.items()), errs  # (one bf16 rounding: 2^-8)
    print("ok  DAR Metal kernels at D 384 and 768 vs the reference: " + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))


@fast
def test_moe_pack():
    """An evaluation pack through a MoE layer: rows sorted by expert, two grouped matmuls, then the Metal gather-and-mix
    (and the PyTorch one) in CUDA's slot order, against the per-expert loop it replaced: the same products, summed in
    another order."""
    torch.manual_seed(0)
    c = Config(vocab=512, d=768, layers=2, d_ff=2048, moe_experts=32, moe_topk=3, moe_shared=1, tokenizer=TOK)
    m = MoE(c).eval()
    for p in m.parameters():
        p.data.normal_(0, 0.05)
    m = m.to(DEV)
    m.sync()
    x = torch.randn(3000, 768, device=DEV)
    with torch.no_grad():
        scores = torch.sqrt(F.softplus(m.router(x).float()))
        idx = (scores + m.bias).topk(3, dim=-1).indices
        w = scores.gather(1, idx)
        w = w / w.sum(-1, keepdim=True)
        ref = torch.zeros_like(x)  # the per-expert loop the pack path replaced (its operations, in its order)
        for e in idx.unique().tolist():
            rows, slot = (idx == e).nonzero(as_tuple=True)
            g, u = (x[rows].to(torch.bfloat16) @ m.wb_gu[e].T).split(m.f, dim=-1)
            h = (F.silu(g.clamp(max=10)) * u.clamp(-10, 10)).to(torch.bfloat16)
            ref[rows] += w[rows, slot, None] * (h @ m.wb_down[e].T).float()
        errs = []
        for on in (True, False):
            M.METAL = on
            errs.append(close(m._experts_portable(x, idx, w), ref))
        M.METAL = True
    assert max(errs) < 1e-5, errs
    print(f"ok  MoE evaluation pack (grouped matmuls; Metal mix, PyTorch mix): max rel. diff from the per-expert loop "
          f"{errs[0]:.1e}, {errs[1]:.1e}")


def test_polynorm():
    """The fused PolyNorm equals chrysalis.model.polynorm's MPS ops rounded to bf16, bit for bit, at every row length
    Chrysalis 6 runs it at (experts, shared expert, dense MLP; before and after its width growth: rows of 128 and 256,
    summed by MPS's chunked reduction, and of 384 to 3072 by its inner one), with an expert's coefficients per row and
    with one set for all; zero rows and large values included. Other widths keep PyTorch's ops (polynorm_fits)."""
    torch.manual_seed(0)
    for L in (128, 256, 384, 512, 768, 1536, 3072):
        for per_row in (True, False):
            x = (torch.randn(2048, L, device=DEV) * torch.rand(2048, 1, device=DEV) * 3).bfloat16()
            x[0], x[1, :7] = 0, 40.0
            a, b = torch.randn(128, 3, device=DEV), torch.randn(128, device=DEV)
            e = torch.randint(0, 128, (2048,), device=DEV) if per_row else None
            with torch.no_grad():
                ref = (M.polynorm(x, a[e], b[e]) if per_row else M.polynorm(x, a[0], b[0])).to(torch.bfloat16)
                got = metal.polynorm(x, a, b, e) if per_row else metal.polynorm(x, a[:1], b[:1])
            assert torch.equal(got.view(torch.int16), ref.view(torch.int16)), (L, per_row)
    print("ok  PolyNorm (one Metal pass) equals its PyTorch ops in bf16, bit for bit, at rows of 128 to 3072")


@fast
def test_lift_top():
    """LIFT's states on the fast path (Model.lift_top: Metal's row_top16, then only the 16 capped and ordered) against
    lift_state on each whole row's capped logits, bit for bit, with and without CPLM's <copy> left out: rows of 65,536
    and of 512 (the tests' tiny vocabulary), ties among the likeliest (duplicated head rows: three-way, and thirteen-way
    across the 12th place)."""
    torch.manual_seed(0)
    for vocab, cplm in ((65536, False), (65536, True), (512, True)):
        m = M.Model(Config(vocab=vocab, d=128, layers=2, d_ff=256, head_dim=64, kv_heads=1, attn_every=2, lift=True,
                           cplm=cplm, tokenizer=TOK)).eval()
        w = m.head.weight.data
        w.normal_(0, 0.05)
        w[[100, 200, 300] if vocab < 2048 else [100, 2000, 40000]] = w[7] * 3
        w[50:63] = w[11] * 2
        w[M.COPY] = w[7] * 4  # the likeliest of all, unless left out
        m = m.to(DEV)
        h = torch.randn(4096, 128, device=DEV)
        h[:2048] += 8 * F.normalize(w[7].to(DEV), dim=0)
        h[1024:3072] += 8 * F.normalize(w[11].to(DEV), dim=0)
        with torch.no_grad(), torch.autocast("mps", dtype=torch.bfloat16):
            got, ref = m.lift_top(h), m.lift_state(m.logits(h))
        assert all(torch.equal(a, b) for a, b in zip(got, ref)), (cplm, (got[0] != ref[0]).any(1).sum().item())
        ties = (ref[1][:, 1:] == ref[1][:, :-1]).any(1).sum().item()
        print(f"ok  LIFT states (Metal top 16, then capped), {'with' if cplm else 'without'} <copy> left out: the same ids "
              f"and weights bit for bit over 4,096 rows of {vocab:,}, {ties} with ties among their 12")


def test_swiglu_rows():
    """The fused SwiGLU equals PyTorch's MPS ops bit for bit on every non-NaN bf16 gate value, both as MoE lays it out
    (a gate-up row split in two) and as MLP does (two tensors); moe_rows gathers rows exactly, zeros for padding."""
    bits = torch.arange(1 << 16, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    g = bits[~bits.isnan()][:127 * 512].view(127, 512).to(DEV)
    u = (torch.randn(127, 512, device=DEV) * 8).to(torch.bfloat16)
    gu = torch.cat([g, u], 1)
    for a, b in ((g, u), gu.split(512, dim=1)):
        ref = (F.silu(a.clamp(max=10.0)) * b.clamp(-10.0, 10.0)).to(torch.bfloat16)
        assert torch.equal(metal.swiglu(a, b, 10.0), ref)
    x = torch.randn(100, 768, device=DEV).to(torch.bfloat16)
    src = torch.randint(0, 101, (1000,), device=DEV)
    assert torch.equal(metal.moe_rows(x, src), torch.cat([x, x.new_zeros(1, 768)])[src])
    print("ok  fused SwiGLU and MoE rows: bit for bit PyTorch's")


def test_fused_eval_kernels():
    """The scorer's fused kernels against the PyTorch ops they replace, under autocast as scoring runs them, bit for bit:
    GatedNorm, the attention q/k norm with RoPE, MoME's values (rows by token id, and through a map of token pairs), the
    attention gates, the depth-attention merge, the MoE routing (tied logits included; both of PyTorch's summation
    orders for w.sum), and GDN's decay and beta tables."""
    torch.manual_seed(0)
    c = Config(vocab=512, d=768, layers=2, d_ff=2048, head_dim=128, kv_heads=2, gated_norm=True, attn_gate=True,
               sink=True, mome_rows=512, mome_slots=6, tokenizer=TOK)
    att, gn, gdn = Attention(c).eval(), M.GatedNorm(768, 96).eval(), LinearAttention(c).eval()
    grouped = Attention(dataclasses.replace(c, mome_rows=256, mome_slots=12, mome_group=2)).eval()
    grouped.mome.row_of.copy_(torch.randperm(512) // 2)
    for mod in (att, gn, gdn, grouped):
        for p in mod.parameters():
            p.data.normal_(0, 0.05)
    att, gn, gdn, grouped = att.to(DEV), gn.to(DEV), gdn.to(DEV), grouped.to(DEV)
    N, bf, same = 2048, torch.bfloat16, []
    with torch.no_grad(), torch.autocast("mps", dtype=bf):
        x = torch.randn(N, 768, device=DEV) * 2
        n, nb = metal.gated_norm_in(x, gn.norm.w, gn.norm.eps)
        nr = gn.norm(x)
        same.append(torch.equal(metal.gated_norm_out(n, gn.up(F.silu(gn.down(nb))))[0],
                                nr * 2 * torch.sigmoid(gn.up(F.silu(gn.down(nr))))))
        xb = x.to(bf)
        q, k, v = att.qkv(xb).view(N, -1, 128).split([6, 2, 2], dim=1)
        pos = torch.randint(0, 4096, (N,), device=DEV)
        ang = pos[:, None].float() * c.rope_theta ** (-torch.arange(0, 64, 2, device=DEV, dtype=torch.float32) / 64)
        for t, nm in ((q, att.qn), (k, att.kn)):
            same.append(torch.equal(metal.qk_norm_rope(t, nm.w, ang.cos(), ang.sin(), nm.eps),
                                    M.rope(nm(t), pos, c.rope_frac, c.rope_theta).to(bf)))
        idx = torch.randint(0, 512, (N,), device=DEV)
        for a in (att, grouped):  # as Attention calls it
            same.append(torch.equal(metal.mome_values(a.mome.table, a.mome.row(idx), *a.mome.logits(xb), v),
                                    v + a.mome(xb, idx).to(bf)))
        y, lse, g = q.contiguous(), torch.randn(6, N, device=DEV) * 4, att.gate(xb)
        same.append(torch.equal(metal.attn_gates(y, lse, att.sink, g), (y * torch.sigmoid(
            lse - att.sink[:, None]).T[..., None].to(bf)) * torch.sigmoid(g).view_as(y)))
        out, ls, qd = torch.randn(N, 768, device=DEV), torch.randn(N, device=DEV), torch.randn(768, device=DEV) * 0.1
        for part in (x, xb):
            same.append(torch.equal(M.merge(out, ls, part, qd), reference.merge(out, ls, part, qd)))
        for rows in (N, 22000):
            logits = torch.randn(rows, 32, device=DEV).mul(2).round().to(bf)  # many ties
            bias = torch.randn(32, device=DEV) * 0.01
            scores = torch.sqrt(F.softplus(logits.float()))
            i0 = (scores + bias).topk(3, dim=-1).indices
            w0 = scores.gather(1, i0)
            i1, w1 = metal.moe_route_pack(logits, bias, 3)
            same.append(torch.equal(i0, i1) and torch.equal(w0 / w0.sum(-1, keepdim=True), w1))
        gdn.A_log.data, gdn.dt_bias.data = gdn.A_log.data.abs() + 0.5, gdn.dt_bias.data * 20
        a_, b_ = gdn.a(xb), gdn.b(xb)
        rows = torch.cat([torch.randperm(N, device=DEV), torch.full((64 * 64 - N,), N, device=DEV)])
        plan = dict(rows=rows)
        g1, b1 = metal.gdn_gates(a_, b_, *gdn._gate_tables(), rows)
        g0 = M.lay((-gdn.A_log.exp() * F.softplus(a_.float() + gdn.dt_bias)).to(bf).float(), plan)
        same.append(torch.equal(g1, g0) and torch.equal(b1, M.lay(torch.sigmoid(b_.float()).to(bf).float(), plan)))
    assert all(same), same
    print(f"ok  fused scoring kernels (norms, RoPE, MoME, gates, merge, routing, GDN gates): bit for bit, {len(same)} checks")


def test_core_memory(ckpt="checkpoints/chrysalis-4/step_0007238", bundle="data/eval_bundle", tasks=("hellaswag", "squad")):
    """Scoring a real checkpoint (eval/core.py) on two of its heaviest tasks stays within core.load's guard, the weights
    plus 3 GB: past it MPS raises, so finishing means the peak stayed under; the allocator is also read at each of
    core's cache releases (each pack and task)."""
    ckpt, bundle = os.path.join(ROOT, ckpt), os.path.join(ROOT, bundle)
    if not (os.path.exists(ckpt) and os.path.exists(bundle)):
        print(f"skip  scoring memory: no {ckpt} or {bundle} here")
        return
    from tokenizers import Tokenizer

    model, _ = core.load(None, ckpt)
    limit = torch.mps.driver_allocated_memory() + 3e9
    was = M.FAST_EVAL
    for fast_eval in (True, False):  # the fast path and the earlier one (chrysalis.model.FAST_EVAL)
        M.FAST_EVAL, peaks, empty = fast_eval, [], torch.mps.empty_cache
        torch.mps.empty_cache = lambda: (peaks.append(torch.mps.driver_allocated_memory()), empty())
        try:
            core.core(model, Tokenizer.from_file(TOK), core.MAX_LEN, bundle, 50, 16384, tasks)
        finally:
            torch.mps.empty_cache, M.FAST_EVAL = empty, was
        assert max(peaks) <= limit, (fast_eval, max(peaks), limit)
        print(f"ok  scoring {', '.join(tasks)} on {os.path.basename(ckpt)} ({'fast' if fast_eval else 'earlier'} path): "
              f"peak {max(peaks) / 1e9:.1f} GB, guard {limit / 1e9:.1f} GB")


if __name__ == "__main__":
    if not torch.backends.mps.is_available():
        print("skip  no MPS device: the Metal kernels run only on a Mac")
        sys.exit(0)
    test_moe_decode()
    test_attend_decode()
    test_gdn_decode()
    test_gdn_pack()
    test_attend_pack()
    test_levers_pack()
    test_unit_lower_inverse()
    test_depth_attn()
    test_dar()
    test_moe_pack()
    test_polynorm()
    test_lift_top()
    test_swiglu_rows()
    test_fused_eval_kernels()
    test_core_memory()
