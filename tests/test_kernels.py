"""Custom-kernel checks against PyTorch references, plus speed/memory vs the unfused path. GPU box:
python tests/test_kernels.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench"))
from kernels.depth_attn import depth_attn, merge as depth_merge, reference as depth_reference  # noqa: E402
from kernels.grouped_gemm import (grouped_linear, grouped_linear_fp8, quantize_weight,  # noqa: E402
                                  reference as gmm_reference, tile_map)
from kernels.linear_ce import linear_softcap_ce, reference  # noqa: E402
from kernels.moe_balance import quantile_balance, reference as balance_reference  # noqa: E402
from kernels.muon import (muon_post, muon_pre, newton_schulz, newton_schulz_cublas, post_reference,  # noqa: E402
                          pre_reference, reference as ns_reference)
from chrysalis.optim import NS_STEPS  # noqa: E402
from timing import timed  # noqa: E402


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def stacked(r):
    """(out [NQ, N, D], lse [NQ, N]) from depth_attn's per-query outputs (or the reference's stacked ones)."""
    return torch.stack(list(r[0])), torch.stack(list(r[1]))


def test_linear_ce_numerics():
    torch.manual_seed(0)
    n, d, V, cap = 3000, 256, 65536, 15.0  # n not a multiple of the chunk: exercises the tail
    h = (torch.randn(n, d, device="cuda") * 2).bfloat16().requires_grad_()
    w = (torch.randn(V, d, device="cuda") * 0.05).requires_grad_()
    t = torch.randint(0, V, (n,), device="cuda")
    loss = linear_softcap_ce(h, w, t, cap, chunk=1024)
    (loss * 0.5).backward()  # two micro-batches at half weight (backward scales its saved gradients in place)
    (linear_softcap_ce(h, w, t, cap, chunk=1024) * 0.5).backward()
    gh, gw = h.grad, w.grad
    h32 = h.detach().float().requires_grad_()
    w32 = w.detach().bfloat16().float().requires_grad_()  # same bf16-rounded weights the kernel multiplies
    ref = reference(h32, w32, t, cap)
    rh, rw = torch.autograd.grad(ref, (h32, w32))
    errs = dict(loss=abs(loss.item() - ref.item()) / ref.item(), dh=rel(gh, rh), dw=rel(gw, rw))
    assert all(e < 1e-2 for e in errs.values()), errs
    assert gw.dtype == torch.float32
    with torch.no_grad():  # the eval path skips gradient work and must give the same loss
        assert abs(linear_softcap_ce(h, w, t, cap, chunk=1024).item() - loss.item()) < 1e-5
    print("ok  fused LM head + softcap + loss vs fp32 reference: " + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))


def test_linear_ce_multilabel():
    """[N, S] targets (token superposition): each row's loss is the mean CE of its labels, -1 empty, a row with none
    zero; loss and both gradients match the fp32 reference."""
    torch.manual_seed(0)
    n, d, V, cap, S = 3000, 256, 65536, 15.0, 6
    h = (torch.randn(n, d, device="cuda") * 2).bfloat16().requires_grad_()
    w = (torch.randn(V, d, device="cuda") * 0.05).requires_grad_()
    t = torch.randint(0, V, (n, S), device="cuda")
    t[torch.rand(n, S, device="cuda") < 0.2] = -1  # empty slots
    t[:7] = -1  # rows with no label at all
    loss = linear_softcap_ce(h, w, t, cap, chunk=1024)
    gh, gw = torch.autograd.grad(loss, (h, w))
    h32, w32 = h.detach().float().requires_grad_(), w.detach().bfloat16().float().requires_grad_()
    ref = reference(h32, w32, t, cap)
    rh, rw = torch.autograd.grad(ref, (h32, w32))
    errs = dict(loss=abs(loss.item() - ref.item()) / ref.item(), dh=rel(gh, rh), dw=rel(gw, rw))
    assert all(e < 1e-2 for e in errs.values()), errs
    assert gh[:7].abs().max() == 0, "rows without labels must get no gradient"
    one = linear_softcap_ce(h.detach(), w.detach(), t[:, :1].clamp(min=0), cap)  # S = 1 equals the [N] path
    assert abs(one.item() - linear_softcap_ce(h.detach(), w.detach(), t[:, 0].clamp(min=0), cap).item()) < 1e-6
    print("ok  fused LM head + loss with 6 labels per row vs fp32 reference: " + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))


def test_linear_ce_accumulate():
    """accumulate=True adds the weight gradient (times the upstream gradient) straight into weight.grad, across two
    backward passes, and leaves the input gradient as autograd computes it."""
    torch.manual_seed(0)
    n, d, V, cap = 3000, 256, 65536, 15.0
    h = (torch.randn(n, d, device="cuda") * 2).bfloat16().requires_grad_()
    w = (torch.randn(V, d, device="cuda") * 0.05).requires_grad_()
    t = torch.randint(0, V, (n,), device="cuda")
    for _ in range(2):
        (linear_softcap_ce(h, w, t, cap, chunk=1024, accumulate=True) / 4).backward()
    gh, gw = torch.autograd.grad(linear_softcap_ce(h, w, t, cap, chunk=1024) / 4, (h, w))
    errs = dict(dh=rel(h.grad, 2 * gh), dw=rel(w.grad, 2 * gw))
    assert all(e < 1e-5 for e in errs.values()) and w.grad.dtype == torch.float32, errs
    print("ok  fused LM head + loss, weight gradient accumulated in place: " + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))


def bench_linear_ce(n=16384, d=1024, V=65536, cap=15.0):
    h = torch.randn(n, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(V, d, device="cuda", requires_grad=True)
    t = torch.randint(0, V, (n,), device="cuda")

    def unfused():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = torch.nn.functional.linear(h, w).float()
            loss = torch.nn.functional.cross_entropy(cap * torch.tanh(z / cap), t)
        torch.autograd.grad(loss, (h, w))

    def fused():
        torch.autograd.grad(linear_softcap_ce(h, w, t, cap), (h, w))

    for name, fn in (("unfused", unfused), ("K1 fused", fused)):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        try:
            ms = 1e3 * timed(fn, iters=5, warmup=2)
            peak = (torch.cuda.max_memory_allocated() - base) / 1e9
            print(f"    {name:<9} n={n} d={d}: {ms:6.1f} ms fwd+bwd, {peak:5.1f} GB extra peak memory")
        except torch.OutOfMemoryError:
            print(f"    {name:<9} n={n} d={d}: out of memory")


def test_grouped_gemm():
    """K6 grouped GEMM: forward, dX and dW against per-expert fp32 matmuls, with uneven and empty experts."""
    torch.manual_seed(0)
    E, K, N = 8, 512, 352
    counts = torch.tensor([700, 0, 129, 1, 1500, 64, 333, 900], device="cuda")
    M = int(counts.sum())
    offs = torch.nn.functional.pad(counts.cumsum(0), (1, 0)).to(torch.int32)
    tiles = tile_map(counts, M)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = (torch.randn(E, N, K, device="cuda") / K**0.5).requires_grad_()
    gy = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
    w.grad = torch.zeros_like(w)
    for _ in range(2):  # the weight gradient accumulates in place across backward passes (micro-batches)
        y = grouped_linear(x, w, offs, tiles, gacc=w.grad)
        y.backward(gy)
    gx, gw = x.grad / 2, w.grad / 2
    x.grad, w.grad, gw_inplace = None, None, w.grad
    for _ in range(2):  # returned instead: autograd adds it up, bitwise the same
        grouped_linear(x, w, offs, tiles).backward(gy)
    assert torch.equal(w.grad, gw_inplace)
    x32, w32 = x.detach().float().requires_grad_(), w.detach().bfloat16().float().requires_grad_()
    ref = gmm_reference(x32, w32, offs)
    rx, rw = torch.autograd.grad(ref, (x32, w32), gy.float())
    errs = dict(y=rel(y, ref), dx=rel(gx, rx), dw=rel(gw, rw))
    assert all(e < 1e-2 for e in errs.values()), errs
    assert gw.dtype == torch.float32 and gw[1].abs().max() == 0  # the empty expert gets no gradient
    print("ok  MoE grouped matmul vs per-expert fp32 matmuls (uneven + empty experts, gradient accumulated twice): "
          + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))


def test_grouped_gemm_rows():
    """K6 reading token rows by index (x_rows) and writing token-major (y_rows), as the MoE runs it: output and both
    gradients bitwise equal to permuting copies around the plain matmul, and the output matches fp32."""
    torch.manual_seed(0)
    T, k, E, K, N = 1500, 3, 8, 512, 352
    e = torch.randint(0, E, (T * k,), device="cuda")
    e[e == 1] = 2  # an empty expert
    order = torch.argsort(e, stable=True)
    inv = torch.empty_like(order).scatter_(0, order, torch.arange(T * k, device="cuda"))
    counts = torch.bincount(e, minlength=E)
    offs = torch.nn.functional.pad(counts.cumsum(0), (1, 0)).to(torch.int32)
    tiles = tile_map(counts, T * k)
    x = torch.randn(T, K, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = (torch.randn(E, N, K, device="cuda") / K**0.5).requires_grad_()
    gy = torch.randn(T * k, N, device="cuda", dtype=torch.bfloat16)
    y = grouped_linear(x, w, offs, tiles, x_rows=(order // k).int(), inv=inv, y_rows=order.int())
    gx, gw = torch.autograd.grad(y, (x, w), gy)
    xs = x.unsqueeze(1).expand(T, k, K).reshape(T * k, K)[order]  # copies: autograd scatters them back
    want = grouped_linear(xs, w, offs, tiles)[inv]
    wx, ww = torch.autograd.grad(want, (x, w), gy)
    assert torch.equal(y, want) and torch.equal(gx, wx) and torch.equal(gw, ww)
    ref = gmm_reference(xs.detach().float(), w.detach().bfloat16().float(), offs)[inv]
    assert rel(y, ref) < 1e-2 and gw[1].abs().max() == 0
    print(f"ok  MoE grouped matmul on token rows by index, token-major out: bitwise equal to permuted copies; "
          f"vs fp32 {rel(y, ref):.1e}")


def test_gdn_configs():
    """FLA's Gated DeltaNet under kernels/gdn.py's launch configs (warps, pipeline stages, value block) on packed
    documents: output and every gradient bitwise equal to FLA's own configs, whichever config each kernel runs."""
    import triton
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from kernels import gdn
    torch.manual_seed(0)
    T, H, D = 4096, 2, 128
    cu = torch.tensor([0, 1000, 1001, 2900, 4096])
    q, k = (torch.nn.functional.normalize(torch.randn(1, T, H, D, device="cuda"), dim=-1).bfloat16().requires_grad_()
            for _ in range(2))
    v = torch.randn(1, T, H, D, device="cuda").bfloat16().requires_grad_()
    g = (-torch.rand(1, T, H, device="cuda") * 0.3).bfloat16().requires_grad_()
    beta = torch.rand(1, T, H, device="cuda").bfloat16().requires_grad_()
    do = torch.randn_like(v)
    runs = []
    try:  # FLA's first choices, then configs from WIDE (those this GPU's shared memory can't hold are skipped)
        for configs in ([gdn.FLA_CONFIGS[0][:1], gdn.FLA_CONFIGS[1][:1]],
                        *([[triton.Config({"BV": bv}, num_warps=w, num_stages=s)]] * 2
                          for bv, w, s in ((32, 4, 3), (32, 4, 2), (64, 2, 1), (32, 8, 1), (64, 4, 2)))):
            gdn.use(configs)
            try:
                o, _ = chunk_gated_delta_rule(q, k, v, g, beta, cu_seqlens=cu.cuda(), cu_seqlens_cpu=cu)
                runs.append([o, *torch.autograd.grad(o, (q, k, v, g, beta), do)])
            except Exception as ex:
                if type(ex).__name__ != "OutOfResources":
                    raise
    finally:
        gdn.use([gdn.WIDE, gdn.WIDE])
    assert len(runs) >= 3 and all(torch.equal(a, b) for run in runs[1:] for a, b in zip(runs[0], run)), len(runs)
    print(f"ok  Gated DeltaNet under {len(runs) - 1} other launch configs: output and all gradients bitwise equal to FLA's")


def test_grouped_gemm_fp8():
    """FP8 expert matmuls (e4m3, tensorwise): forward, dX and accumulated dW against fp32, within FP8 precision."""
    torch.manual_seed(0)
    E, K, N = 8, 512, 352
    counts = torch.tensor([700, 0, 129, 1, 1500, 64, 333, 900], device="cuda")
    M = int(counts.sum())
    offs = torch.nn.functional.pad(counts.cumsum(0), (1, 0)).to(torch.int32)
    tiles = tile_map(counts, M)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = (torch.randn(E, N, K, device="cuda") / K**0.5).requires_grad_()
    gy = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
    w8, w8t, amax = quantize_weight(w)
    w.grad = torch.zeros_like(w)
    for _ in range(2):  # the weight gradient accumulates in place
        y = grouped_linear_fp8(x, w, w8, w8t, amax, offs, tiles, gacc=w.grad)
        y.backward(gy)
    gx_fused, gw_fused = x.grad.clone(), w.grad.clone()
    x.grad, w.grad = None, None
    for _ in range(2):  # returned instead: autograd adds it up, bitwise the same
        grouped_linear_fp8(x, w, w8, w8t, amax, offs, tiles).backward(gy)
    assert torch.equal(x.grad, gx_fused) and torch.equal(w.grad, gw_fused)
    x32, w32 = x.detach().float().requires_grad_(), w.detach().float().requires_grad_()
    ref = gmm_reference(x32, w32, offs)
    rx, rw = torch.autograd.grad(ref, (x32, w32), gy.float())
    errs = dict(y=rel(y, ref), dx=rel(x.grad / 2, rx), dw=rel(w.grad / 2, rw))
    assert all(e < 6e-2 for e in errs.values()), errs
    assert w.grad[1].abs().max() == 0
    print("ok  FP8 MoE grouped matmul vs fp32 (e4m3 precision, gradient accumulated twice): "
          + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))


def test_fp8_linear():
    """kernels/fp8.py under torch.compile, as training runs it: bitwise the outputs and gradients of torchao's
    tensorwise Float8Linear, for an fp32 input under autocast (a norm's output), at three shapes, before and after
    an in-place weight update (an optimizer step: sync() refreshes the cached e4m3 weights); within FP8 precision
    of fp32."""
    import copy
    import torch.nn.functional as F
    from torchao.float8 import Float8LinearConfig
    from torchao.float8.float8_linear import Float8Linear
    from kernels import fp8
    torch.manual_seed(0)
    M = 4096
    for K, N in ((768, 2304), (768, 768), (2048, 768)):
        lin = torch.nn.Linear(K, N, bias=False, device="cuda")
        ref = Float8Linear.from_float(copy.deepcopy(lin), Float8LinearConfig.from_recipe_name("tensorwise"))
        new = fp8.Linear.from_linear(lin)
        g = torch.randn(K, device="cuda")
        x, gy = torch.randn(M, K, device="cuda") * 3, torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
        fns = [torch.compile(lambda x, m=m: m(F.rms_norm(x, (K,)) * (1 + g))) for m in (ref, new)]
        for step in range(2):
            if step:
                with torch.no_grad():
                    for mod in (ref, new):
                        mod.weight.mul_(0.5).add_(0.01)
            new.sync()
            got = []
            for mod, fn in zip((ref, new), fns):
                xi = x.clone().requires_grad_()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y = fn(xi)
                y.backward(gy)
                got.append((y.detach(), xi.grad, mod.weight.grad))
                mod.weight.grad = None
            for a, b in zip(*got):
                assert torch.equal(a, b), (K, N, step, rel(a, b), (a != b).float().mean().item())
        torch._dynamo.reset()
    x32, w32 = x.clone().requires_grad_(), new.weight.detach().clone().requires_grad_()
    want = F.rms_norm(x32, (K,)) * (1 + g) @ w32.T
    rx, rw = torch.autograd.grad(want, (x32, w32), gy.float())
    errs = dict(y=rel(got[1][0], want), dx=rel(got[1][1], rx), dw=rel(got[1][2], rw))
    assert all(e < 8e-2 for e in errs.values()), errs  # e5m2 gradients: ~6%
    print("ok  FP8 linear, compiled = torchao tensorwise Float8Linear bitwise (3 shapes, forward, dX, dW, after a "
          "weight update); vs fp32: " + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))


def test_tuned_gemms():
    """chrysalis.model.tune_gemms: TunableOp keeps only algorithms whose output matches cuBLAS's default, so every GEMM
    gives the same bits tuned or not: GatedNorm's rank-96 shapes (which it speeds up), the LM head's and the shared
    experts', and a batched Newton-Schulz product."""
    from chrysalis.model import tune_gemms
    torch.manual_seed(0)
    B = torch.bfloat16
    pairs = [(torch.randn(16384, 96, device="cuda", dtype=B), torch.randn(768, 96, device="cuda", dtype=B).T),
             (torch.randn(16384, 96, device="cuda", dtype=B), torch.randn(96, 768, device="cuda", dtype=B)),
             (torch.randn(16384, 768, device="cuda", dtype=B), torch.randn(96, 768, device="cuda", dtype=B).T),
             (torch.randn(4096, 65536, device="cuda", dtype=B) * 1e-3, torch.randn(65536, 768, device="cuda", dtype=B)),
             (torch.randn(16384, 768, device="cuda", dtype=B), torch.randn(512, 768, device="cuda", dtype=B).T),
             (torch.randn(64, 128, 768, device="cuda", dtype=B), torch.randn(64, 768, 128, device="cuda", dtype=B))]
    want = [a @ b for a, b in pairs]
    tune_gemms()
    got = [a @ b for a, b in pairs]  # tuned on first use
    again = [a @ b for a, b in pairs]
    torch.cuda.tunable.enable(False)
    for w, g, h in zip(want, got, again):
        assert torch.equal(w, g) and torch.equal(w, h), (w - g).abs().max().item()
    print(f"ok  tuned GEMMs bitwise equal to cuBLAS's default ({len(pairs)} shapes)")


def test_quantile_balance():
    """Quantile Balancing kernels vs the PyTorch top-k / k-th value version: same bias, including skewed routers."""
    torch.manual_seed(0)
    worst = 0.0
    for E, k in ((32, 3), (16, 3), (8, 2)):
        scores = torch.sqrt(torch.nn.functional.softplus(torch.randn(16384, E, device="cuda") * 2 + torch.arange(E, device="cuda") * 0.1))
        bias = torch.randn(E, device="cuda") * 0.1
        bias -= bias.mean()
        got, want = quantile_balance(scores, bias, k), balance_reference(scores, bias, k)
        worst = max(worst, (got - want).abs().max().item())
    assert worst < 1e-5, worst
    print(f"ok  Quantile Balancing kernels vs PyTorch reference (8-32 experts): max abs diff {worst:.1e}")


def test_depth_attn():
    """K7 fused AttnRes depth attention, one and two queries: outputs, log-sum-exp and every gradient (including
    through the log-sum-exp) against the fp32 PyTorch math; merge() must equal attending over one more source."""
    torch.manual_seed(0)
    for S, D, NQ in ((1, 512, 1), (4, 384, 2), (11, 640, 2), (3, 512, 1)):
        srcs = [(torch.randn(1000, D, device="cuda") * (1 + j)).requires_grad_() for j in range(S)]
        qs = (torch.randn(NQ, D, device="cuda") * 0.3).requires_grad_()
        dout, dlse = torch.randn(NQ, 1000, D, device="cuda"), torch.randn(NQ, 1000, device="cuda")
        loss = lambda o, l: (o * dout).sum() + (l * dlse).sum()
        out, lse = stacked(depth_attn(srcs, qs))
        got = torch.autograd.grad(loss(out, lse), [*srcs, qs])
        rout, rlse = depth_reference(srcs, qs)
        want = torch.autograd.grad(loss(rout, rlse), [*srcs, qs])
        errs = dict(out=rel(out, rout), lse=rel(lse, rlse), dsrc=max(rel(a, b) for a, b in zip(got[:-1], want[:-1])),
                    dq=rel(got[-1], want[-1]))
        assert all(e < 1e-4 for e in errs.values()), (S, D, NQ, errs)
    srcs16 = [s.detach().bfloat16().requires_grad_() for s in srcs]  # bf16 sources: same math on the rounded values
    out16, lse16 = stacked(depth_attn(srcs16, qs))
    got16 = torch.autograd.grad(loss(out16, lse16), srcs16)
    ref16 = [s.detach().float().requires_grad_() for s in srcs16]
    want16 = torch.autograd.grad(loss(*depth_reference(ref16, qs)), ref16)
    errs["bf16 out"] = rel(out16, depth_reference(ref16, qs)[0])
    errs["bf16 dsrc"] = max(rel(a, b) for a, b in zip(got16, want16))
    assert errs["bf16 out"] < 1e-5 and errs["bf16 dsrc"] < 1e-2 and got16[0].dtype == torch.bfloat16, errs
    partial = torch.randn(1000, D, device="cuda")
    merged = depth_merge(out[-1], lse[-1], partial, qs[-1])
    direct = depth_reference([*srcs, partial], qs[-1:])[0][0]
    errs["merge"] = rel(merged, direct)
    assert errs["merge"] < 1e-5, errs
    print("ok  fused Attention Residuals vs fp32 reference (1-11 sources, 1-2 queries, D up to 640; merge exact): "
          + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))


def test_depth_attn_chain():
    """Calls chained as Model.trunk chains them (each takes the previous call's passed-through sources and adds one):
    each source's gradient, summed in the kernel over every call that reads it, matches autograd summing the PyTorch
    math's. bf16 sources: the kernel rounds as autograd's bf16 adds do."""
    torch.manual_seed(0)
    N, D, calls = 1000, 384, 5
    base = [torch.randn(N, D, device="cuda") * (1 + j) for j in range(calls)]
    qs = [(torch.randn(2 if i < calls - 1 else 1, D, device="cuda") * 0.3) for i in range(calls)]
    douts = [(torch.randn(q.shape[0], N, D, device="cuda"), torch.randn(q.shape[0], N, device="cuda")) for q in qs]
    errs = {}
    for dt, tol in ((torch.float32, 1e-4), (torch.bfloat16, 1e-2)):
        grads = []
        for chained in (True, False):
            leaves = [b.to(dt).requires_grad_() for b in base]
            qleaves = [q.clone().requires_grad_() for q in qs]
            sources, loss = [], 0
            for i in range(calls):
                sources = sources + [leaves[i]] if i < calls - 1 else sources
                if chained:
                    out, lse, sources = depth_attn(sources, qleaves[i])
                    out, lse = torch.stack(out), torch.stack(lse)
                else:
                    out, lse = depth_reference(sources, qleaves[i])
                loss = loss + (out * douts[i][0]).sum() + (lse * douts[i][1]).sum()
            grads.append(torch.autograd.grad(loss, leaves[:-1] + qleaves))
        errs[f"{dt} dsrc"] = max(rel(a, b) for a, b in zip(grads[0][:calls - 1], grads[1][:calls - 1]))
        errs[f"{dt} dq"] = max(rel(a, b) for a, b in zip(grads[0][calls - 1:], grads[1][calls - 1:]))
        assert errs[f"{dt} dsrc"] < tol and errs[f"{dt} dq"] < tol and grads[0][0].dtype == dt, errs
    print("ok  chained Attention Residuals (5 calls, gradients summed in the kernel) vs autograd over the reference: "
          + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))


def bench_depth_attn(n=16384, d=512, S=9):
    srcs = [torch.randn(n, d, device="cuda", requires_grad=True) for _ in range(S)]
    qs = torch.randn(2, d, device="cuda", requires_grad=True)
    ref = torch.compile(depth_reference)
    for name, fn in (("torch.compile reference", ref), ("K7 fused", depth_attn)):
        ms = 1e3 * timed(lambda: sum(t.sum() for t in stacked(fn(srcs, qs))).backward(), iters=20, warmup=3)
        print(f"    {name:<24} {ms:6.2f} ms fwd+bwd, 2 queries over {S} sources of [{n}, {d}]")


def bench_grouped_gemm(E=32, n=16384, k=3, d=512, f=352):
    """MoE expert matmuls (gate+up, down; fwd+bwd): K6 vs padded cuBLAS batched GEMM."""
    M = n * k
    counts = torch.full((E,), M // E, device="cuda")
    counts[0] += M - int(counts.sum())
    offs = torch.nn.functional.pad(counts.cumsum(0), (1, 0)).to(torch.int32)
    tiles = tile_map(counts, M)
    x = torch.randn(M, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    wgu = torch.randn(E, 2 * f, d, device="cuda", requires_grad=True)
    wd = torch.randn(E, d, f, device="cuda", requires_grad=True)
    buf = torch.randn(E, (M // E + 127) // 128 * 128, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    wgu_b, wd_b = wgu.detach().bfloat16(), wd.detach().bfloat16()

    def k6():
        h = grouped_linear(x, wgu, offs, tiles, wgu_b)[:, :f].contiguous()
        grouped_linear(h, wd, offs, tiles, wd_b).float().sum().backward()

    def bmm():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = torch.bmm(buf, wgu.mT)[..., :f]
            torch.bmm(h, wd.mT).float().sum().backward()

    flops = 3 * 2 * M * d * (2 * f + f)
    for name, fn in (("cuBLAS bmm (padded)", bmm), ("K6 grouped GEMM", k6)):
        ms = 1e3 * timed(fn, iters=10, warmup=3)
        print(f"    {name:<20} {ms:6.2f} ms fwd+bwd, {flops / ms / 1e9:5.0f} TFLOPS")


def ns_float64(x):
    tall = x.size(-2) > x.size(-1)
    x = x.double().mT if tall else x.double()
    for a, b, c in NS_STEPS:
        s = x @ x.mT
        x = a * x + (b * s + c * s @ s) @ x
    return x.mT if tall else x


def chrysalis4_update(self, params, shape, lr, mom, decay):
    """Muon._update as Chrysalis 1-4 trained with it (chrysalis/optim.py before K2)."""
    bufs = [self.state[p].setdefault("m", torch.zeros_like(p, dtype=torch.bfloat16)) for p in params]
    grads = [p.grad for p in params]
    torch._foreach_lerp_(bufs, [g.bfloat16() for g in grads], 1 - mom)
    updates = torch._foreach_add([g.float() for g in grads], [b.float() for b in bufs], alpha=mom / (1 - mom))
    x = torch.cat([u.view(-1, *shape) for u in updates]).bfloat16()
    tall = x.size(-2) > x.size(-1)
    x = x.mT if tall else x
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for a, b, c in NS_STEPS:
        s = x @ x.mT
        x = a * x + (b * s + c * s @ s) @ x
    ortho = (x.mT if tall else x).float() * (0.18 * max(shape) ** 0.5)
    for p, o in zip(params, ortho.split([u.numel() // (shape[0] * shape[1]) for u in updates])):
        o = o.view_as(p)
        p.add_(o + decay * p * ((o * p) > 0), alpha=-lr)


def test_muon():
    """Muon's step with the K2 momentum and update kernels equals the step Chrysalis 4 trained with, bit for bit, on its
    real block shapes (per-expert gate/up and down, per-head q/k/v, wide, tall, square, two shapes sharing a batch), over
    three steps with clipping-sized gradients and a decaying learning rate; the update bumps each parameter's version.
    K2's Triton Newton-Schulz (off by default) is no less accurate against float64 than the cuBLAS ops."""
    import types
    from chrysalis import optim
    torch.manual_seed(0)
    shapes = [((32, 1024, 768), (512, 768)), ((512, 768), (512, 768)), ((32, 768, 512), (768, 512)), ((768, 512), (768, 512)),
              ((2304, 768), (128, 768)), ((1280, 768), (128, 768)), ((768, 768), (768, 768)), ((2048, 768), (2048, 768)),
              ((768, 2048), (768, 2048))]
    new = [torch.nn.Parameter(torch.randn(s, device="cuda") * 0.02) for s, _ in shapes]
    old = [torch.nn.Parameter(p.detach().clone()) for p in new]
    mu_new, mu_old = (optim.Muon(list(zip(ps, [b for _, b in shapes])), 0.004) for ps in (new, old))
    mu_old._update = types.MethodType(chrysalis4_update, mu_old)
    for step in range(3):
        for o in (mu_new, mu_old):
            o.param_groups[0]["lr"] = 0.004 * (1 - 0.3 * step)
        for p, q in zip(new, old):
            p.grad = torch.randn_like(p) * 0.01
            q.grad = p.grad.clone()
        versions = [p._version for p in new]
        mu_new.step()
        mu_old.step()
        assert all(p._version > v for p, v in zip(new, versions)), "MoE.sync() keys on the version"
    for p, q in zip(new, old):
        assert torch.equal(p, q) and torch.equal(mu_new.state[p]["m"], mu_old.state[q]["m"]), p.shape
    worst = {}
    for shape in ((64, 512, 768), (24, 768, 512), (6, 128, 768), (2, 864, 1376), (2, 1376, 864), (3, 300, 300)):
        x = torch.randn(shape, device="cuda").bfloat16()
        x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
        got, ref, exact = newton_schulz(x, NS_STEPS), ns_reference(x, NS_STEPS), ns_float64(x)
        e = dict(k2_vs_cublas=rel(got, ref), k2_vs_f64=rel(got, exact), cublas_vs_f64=rel(ref, exact))
        assert got.shape == x.shape and got.is_contiguous() and e["k2_vs_f64"] < 1.3 * e["cublas_vs_f64"], (shape, e)
        worst = {k: max(v, worst.get(k, 0.0)) for k, v in e.items()}
    print("ok  Muon step bit-exact with Chrysalis 4's on its block shapes (3 steps); K2 Newton-Schulz (off) rel. diff "
          + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()))


def test_newton_schulz_cublas():
    """The default Newton-Schulz (cuBLAS matmuls, fused elementwise passes) equals the PyTorch ops bit for bit on
    Chrysalis 4's block shapes and ragged ones, wide, tall and square, and keeps their layouts."""
    torch.manual_seed(0)
    for shape in ((64, 512, 768), (24, 768, 512), (65, 512, 768), (6, 128, 768), (12, 768, 768), (2, 2048, 768),
                  (1, 768, 2048), (2, 864, 1376), (2, 1376, 864), (3, 300, 300)):
        x = torch.randn(shape, device="cuda").bfloat16()
        x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
        got, want = newton_schulz_cublas(x, NS_STEPS), ns_reference(x, NS_STEPS)
        assert torch.equal(got, want) and got.stride() == want.stride(), shape
        z = x.mT if shape[1] > shape[2] else x  # PyTorch's layout for a x + t: x's, which the fused pass keeps
        assert (2.0 * z + torch.ones_like(z.contiguous())).stride() == torch.empty_like(z).stride(), shape
    print("ok  Newton-Schulz with fused elementwise passes bit-exact with the PyTorch ops (10 shapes, layouts kept)")


def test_clip_grads():
    """clip_grads equals clip_grad_norm_ bit for bit, clipping or not, and returns the same norm."""
    from chrysalis.optim import clip_grads
    torch.manual_seed(0)
    for max_norm in (0.05, 1e3):
        a = [torch.nn.Parameter(torch.zeros(s, device="cuda")) for s in ((4096, 768), (768,), (32, 1024, 768), (7,))]
        b = [torch.nn.Parameter(torch.zeros_like(p)) for p in a]
        for p, q in zip(a, b):
            p.grad = torch.randn_like(p) * 1e-3
            q.grad = p.grad.clone()
        want = torch.nn.utils.clip_grad_norm_(b, max_norm)
        got = clip_grads(a, max_norm)
        assert got == want.item() and all(torch.equal(p.grad, q.grad) for p, q in zip(a, b)), max_norm
    print("ok  clip_grads bit-exact with clip_grad_norm_ (clipping and not)")


def bench_muon():
    """One Newton-Schulz batch of 64 MoE expert blocks (Chrysalis 4's biggest), K2 against the bf16 ops."""
    x = torch.randn(64, 512, 768, device="cuda").bfloat16()
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    flops = 64 * 10 * (4 * 512 * 512 * 768 + 2 * 512**3)  # dense count; K2 skips S's lower triangle
    for name, fn in (("bf16 ops (cuBLAS)", lambda: ns_reference(x, NS_STEPS)),
                     ("cuBLAS, fused passes", lambda: newton_schulz_cublas(x, NS_STEPS)),
                     ("K2 Triton", lambda: newton_schulz(x, NS_STEPS))):
        ms = 1e3 * timed(fn, iters=10, warmup=3)
        print(f"    {name:<18} {ms:6.2f} ms, {flops / ms / 1e9:5.0f} dense-equivalent TFLOPS")


if __name__ == "__main__":
    test_newton_schulz_cublas()
    test_fp8_linear()
    test_tuned_gemms()
    test_muon()
    test_clip_grads()
    bench_muon()
    test_quantile_balance()
    test_grouped_gemm_fp8()
    test_depth_attn()
    test_depth_attn_chain()
    bench_depth_attn()
    test_grouped_gemm()
    test_grouped_gemm_rows()
    test_gdn_configs()
    bench_grouped_gemm()
    test_linear_ce_numerics()
    test_linear_ce_multilabel()
    test_linear_ce_accumulate()
    bench_linear_ce(d=512)
    bench_linear_ce(d=1024)
