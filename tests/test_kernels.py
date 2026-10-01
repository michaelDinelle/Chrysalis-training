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
from timing import timed  # noqa: E402


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def test_linear_ce_numerics():
    torch.manual_seed(0)
    n, d, V, cap = 3000, 256, 65536, 15.0  # n not a multiple of the chunk: exercises the tail
    h = (torch.randn(n, d, device="cuda") * 2).bfloat16().requires_grad_()
    w = (torch.randn(V, d, device="cuda") * 0.05).requires_grad_()
    t = torch.randint(0, V, (n,), device="cuda")
    loss = linear_softcap_ce(h, w, t, cap, chunk=1024)
    gh, gw = torch.autograd.grad(loss, (h, w))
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
    for _ in range(2):  # the weight gradient accumulates in place across backward passes (micro-batches)
        y = grouped_linear(x, w, offs, tiles, fuse=True)
        y.backward(gy)
    gx, gw = x.grad / 2, w.grad / 2
    x32, w32 = x.detach().float().requires_grad_(), w.detach().bfloat16().float().requires_grad_()
    ref = gmm_reference(x32, w32, offs)
    rx, rw = torch.autograd.grad(ref, (x32, w32), gy.float())
    errs = dict(y=rel(y, ref), dx=rel(gx, rx), dw=rel(gw, rw))
    assert all(e < 1e-2 for e in errs.values()), errs
    assert gw.dtype == torch.float32 and gw[1].abs().max() == 0  # the empty expert gets no gradient
    print("ok  MoE grouped matmul vs per-expert fp32 matmuls (uneven + empty experts, gradient accumulated twice): "
          + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))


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
    for _ in range(2):
        y = grouped_linear_fp8(x, w, w8, w8t, amax, offs, tiles, fuse=True)
        y.backward(gy)
    gx_fused, gw_fused = x.grad.clone(), w.grad.clone()
    x.grad, w.grad = None, None
    for _ in range(2):  # unfused: autograd accumulates the returned gradient; must match the fused path
        grouped_linear_fp8(x, w, w8, w8t, amax, offs, tiles).backward(gy)
    assert torch.equal(x.grad, gx_fused) and rel(w.grad, gw_fused) < 1e-6
    x32, w32 = x.detach().float().requires_grad_(), w.detach().float().requires_grad_()
    ref = gmm_reference(x32, w32, offs)
    rx, rw = torch.autograd.grad(ref, (x32, w32), gy.float())
    errs = dict(y=rel(y, ref), dx=rel(x.grad / 2, rx), dw=rel(w.grad / 2, rw))
    assert all(e < 6e-2 for e in errs.values()), errs
    assert w.grad[1].abs().max() == 0
    print("ok  FP8 MoE grouped matmul vs fp32 (e4m3 precision, gradient accumulated twice): "
          + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))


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
        out, lse = depth_attn(srcs, qs)
        got = torch.autograd.grad(loss(out, lse), [*srcs, qs])
        rout, rlse = depth_reference(srcs, qs)
        want = torch.autograd.grad(loss(rout, rlse), [*srcs, qs])
        errs = dict(out=rel(out, rout), lse=rel(lse, rlse), dsrc=max(rel(a, b) for a, b in zip(got[:-1], want[:-1])),
                    dq=rel(got[-1], want[-1]))
        assert all(e < 1e-4 for e in errs.values()), (S, D, NQ, errs)
    srcs16 = [s.detach().bfloat16().requires_grad_() for s in srcs]  # bf16 sources: same math on the rounded values
    out16, lse16 = depth_attn(srcs16, qs)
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


def bench_depth_attn(n=16384, d=512, S=9):
    srcs = [torch.randn(n, d, device="cuda", requires_grad=True) for _ in range(S)]
    qs = torch.randn(2, d, device="cuda", requires_grad=True)
    ref = torch.compile(depth_reference)
    for name, fn in (("torch.compile reference", ref), ("K7 fused", depth_attn)):
        ms = 1e3 * timed(lambda: sum(t.sum() for t in fn(srcs, qs)).backward(), iters=20, warmup=3)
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


if __name__ == "__main__":
    test_quantile_balance()
    test_grouped_gemm_fp8()
    test_depth_attn()
    bench_depth_attn()
    test_grouped_gemm()
    bench_grouped_gemm()
    test_linear_ce_numerics()
    test_linear_ce_multilabel()
    bench_linear_ce(d=512)
    bench_linear_ce(d=1024)
