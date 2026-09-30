"""Custom-kernel checks against PyTorch references, plus speed/memory vs the unfused path. GPU box:
python tests/test_kernels.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench"))
from kernels.grouped_gemm import grouped_linear, reference as gmm_reference, tile_map  # noqa: E402
from kernels.linear_ce import linear_softcap_ce, reference  # noqa: E402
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
    print("ok  K1 fused linear+softcap+CE vs fp32 reference: " + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))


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
    y = grouped_linear(x, w, offs, tiles)
    gy = torch.randn_like(y)
    gx, gw = torch.autograd.grad(y, (x, w), gy)
    x32, w32 = x.detach().float().requires_grad_(), w.detach().bfloat16().float().requires_grad_()
    ref = gmm_reference(x32, w32, offs)
    rx, rw = torch.autograd.grad(ref, (x32, w32), gy.float())
    errs = dict(y=rel(y, ref), dx=rel(gx, rx), dw=rel(gw, rw))
    assert all(e < 1e-2 for e in errs.values()), errs
    assert gw.dtype == torch.float32 and gw[1].abs().max() == 0  # the empty expert gets no gradient
    print("ok  K6 grouped GEMM vs per-expert fp32 matmuls (uneven + empty experts): "
          + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))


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
    test_grouped_gemm()
    bench_grouped_gemm()
    test_linear_ce_numerics()
    bench_linear_ce(d=512)
    bench_linear_ce(d=1024)
