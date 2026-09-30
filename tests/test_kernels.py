"""Custom-kernel checks against PyTorch references, plus speed/memory vs the unfused path. GPU box:
python tests/test_kernels.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench"))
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


if __name__ == "__main__":
    test_linear_ce_numerics()
    bench_linear_ce(d=512)
    bench_linear_ce(d=1024)
