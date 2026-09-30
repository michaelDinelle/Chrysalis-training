"""Causal GQA attention, forward and backward, per SDPA backend at the ladder's shapes. CUDA only.

Picks the kernel for the full-attention layers (1 in 4 layers; research/06 favours cuDNN).
Usage: python bench/attn_bench.py
"""
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from timing import timed

BACKENDS = {"cudnn": SDPBackend.CUDNN_ATTENTION, "flash": SDPBackend.FLASH_ATTENTION,
            "efficient": SDPBackend.EFFICIENT_ATTENTION}
D, HKV = 128, 2  # head dim and KV heads (RECIPE.md)


def attend(backend, q, k, v):
    with sdpa_kernel([backend]):
        try:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        except RuntimeError:  # no native GQA in this backend: expand the KV heads
            n = q.shape[1] // k.shape[1]
            return F.scaled_dot_product_attention(q, k.repeat_interleave(n, 1), v.repeat_interleave(n, 1), is_causal=True)


def qkv(B, H, T, requires_grad=True):
    q = torch.randn(B, H, T, D, device="cuda", dtype=torch.bfloat16, requires_grad=requires_grad)
    k, v = (torch.randn(B, HKV, T, D, device="cuda", dtype=torch.bfloat16, requires_grad=requires_grad) for _ in range(2))
    return q, k, v


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def error_vs_math(backend, B=2, H=8, T=1024):
    """Worst relative error of output and grads vs the fp32 math backend."""
    q, k, v = qkv(B, H, T)
    do = torch.randn_like(q)
    o = attend(backend, q, k, v)
    got = [o, *torch.autograd.grad(o, (q, k, v), do)]
    q32, k32, v32 = (t.detach().float().requires_grad_() for t in (q, k, v))
    n = H // HKV
    with sdpa_kernel([SDPBackend.MATH]):
        o32 = F.scaled_dot_product_attention(q32, k32.repeat_interleave(n, 1), v32.repeat_interleave(n, 1), is_causal=True)
    want = [o32, *torch.autograd.grad(o32, (q32, k32, v32), do.float())]
    return max(rel(a, b) for a, b in zip(got, want))


def main():
    print(torch.cuda.get_device_name(), "| torch", torch.__version__, "| cuDNN", torch.backends.cudnn.version())
    B, T = 4, 4096
    print(f"causal, B={B}, T={T}, head_dim={D}, kv_heads={HKV}; TFLOPS count causal work (fwd 2*B*H*T^2*D, bwd 2.5x fwd)")
    print(f"{'backend':<10}{'q heads':>8} | {'fwd ms':>7} {'fwd TF':>7} | {'fwd+bwd ms':>10} {'TF':>6} | max rel.err vs fp32")
    for name, backend in BACKENDS.items():
        try:
            err = error_vs_math(backend)
        except RuntimeError as e:
            print(f"{name:<10} unsupported: {str(e).splitlines()[0][:150]}")
            continue
        for H in (8, 12, 16):  # rungs C, E, F
            q, k, v = qkv(B, H, T)
            do = torch.randn_like(q)
            with torch.no_grad():
                fwd = timed(lambda: attend(backend, q, k, v), iters=20)
            both = timed(lambda: torch.autograd.grad(attend(backend, q, k, v), (q, k, v), do), iters=10)
            flops = 2 * B * H * T * T * D
            print(f"{name:<10}{H:>8} | {1e3 * fwd:7.2f} {flops / fwd / 1e12:7.0f} | {1e3 * both:10.2f} "
                  f"{3.5 * flops / both / 1e12:6.0f} | {err:.1e}")


if __name__ == "__main__":
    main()
