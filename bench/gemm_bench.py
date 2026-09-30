"""BF16 vs FP8 GEMM throughput at the ladder's shapes. CUDA only.

Tests the single-source claim that FP8 GEMMs run ~3x BF16 on an RTX 5090 (research/06),
then runs BF16 GEMMs back to back to expose power or thermal throttling on the host.
Usage: python bench/gemm_bench.py [--sustain SECONDS]
"""
import argparse
import subprocess
import time

import torch

from timing import timed

TOKENS = 16384  # one micro-batch: 4 sequences x 4096 tokens
SHAPES = [("square 8192", 8192, 8192, 8192)]  # (label, M, K, N): out[M, N] = a[M, K] @ w[N, K]^T
for rung, d, d_ff in (("C", 1024, 2816), ("E", 1536, 4096), ("F", 2048, 5504)):  # RECIPE.md ladder
    SHAPES += [
        (f"{rung} qkv", TOKENS, d, 3 * d),
        (f"{rung} mlp-up", TOKENS, d, 2 * d_ff),
        (f"{rung} mlp-down", TOKENS, d_ff, d),
        (f"{rung} lm-head", TOKENS, d, 65536),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sustain", type=float, default=20, help="seconds of back-to-back BF16 GEMMs (0 = skip)")
    args = ap.parse_args()
    dev = torch.device("cuda")
    print(torch.cuda.get_device_name(), "| torch", torch.__version__, "| CUDA", torch.version.cuda)
    x = torch.empty(2**28, device=dev)  # 1 GiB
    y = torch.empty_like(x)
    gbps = 2 * x.nbytes / timed(lambda: y.copy_(x)) / 1e9  # read + write
    print(f"memory copy {gbps:.0f} GB/s (5090 spec 1792; most Vast 5090s list ~1450; ~700 means a degraded card)")
    del x, y
    one = torch.ones((), device=dev)

    print(f"\n{'shape':<14}{'M':>7}{'K':>7}{'N':>7} | TFLOPS  bf16  fp8-tw  fp8-tw-fast  fp8-row | best fp8/bf16 | fp8 rel.err")
    for label, M, K, N in SHAPES:
        a = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        w = torch.randn(N, K, device=dev, dtype=torch.bfloat16)
        a8, w8 = a.to(torch.float8_e4m3fn), w.to(torch.float8_e4m3fn)
        row_a, row_b = torch.ones(M, 1, device=dev), torch.ones(1, N, device=dev)
        runs = {  # _scaled_mm wants a row-major and b column-major, hence w8.t()
            "bf16": lambda: a @ w.t(),
            "fp8-tw": lambda: torch._scaled_mm(a8, w8.t(), scale_a=one, scale_b=one, out_dtype=torch.bfloat16),
            "fp8-tw-fast": lambda: torch._scaled_mm(a8, w8.t(), scale_a=one, scale_b=one, out_dtype=torch.bfloat16,
                                                    use_fast_accum=True),
            "fp8-row": lambda: torch._scaled_mm(a8, w8.t(), scale_a=row_a, scale_b=row_b, out_dtype=torch.bfloat16),
        }
        tflops = {}
        for name, fn in runs.items():
            try:
                tflops[name] = 2 * M * N * K / timed(fn) / 1e12
            except RuntimeError as e:  # config unsupported on this GPU / torch build
                tflops[name] = float("nan")
                print(f"  {label} {name}: {str(e).splitlines()[0][:150]}")
        # Same fp8-representable inputs in fp32, so the error is the kernel's, not quantization's.
        ref = a8.float() @ w8.float().t()
        err = ((runs["fp8-tw"]().float() - ref).norm() / ref.norm()).item()
        best_fp8 = max((t for n, t in tflops.items() if n != "bf16" and t == t), default=float("nan"))  # t == t skips NaN
        print(f"{label:<14}{M:>7}{K:>7}{N:>7} | {tflops['bf16']:11.0f} {tflops['fp8-tw']:7.0f} {tflops['fp8-tw-fast']:12.0f} "
              f"{tflops['fp8-row']:8.0f} | {best_fp8 / tflops['bf16']:13.2f} | {err:.1e}")
        del a, w, a8, w8, ref

    if args.sustain > 0:
        a = torch.randn(8192, 8192, device=dev, dtype=torch.bfloat16)
        b = torch.randn_like(a)
        windows, stop = [], time.time() + args.sustain
        while time.time() < stop:
            n, t0 = 0, time.time()
            while time.time() - t0 < 1.0:
                for _ in range(10):
                    a @ b
                torch.cuda.synchronize()
                n += 10
            windows.append(2 * 8192**3 * n / (time.time() - t0) / 1e12)
        print(f"\nsustained bf16 8192^3 for {len(windows)} s: first {windows[0]:.0f}, last {windows[-1]:.0f}, "
              f"min {min(windows):.0f} TFLOPS (a falling curve means power/thermal throttling)")
        print(subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.max.sm,power.draw,power.limit,temperature.gpu",
                              "--format=csv"], capture_output=True, text=True).stdout)


if __name__ == "__main__":
    main()
