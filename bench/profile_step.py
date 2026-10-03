"""Where does a training step's GPU time go? Drives the kernel order in ROADMAP.md §5. CUDA only.

  python bench/profile_step.py --rung C [--mix math=1]
"""
import argparse
import os
import sys
import time
from collections import defaultdict

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chrysalis.data import Loader  # noqa: E402
from chrysalis.model import Model, compile_blocks, make_config, to_fp8  # noqa: E402
from chrysalis.optim import SmallGrads, build  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rung", default="A")
ap.add_argument("--mix", default="math=0.5,code=0.5")
ap.add_argument("--micro-tokens", type=int, default=16384)
ap.add_argument("--data", default="/root/data")
ap.add_argument("--fp8", action="store_true")
ap.add_argument("--compile", action="store_true")
ap.add_argument("--no-profile", action="store_true")
ap.add_argument("--arch", default="chrysalis")
ap.add_argument("--set", default="")
args = ap.parse_args()

model = Model(make_config(args.rung, args.arch, args.set)).cuda()
muon, adamw = build(model, 0.01)
if args.fp8:
    to_fp8(model)
if args.compile:
    compile_blocks(model)
mix = {k: float(v) for k, v in (kv.split("=") for kv in args.mix.split(","))}
loader = Loader(args.data, mix, 4096, args.micro_tokens // 4096)
batches = [loader.batch() for _ in range(4)]  # built up front: training prefetches on a thread, so time the model only
turn = [0]
small = SmallGrads(model)  # as train.py: the small parameters' gradients summed by one foreach add per micro-batch


def micro():
    x, y, seq = batches[turn[0] % len(batches)]
    turn[0] += 1
    with torch.autocast("cuda", dtype=torch.bfloat16):
        model(x, seq, y).backward()
        small.collect()
        for m in model.modules():
            if hasattr(m, "commit"):
                m.commit()


def opt():
    small.release()
    muon.step()
    adamw.step()
    model.zero_grad(set_to_none=True)


for _ in range(5):  # compile Triton kernels / torch.compile graphs, warm caches
    micro()
    opt()
torch.cuda.synchronize()

timing = {}
s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
s.record()
for _ in range(10):
    micro()
e.record()
torch.cuda.synchronize()
timing["fwd+bwd (one micro-batch)"] = s.elapsed_time(e) / 10
steps = []
for _ in range(3):  # each step needs gradients: opt() frees them
    micro()
    s.record()
    opt()
    e.record()
    torch.cuda.synchronize()
    steps.append(s.elapsed_time(e))
timing["optimizer step"] = sum(steps) / len(steps)
host = []  # CPU time to enqueue one micro-batch from an idle GPU: close to the GPU time means launch-bound
for _ in range(3):
    torch.cuda.synchronize()
    t = time.perf_counter()
    micro()
    host.append((time.perf_counter() - t) * 1e3)
    torch.cuda.synchronize()
timing["host enqueue"] = min(host)
print(f"rung {args.rung} {args.arch} {args.set} fp8={args.fp8} compile={args.compile}: " + ", ".join(f"{k} {v:.1f} ms" for k, v in timing.items())
      + f", peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB, "
      + f"{args.micro_tokens / timing['fwd+bwd (one micro-batch)'] * 1e3:,.0f} tok/s before optimizer")
if args.no_profile:
    raise SystemExit

micro()  # steady state: gradients already exist, so the profile includes gradient accumulation like 31 of 32 micro-batches
torch.cuda.synchronize()
t_wall = time.time()
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    micro()
    torch.cuda.synchronize()
t_wall = (time.time() - t_wall) * 1e3

# Bucket kernels by what they are, so the answer is "which kernel to write", not a list of 300 names.
buckets = defaultdict(float)
rules = [("fused LM head + loss (Triton part)", ("softcap_ce",)),
         ("MoE expert matmuls (Triton)", ("_gmm_kernel", "_wgrad_kernel", "_cast_kernel", "_amax_kernel")),
         ("Attention Residuals (Triton)", ("depth_attn",)),
         ("MoE dispatch/combine/sort/topk (index, scatter, gather, sort, topk, kthvalue)",
          ("index", "scatter", "gather", "sort", "topk", "kthvalue", "radix", "bincount", "cumsum")),
         ("lm head + softcap + cross-entropy", ("cross_entropy", "log_softmax", "nll_loss", "tanh")),
         ("FLA linear attention (Triton)", ("chunk", "recompute_w_u", "wy_", "solve_tril", "kkt", "causal_conv", "conv1d")),
         ("full attention (flash varlen)", ("flash", "fmha", "attn")),
         ("GEMM (cuBLAS)", ("gemm", "sm90_xmma", "sm120", "cutlass", "ampere", "nvjet")),
         ("norms (rms_norm)", ("rms_norm", "norm")),
         ("optimizer / elementwise", ("elementwise", "vectorized", "multi_tensor", "adam", "foreach", "reduce", "copy"))]
total = 0.0
for ev in prof.key_averages():
    t = ev.self_device_time_total / 1e3
    if t <= 0:
        continue
    total += t
    name = ev.key.lower()
    for bucket, keys in rules:
        if any(k in name for k in keys):
            buckets[bucket] += t
            break
    else:
        buckets["other"] += t
print(f"\nOne micro-batch: {total:.1f} ms of GPU kernels in {t_wall:.1f} ms wall-clock under the profiler "
      f"(GPU idle ~{max(0, 1 - total / t_wall):.0%}: launch overhead and host syncs)")
print("GPU time by category:")
for b, t in sorted(buckets.items(), key=lambda kv: -kv[1]):
    print(f"  {b:<36} {t:8.1f} ms  {100 * t / total:5.1f}%")
print("\nTop kernels:")
print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=18, max_name_column_width=70))
