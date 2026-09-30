"""Where does GPU memory go? Parameter memory by component, then measured peak for one training step.

  python bench/memory.py --rung C [--set engram_rows=81929] [--micro-tokens 8192]
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chrysalis.data import Loader  # noqa: E402
from chrysalis.model import Model, compile_blocks, make_config, to_fp8  # noqa: E402
from chrysalis.optim import build  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rung", default="C")
ap.add_argument("--arch", default="chrysalis")
ap.add_argument("--set", default="")
ap.add_argument("--micro-tokens", type=int, default=8192)
args = ap.parse_args()

cfg = make_config(args.rung, args.arch, args.set)
model = Model(cfg).cuda()
groups = {"MoE experts": ("w_gu", "w_down"), "Engram tables": ("engram.table",),
          "embedding + LM head": ("embed.", "head.")}
counts = {k: 0 for k in [*groups, "everything else"]}
for n, p in model.named_parameters():
    k = next((g for g, keys in groups.items() if any(n.endswith(key) or n.startswith(key) for key in keys)), "everything else")
    counts[k] += p.numel()
muon, adamw = build(model, 0.008)
to_fp8(model)
compile_blocks(model)
print(f"size {args.rung} ({cfg.d} wide x {cfg.layers} layers), experts={cfg.moe_experts}, engram_rows={cfg.engram_rows}, "
      f"micro-batch {args.micro_tokens} tokens")
for k, v in counts.items():  # fp32 weight + fp32 grad + optimizer state (Muon bf16 momentum 2 B, AdamW 8 B)
    opt = 8 if k in ("Engram tables", "embedding + LM head") else 2
    print(f"  {k:<22} {v / 1e6:8.1f}M params -> {v * (8 + opt) / 1e9:5.2f} GB (weights+grads+optimizer)")
loader = Loader("/root/data", {"dclm": 1}, 4096, args.micro_tokens // 4096)
torch.cuda.reset_peak_memory_stats()
try:
    for _ in range(2):
        x, y, seq = loader.batch()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(x, seq, y).backward()
        for m in model.modules():
            if hasattr(m, "commit"):
                m.commit()
        muon.step()
        adamw.step()
        static = torch.cuda.memory_allocated()  # weights + grads + optimizer states, activations freed
        model.zero_grad(set_to_none=True)
    peak = torch.cuda.max_memory_allocated()
    print(f"  measured: static {static / 1e9:.1f} GB, peak {peak / 1e9:.1f} GB -> activations/temporaries "
          f"~{(peak - static) / 1e9:.1f} GB; GPU capacity {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
except torch.OutOfMemoryError:
    print(f"  OUT OF MEMORY; peak before failure {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
