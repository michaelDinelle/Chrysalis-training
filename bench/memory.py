"""Where does GPU memory go in a training step? Exact bytes by component, the activations each block keeps for its
backward, and the measured peak. CUDA only.

  python bench/memory.py --rung B --set engram_rows=0,mome_rows=65536,layers=12   # Chrysalis 4 after its growth
  python bench/memory.py ... --saved   # also what each compiled graph saves for backward, by source line
"""
import argparse
import collections
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chrysalis.data import Loader  # noqa: E402
from chrysalis.model import Attention, Model, MoE, compile_blocks, make_config, to_fp8  # noqa: E402
from chrysalis.optim import build  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rung", default="B")
ap.add_argument("--arch", default="chrysalis")
ap.add_argument("--set", default="")
ap.add_argument("--micro-tokens", type=int, default=16384)
ap.add_argument("--mix", default="ew_hq=0.25,dclm=0.2,finephrase=0.1,ufw_style=0.1,ufw_qa=0.1,finepdfs=0.1,math=0.07,code=0.08")
ap.add_argument("--data", default="/root/data")
ap.add_argument("--no-fp8", action="store_true")
ap.add_argument("--no-compile", action="store_true")
ap.add_argument("--saved", action="store_true", help="list the tensors each compiled graph saves for backward")
args = ap.parse_args()
GB = 1e9

saved = []  # per compiled graph: (bytes, source line) of each tensor its forward keeps for backward
if args.saved:  # the partitioner runs only on a cache miss
    import torch._functorch.config as fc
    import torch._inductor.compile_fx as cfx
    import torch._inductor.config as ic

    fc.enable_autograd_cache, ic.fx_graph_cache = False, False
    partition = cfx.min_cut_rematerialization_partition

    def spy(gm, inputs, **kw):
        fw, bw = partition(gm, inputs, **kw)
        rows = []
        for n in next(n for n in fw.graph.nodes if n.op == "output").args[0][kw["num_fwd_outputs"]:]:
            v, base = n.meta.get("val"), n
            while getattr(base.target, "is_view", False):
                base = base.args[0]
            if isinstance(v, torch.Tensor) and base.op != "placeholder":  # inputs and their views cost nothing new
                tr = n.meta.get("stack_trace", "").splitlines()
                i = max((i for i, ln in enumerate(tr) if ln.strip().startswith("File")), default=None)
                where = "?" if i is None else (os.path.basename(tr[i].split('"')[1]) + ":" + tr[i].split("line ")[1].split(",")[0]
                                               + "  " + (tr[i + 1].strip() if i + 1 < len(tr) else ""))
                rows.append((v.numel() * v.element_size(), f"{str(v.dtype)[6:]}{list(v.shape)}", where[:110]))
        saved.append(rows)
        return fw, bw

    cfx.min_cut_rematerialization_partition = spy

cfg = make_config(args.rung, args.arch, args.set)
model = Model(cfg).cuda()
muon, adamw = build(model, 0.004, table_lr=0.2)
if not args.no_fp8:
    to_fp8(model)


class Meter(torch.nn.Module):
    """What a block leaves allocated after its forward: its output plus everything it keeps for backward."""

    def __init__(self, block):
        super().__init__()
        self.block, self.bytes = block, 0

    def forward(self, *a):
        before = torch.cuda.memory_allocated()
        out = self.block(*a)
        self.bytes = torch.cuda.memory_allocated() - before
        return out


if not args.no_compile:
    compile_blocks(model)
kinds = [("attention" if isinstance(b.mix, Attention) else cfg.linear) + (" + MoE" if isinstance(b.mlp, MoE) else " + MLP")
         for b in model.blocks]
model.blocks = torch.nn.ModuleList(Meter(b) for b in model.blocks)

loader = Loader(args.data, {k: float(v) for k, v in (kv.split("=") for kv in args.mix.split(","))}, 4096,
                args.micro_tokens // 4096)
batches = [loader.batch() for _ in range(2)]
fwd = {}


def micro(x, y, seq):
    before = torch.cuda.memory_allocated()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(x, seq, y)
    fwd["total"] = torch.cuda.memory_allocated() - before - loss.numel() * loss.element_size()
    loss.backward()
    for m in model.moes:
        m.commit()


def step():
    for b in batches:  # the second micro-batch accumulates into existing gradients, as 15 of every 16 do
        micro(*b)
    muon.step()
    adamw.step()


try:
    for _ in range(2):  # compile, autotune, create optimizer state
        step()
        model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    step()
except torch.OutOfMemoryError:
    raise SystemExit(f"size {args.rung} with {args.set}: out of memory at {torch.cuda.max_memory_allocated() / GB:.1f} GB "
                     f"allocated, {torch.cuda.max_memory_reserved() / GB:.1f} GB reserved, of "
                     f"{torch.cuda.get_device_properties(0).total_memory / GB:.1f} GB")
static_measured = torch.cuda.memory_allocated()  # weights, gradients, optimizer state, buffers: activations are freed
peak, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
model.zero_grad(set_to_none=True)


def nbytes(ts):
    return sum(t.numel() * t.element_size() for t in ts)


def component(name):
    return ("embedding" if name.startswith("embed.") else "LM head" if name.startswith("head.") else
            "MoE experts" if name.endswith(("w_gu", "w_down")) else "MoME tables" if name.endswith("mome.table") else
            "everything else")


rows = collections.defaultdict(lambda: [0, 0, 0, 0, ""])  # params, weight bytes, gradient bytes, state bytes, optimizer
muon_ids = {id(p) for g in muon.param_groups for p in g["params"]}
for n, p in model.named_parameters():
    r = rows[component(n)]
    r[0] += p.numel()
    r[1] += p.numel() * p.element_size()
    r[2] += p.numel() * 4  # fp32 gradients (zeroed above; every parameter gets one each step)
    st = (muon if id(p) in muon_ids else adamw).state.get(p, {})
    r[3] += nbytes(v for v in st.values() if torch.is_tensor(v))
    r[4] = " + ".join(sorted({*filter(None, r[4].split(" + ")), "Muon bf16" if id(p) in muon_ids else "AdamW fp32"}))
caches = nbytes(b for m in model.moes for n, b in m.named_buffers(recurse=False) if n.startswith(("wb_", "w8", "amax")))
other_buffers = nbytes(model.buffers()) - caches
print(f"size {args.rung}: {cfg.d} wide x {cfg.layers} layers, {cfg.moe_experts} experts, mome_rows={cfg.mome_rows}, "
      f"engram_rows={cfg.engram_rows}; {args.micro_tokens:,}-token micro-batches, fp8={not args.no_fp8}, "
      f"compiled={not args.no_compile}")
print(f"  {'GB':<17}{'params':>9}{'weights':>9}{'grads':>8}{'opt state':>11}")
for k, (n, w, g, s, o) in rows.items():
    print(f"  {k:<17}{n / 1e6:8.1f}M{w / GB:9.3f}{g / GB:8.3f}{s / GB:11.3f}  {o}")
tot = [sum(r[i] for r in rows.values()) for i in range(4)]
print(f"  {'total':<17}{tot[0] / 1e6:8.1f}M{tot[1] / GB:9.3f}{tot[2] / GB:8.3f}{tot[3] / GB:11.3f}")
static = sum(tot[1:]) + caches + other_buffers
print(f"  MoE bf16/FP8 weight copies {caches / GB:.3f}, other buffers {other_buffers / GB:.3f}; static {static / GB:.3f} GB "
      f"(measured after the optimizer step: {static_measured / GB:.3f})")
blocks = sum(b.bytes for b in model.blocks)
print(f"activations kept for backward, one micro-batch: {fwd['total'] / GB:.3f} GB")
for i, (b, kind) in enumerate(zip(model.blocks, kinds)):
    print(f"  block {i:<3}{kind:<20}{b.bytes / GB:7.3f}")
print(f"  {'embedding, final depth-attention, norm, LM head + loss':<26}{(fwd['total'] - blocks) / GB:7.3f}")
print(f"peak {peak / GB:.2f} GB = static {static_measured / GB:.2f} + activations {fwd['total'] / GB:.2f} "
      f"+ transient {(peak - static_measured - fwd['total']) / GB:.2f}; reserved {reserved / GB:.2f} of "
      f"{torch.cuda.get_device_properties(0).total_memory / GB:.1f} GB")
for i, rs in enumerate(saved):
    by = collections.defaultdict(int)
    for size, desc, line in rs:
        by[f"{desc:<22} {line}"] += size
    print(f"\ncompiled graph {i}: saves {sum(by.values()) / GB:.3f} GB")
    for k, v in sorted(by.items(), key=lambda kv: -kv[1])[:12]:
        print(f"  {v / GB:7.3f}  {k}")
