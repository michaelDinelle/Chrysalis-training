"""Train one Chrysalis model. Runs on the GPU box.

  python train.py --rung A --out runs/a-base                    # 20 tokens/param, default mix
  python train.py --rung C --lr 0.01 --linear kda --out runs/c-kda

Logs JSON lines to OUT/log.jsonl; saves OUT/ckpt.pt at the end (and every --save-every steps).
"""
import argparse
import copy
import json
import math
import os
import time

import torch

from chrysalis.data import Loader
from chrysalis.model import RUNGS, Config, Model, MoE, compile_blocks, flops_per_token, matmul_params, to_fp8
from chrysalis.optim import build, set_lr, wsd

PEAK_BF16 = 209.5e12  # RTX 5090 dense BF16 spec

ap = argparse.ArgumentParser()
ap.add_argument("--rung", default="A", choices=list(RUNGS))
ap.add_argument("--out", required=True)
ap.add_argument("--data", default=os.environ.get("CHRYSALIS_DATA", "/root/data"))
ap.add_argument("--mix", default="dclm=0.4,finephrase=0.2,finepdfs=0.15,math=0.1,code=0.15")
ap.add_argument("--tokens", type=float, default=0, help="training tokens; 0 = 20 x non-embedding params")
ap.add_argument("--seq-len", type=int, default=4096)
ap.add_argument("--batch-tokens", type=int, default=262144)
ap.add_argument("--micro-tokens", type=int, default=16384, help="per micro-batch; C+ at 16k needs --fp8 --compile")
ap.add_argument("--lr", type=float, default=0.01)
ap.add_argument("--wd", type=float, default=0.1)
ap.add_argument("--warmup", type=int, default=100)
ap.add_argument("--decay-frac", type=float, default=0.25)
ap.add_argument("--clip", type=float, default=0.5)
ap.add_argument("--ema", type=float, default=0.0, help="weight EMA over the decay phase (ablation; at rung A it scored worse than raw)")
ap.add_argument("--linear", default="gdn", choices=["gdn", "kda"])
ap.add_argument("--attn-every", type=int, default=4)
ap.add_argument("--no-attn-gate", action="store_true")
ap.add_argument("--no-sink", action="store_true")
ap.add_argument("--no-gated-norm", action="store_true")
ap.add_argument("--arch", default="chrysalis", choices=["chrysalis", "plain", "custom"],
                help="chrysalis: the full stack; plain: a strong standard transformer; custom: only the flags below")
ap.add_argument("--residual", default="prenorm", choices=["prenorm", "attnres"])
ap.add_argument("--engram-rows", type=int, default=0, help="rows per Engram hash table (a prime, e.g. 262139); 0 = off")
ap.add_argument("--moe-experts", type=int, default=0)
ap.add_argument("--compile", action="store_true", help="torch.compile each block (1.26x at rung C)")
ap.add_argument("--fp8", action="store_true", help="FP8 hidden GEMMs via torchao (with --compile: 1.41x at rung C)")
ap.add_argument("--eval-every", type=int, default=250)
ap.add_argument("--eval-batches", type=int, default=8)
ap.add_argument("--save-every", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max-steps", type=int, default=0, help="stop early (smoke tests); schedule still spans --tokens")
args = ap.parse_args()
if args.arch == "chrysalis":  # the chosen architecture (README / ROADMAP): every piece has a frontier-lab precedent
    args.residual, args.engram_rows, args.moe_experts = "attnres", args.engram_rows or 262139, args.moe_experts or 32
elif args.arch == "plain":  # full attention everywhere, pre-norm residual, dense MLP, no gates, sinks or memory
    args.attn_every, args.no_attn_gate, args.no_sink, args.no_gated_norm = 1, True, True, True

torch.manual_seed(args.seed)
torch.backends.cuda.matmul.allow_tf32 = True
os.makedirs(args.out, exist_ok=True)
d, layers, d_ff = RUNGS[args.rung]
cfg = Config(d=d, layers=layers, d_ff=d_ff, linear=args.linear, attn_every=args.attn_every,
             attn_gate=not args.no_attn_gate, sink=not args.no_sink, gated_norm=not args.no_gated_norm,
             residual=args.residual, engram_rows=args.engram_rows, moe_experts=args.moe_experts)
model = Model(cfg).cuda()
non_embed = matmul_params(model, blocks_only=True)  # active: routed experts count for their top-k share
tokens = int(args.tokens or 20 * non_embed)
rows = args.micro_tokens // args.seq_len
accum = args.batch_tokens // args.micro_tokens
steps = tokens // args.batch_tokens
fpt = flops_per_token(model, args.seq_len)
muon, adamw = build(model, args.lr, args.wd)  # before to_fp8, which keeps the same Parameters
opts = (muon, adamw)
if args.fp8:
    to_fp8(model)

mix = {k: float(v) for k, v in (kv.split("=") for kv in args.mix.split(","))}
train = Loader(args.data, mix, args.seq_len, rows, "train", args.seed)
val = {n: Loader(args.data, {n: 1}, args.seq_len, rows, "val").fixed_batches(args.eval_batches) for n in mix}
ema = None
start_step = 0
ckpt_path = f"{args.out}/ckpt.pt"
if os.path.exists(ckpt_path):  # resume
    ck = torch.load(ckpt_path, map_location="cuda", weights_only=False)
    model.load_state_dict(ck["model"])
    muon.load_state_dict(ck["muon"])
    adamw.load_state_dict(ck["adamw"])
    train.load_state(ck["loader"])
    start_step = ck["step"]
    if ck.get("ema"):
        ema = copy.deepcopy(model)
        ema.load_state_dict(ck["ema"])

if args.compile:  # after loading state: compiled wrappers prefix state_dict keys
    compile_blocks(model)
    if ema is not None:
        compile_blocks(ema)
log = open(f"{args.out}/log.jsonl", "a")


def emit(**rec):
    print(json.dumps(rec), flush=True)
    log.write(json.dumps(rec) + "\n")
    log.flush()


@torch.no_grad()
def evaluate(m):
    m.eval()
    out = {}
    for name, batches in val.items():
        losses = []
        for x, y, seq in batches:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                losses.append(m(x, seq, y).item())
        out[name] = sum(losses) / len(losses)
    m.train()
    out["mean"] = sum(out[n] for n in val) / len(val)
    return out


def plain(sd):
    """State dict without torch.compile's wrapper prefix, so it loads into an uncompiled model."""
    return {k.replace("._orig_mod", ""): v for k, v in sd.items()}


def save(step):
    torch.save(dict(model=plain(model.state_dict()), muon=muon.state_dict(), adamw=adamw.state_dict(), loader=train.state(),
                    step=step, ema=plain(ema.state_dict()) if ema else None, config=vars(cfg), args=vars(args)),
               ckpt_path + ".tmp")
    os.replace(ckpt_path + ".tmp", ckpt_path)


if start_step == 0:
    emit(event="start", rung=args.rung, params=sum(p.numel() for p in model.parameters()), non_embed=non_embed,
         tokens=tokens, steps=steps, accum=accum, flops_per_token=fpt, config=vars(cfg), args=vars(args))
decay_start = int(steps * (1 - args.decay_frac))
t0, tok_done = time.time(), 0
for step in range(start_step, steps):
    frac = wsd(step, steps, args.warmup, args.decay_frac)
    set_lr(opts, frac)
    total = 0.0
    for _ in range(accum):
        x, y, seq = train.batch()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(x, seq, y) / accum
        loss.backward()
        total += loss.detach()
    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
    for o in opts:
        o.step()
    model.zero_grad(set_to_none=True)
    moe_imbalance = max([m.balance() for m in model.modules() if isinstance(m, MoE)], default=1.0)
    if args.ema and step >= decay_start:
        if ema is None:
            ema = copy.deepcopy(model)
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), model.parameters()):
                pe.lerp_(p, 1 - args.ema)
    tok_done += args.batch_tokens
    last = step == steps - 1 or (args.max_steps and step + 1 - start_step >= args.max_steps)
    if step % 10 == 0 or last:
        torch.cuda.synchronize()
        dt = time.time() - t0
        tps = tok_done / dt
        loss_v = total.item()
        emit(step=step, loss=loss_v, lr=frac * args.lr, gnorm=gnorm.item(), tok_s=round(tps), mfu=round(fpt * tps / PEAK_BF16, 3),
             mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1), moe_max_load=round(moe_imbalance, 2))
        if not math.isfinite(loss_v):
            raise SystemExit("non-finite loss")
        t0, tok_done = time.time(), 0
    if step % args.eval_every == 0 or last:
        emit(step=step, val=evaluate(model), **({"val_ema": evaluate(ema)} if ema is not None else {}))
    if (args.save_every and step % args.save_every == 0 and step > start_step) or last:
        save(step + 1)
    if last:
        break
emit(event="done")
