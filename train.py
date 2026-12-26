import dataclasses
import json
import math
import os
from pathlib import Path
import threading
import time

import numpy as np
import torch
from safetensors.torch import save_file
from torch._inductor import config as inductor_config

from chrysalis import model as arch
from chrysalis.recipe import BATCH, BAG, BAG_END, COLD, DECAY_START, META_END, MIXES, SECONDS, Clock, phase
from chrysalis.data import Prefetcher, Rows, prefix_tokens
from chrysalis.model import (
    CONFIG,
    COPY_ID,
    TOKENIZER,
    VOCAB,
    Model,
    MoE,
    compile_blocks,
    flops_per_token,
    matmul_params,
    mults,
    pull_backs,
    soft_targets,
    to_fp8,
    tune_gemms,
)
from chrysalis.optim import LR, WD, SmallGrads, build, clip_grads, set_lr, zero_grads
from chrysalis.kernels import fp8
from chrysalis.kernels.grouped_gemm import wgrad_mode

DATA, OUT = "data/train", "."
MICRO, SEQ = 32768, 2048
WARMUP, CLIP, MOMENTUM, MOMENTUM_WARMUP = 0.025, 0.5, 0.98, 0.10
RAMP, RAMP_START = 0.6, 8
PREFIX_LAMBDA, PREFIX_UNTIL, SAMPLED = 0.25, 0.667, 12288
LOG_EVERY = 10
TSA_FLOOR, PEAK_BF16 = 0.05, 209.5e12


def settings():
    """Describe the exact imported trial for the live dashboard."""
    pools = {}
    for f in Path(DATA).glob("*/*.bin"):
        if f.name != "val.bin":
            pools[f.parent.name] = pools.get(f.parent.name, 0) + f.stat().st_size // 2

    def mix(weights):
        return ",".join(f"{k}={v}" for k, v in weights.items())

    return dict(
        config=dict(
            **dataclasses.asdict(CONFIG), vocab=VOCAB, heads=arch.HEADS, head_dim=arch.HEAD_DIM,
            kv_heads=arch.KV_HEADS, attn_every=arch.ATTN_EVERY, rope_frac=arch.ROPE_FRAC,
            attn_gate=True, sink=True, gated_norm=True, softcap=arch.SOFTCAP,
            moe_experts=arch.EXPERTS, moe_topk=arch.TOPK, moe_shared=1, moe_every=2,
            mome_rows=arch.MOME_ROWS, mome_slots=arch.MOME_SLOTS, residual="dar",
        ),
        args=dict(
            batch_tokens=BATCH, seq_len=SEQ, lr=LR, warmup=WARMUP, decay_frac=1 - DECAY_START,
            wd=WD, clip=CLIP, mix=mix(MIXES["tok"]), decay_mix=mix(MIXES["decay"]),
        ),
        pools=pools,
    )


if Path.cwd().parent.name != "runs" or os.path.exists("log.jsonl"):
    raise RuntimeError("Use run.py in a fresh trial")
with open("settings.json", "x") as f:
    json.dump(settings(), f)
torch.manual_seed(0)
torch.backends.cuda.matmul.allow_tf32 = True
rows, accum = MICRO // SEQ, BATCH // MICRO
model = Model(CONFIG).cuda()
for mome in model.momes:
    mome.row_of.copy_(torch.from_numpy(np.load(os.path.join(TOKENIZER, "mome_rows.npy")).astype(np.int64)))
muon, adamw = build(model)
to_fp8(model)
opts, non_embed, fpt = (muon, adamw), matmul_params(model, blocks_only=True), flops_per_token(model, SEQ)


prefix_table = prefix_tokens(TOKENIZER)
loader = Rows(
    DATA,
    [(0, ph, mix) for ph, mix in MIXES.items()],
    SEQ,
    rows,
    bag=BAG,
    prefix=prefix_table.numpy(),
    vocab=VOCAB,
    copy=COPY_ID,
)
prefix_table = prefix_table.cuda()
train = Prefetcher(loader)
moes = [m for m in model.modules() if isinstance(m, MoE)]
compile_blocks(model, graphs=True)
log = open(f"{OUT}/log.jsonl", "w")


def emit(**rec):
    rec["time"] = round(time.time(), 2)
    print(json.dumps(rec), flush=True)
    log.write(json.dumps(rec) + "\n")
    log.flush()


@torch.no_grad()
def save(step):
    tensors = {
        k.replace("._orig_mod", ""): v.detach().contiguous().cpu() for k, v in model.state_dict().items()
    }
    os.mkdir("final")
    save_file(tensors, "final/model.safetensors")
    with open("final/meta.json", "w") as f:
        json.dump(dict(step=step, tokens_seen=tokens_seen, config=dataclasses.asdict(CONFIG)), f)


tsa = {}


@torch.no_grad()
def terminal_average(last):
    params = list(model.parameters())
    if tsa.get("shapes") != [p.shape for p in params]:
        tsa.update(
            shapes=[p.shape for p in params],
            n=0,
            thread=None,
            sum=[torch.zeros(p.shape, dtype=torch.float32) for p in params],
            stage=[torch.empty(p.shape, dtype=torch.float32, pin_memory=True) for p in params],
        )
    if tsa["thread"] is not None:
        tsa["thread"].join()
    for s, p in zip(tsa["stage"], params):
        s.copy_(p.detach(), non_blocking=True)
    copied = torch.cuda.Event()
    copied.record()

    def add():
        copied.synchronize()
        for a, s in zip(tsa["sum"], tsa["stage"]):
            a.add_(s)

    tsa["thread"] = threading.Thread(target=add)
    tsa["thread"].start()
    tsa["n"] += 1
    if last:
        tsa["thread"].join()
        n = tsa["n"]
        for p, a in zip(model.parameters(), tsa["sum"]):
            p.copy_((0.5 * p.float() + 0.5 / n * a.to(p.device)).to(p.dtype))
        tsa.clear()
        fp8._steps[0] += 1


tuned = ".cache/tunableop.csv"
os.makedirs(".cache", exist_ok=True)
inductor_config.triton.force_cudagraphs_warmup = True
tokens_seen, skipped = 0, 0
clock = Clock(torch.cuda.synchronize)
emit(
    event="start",
    step=0,
    params=sum(p.numel() for p in model.parameters()),
    active_non_embed=non_embed,
    budget_seconds=SECONDS,
    cold_updates=COLD,
    accum=accum,
    flops_per_token=fpt,
    schedule=dict(
        batch_tokens=BATCH, tst_frac=BAG_END, tst_bag=BAG, decay_frac=1 - DECAY_START, layers=CONFIG.layers
    ),
)
t0, tok_window, pos_window = time.monotonic(), 0, 0
previous_phase = None
bag_updates = 0
while True:
    step, progress = clock.steps, clock.begin()
    ph = phase(progress)
    if ph != previous_phase:
        emit(event="phase", phase=ph, step=step, elapsed=clock.elapsed)
        previous_phase = ph
    bag_updates += int(ph == "bag")
    # Preserve the stock per-microbatch ramp while the timed clock is frozen.
    # Then continue from the warm-up boundary to full context at 60% elapsed.
    cold_fraction = COLD / 760
    ramp_progress = cold_fraction + (RAMP - cold_fraction) * progress / RAMP
    window = None if progress >= RAMP else int(RAMP_START + (SEQ - RAMP_START) * ramp_progress / RAMP)
    if step < COLD:
        window = lambda b: int(RAMP_START + (SEQ - RAMP_START) * b / accum / (RAMP * 760))
    candidates = (
        0
        if progress >= META_END
        else int(SAMPLED * (2.25 if ph == "bag" else 1) * (2 if progress >= 0.9 * DECAY_START else 1))
    )
    train.begin(accum, ph, MIXES[ph], window, candidates)
    frac = (
        min(1.0, (step + 1) / 19)
        if step < COLD
        else COLD / 19 + (1 - COLD / 19) * min(1.0, progress / WARMUP)
    )
    if progress >= DECAY_START:
        frac = 1 - (1 - TSA_FLOOR) * math.sqrt((progress - DECAY_START) / (1 - DECAY_START))
    set_lr(opts, frac)
    muon.param_groups[0]["momentum"] = 0.85 + (MOMENTUM - 0.85) * min(1.0, progress / MOMENTUM_WARMUP)
    total, small = torch.zeros((), device="cuda"), SmallGrads(model)
    lam = PREFIX_LAMBDA * min(1.0, max(0.0, 2 * (1 - progress / PREFIX_UNTIL)))
    pairs, got, micro = mults(model), 0, 0
    while got < BATCH:
        x, y, seq, extra = train.batch()
        wgrad_mode(micro, got + len(x) >= BATCH)
        micro += 1
        targets = y
        if y.dim() == 1 and lam:
            ids, w = soft_targets(y, prefix_table, lam)
            targets = dict(ids=ids, weights=w, y=y)
        if "candidates" in extra:
            targets = dict(
                targets if isinstance(targets, dict) else dict(ids=y, y=y), candidates=extra["candidates"]
            )
        if progress >= META_END:
            targets = dict(targets if isinstance(targets, dict) else dict(ids=y, y=y), fp8=True)
        torch.compiler.cudagraph_mark_step_begin()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(x, seq, targets) * (len(x) / BATCH)
        got += len(x)
        loss.backward()
        small.collect()
        for m in moes:
            m.commit()
        total += loss.detach()
    small.release()
    pull_backs(pairs)
    unclipped = {id(p) for _, mult in pairs for p in mult.parameters()}
    gnorm = clip_grads([p for p in model.parameters() if id(p) not in unclipped], CLIP)
    if math.isfinite(gnorm):
        for o in opts:
            o.step()
    else:
        skipped += 1
        emit(event="skip", step=step, reason="non-finite gradient norm")
    zero_grads(model)
    if step == 0:
        tune_gemms(tuned)
    else:
        inductor_config.triton.force_cudagraphs_warmup = False
    for m in moes:
        m.step_balance()
    moe_imbalance = torch.stack([m.balance() for m in moes]).max()
    if skipped or not torch.isfinite(total).item():
        raise RuntimeError("invalid update")
    raw = BATCH * (BAG if ph == "bag" else 1)
    tokens_seen += raw
    tok_window += raw
    pos_window += BATCH
    last = clock.finish()
    # Seven elapsed-time snapshots plus the terminal update, as in the original 8-way average.
    if last or (tsa.get("n", 0) < 7 and clock.elapsed / SECONDS >= 1 - (7 - tsa.get("n", 0)) * 0.0107):
        terminal_average(last)
    if step % LOG_EVERY == 0 or last:
        dt = time.monotonic() - t0
        emit(
            step=step,
            elapsed=clock.elapsed,
            loss=total.item(),
            lr=frac * LR,
            gnorm=gnorm,
            tok_s=round(tok_window / dt),
            mfu=round(fpt * pos_window / dt / PEAK_BF16, 3),
            mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1),
            moe_max_load=round(moe_imbalance.item(), 2),
            tokens_seen=tokens_seen,
            skipped=skipped,
        )
        t0, tok_window, pos_window = time.monotonic(), 0, 0
    if last:
        break
save(clock.steps)
emit(
    event="done",
    step=clock.steps,
    tokens_seen=tokens_seen,
    bag_updates=bag_updates,
    previous=clock.previous,
    elapsed=clock.elapsed,
)
