import dataclasses
import gc
import json
import math
import os
import shutil
import threading
import time

import numpy as np
import torch
from safetensors.torch import save_file
from torch._inductor import config as inductor_config

from chrysalis.data import Prefetcher, Rows, prefix_tokens
from chrysalis.model import (ATTN_EVERY, COPY_ID, NARROW, TOKENIZER, VOCAB, WIDE, Model, MoE, compile_blocks,
                             flops_per_token, matmul_params, mults, pull_backs, soft_targets, to_fp8, tune_gemms, widen,
                             widen_state, width_axes)
from chrysalis.optim import LR, SmallGrads, build, clip_grads, set_lr, wsd, zero_grads
from kernels import fp8
from kernels.grouped_gemm import wgrad_mode

DATA, OUT = "data/train", "run"
STEPS, BATCH, MICRO, SEQ = 4000, 262144, 8192, 4096
WARMUP, DECAY_FRAC, CLIP, MUON_LR, MOMENTUM, MOMENTUM_WARMUP = 100, 0.45, 0.5, 0.002, 0.98, 400
BAGS, BAG, GROW_AT, WIDE_RHO, WIDE_WARMUP = 0.2, 8, 0.5, 1.3, 250
META_UNTIL, RAMP, RAMP_START = 0.85, 0.6, 8
KD, KD_ALPHA, PREFIX_LAMBDA, PREFIX_UNTIL, SAMPLED = 12, 0.8, 0.25, 0.667, 12288
LONG_FROM, LONG_RATE, LONG_LEN = 0.4, (2, 0.5), 32768
EVAL_EVERY, EVAL_BATCHES, LOG_EVERY, SAVE_EVERY = 250, 8, 10, 1000
TSA_FLOOR, PEAK_BF16 = 0.05, 209.5e12
MIX = dict(climbmix=0.2, dclm=0.16, finephrase_faq=0.04, finephrase_tutorial=0.04, finephrase_table=0.05,
           finephrase_math=0.05, ufw_qa=0.07, finepdfs=0.07, math=0.08, tpt=0.04, code_py=0.08, code=0.07,
           reason_web=0.015, reason_omi2=0.015, reason_stem=0.008, reason_nmath=0.006, reason_ncode=0.006)
BAG_MIX = dict(climbmix=0.2, dclm=0.16, finephrase_faq=0.04, finephrase_tutorial=0.04, finephrase_table=0.05,
               finephrase_math=0.05, ufw_qa=0.07, finepdfs=0.07, math=0.12, code=0.15, reason_web=0.015,
               reason_omi2=0.015, reason_stem=0.008, reason_nmath=0.006, reason_ncode=0.006)
DECAY_MIX = dict(climbmix=0.1, dclm=0.1, finephrase_faq=0.03, finephrase_tutorial=0.03, finephrase_table=0.03,
                 finephrase_math=0.04, ufw_qa=0.05, finepdfs=0.1, math=0.1, code_py=0.10, code=0.08, tpt=0.06,
                 reason_web=0.03, reason_omi2=0.03, reason_stem=0.02, reason_nmath=0.02, reason_ncode=0.02,
                 nemo_mc=0.02, nemo_gen=0.02, nemo_fact=0.02)
LONG_MIX = dict(pdf_long=0.4, rex=0.17, repo_code=0.26, pg19=0.17)
WEB = ("climbmix", "dclm", "finepdfs")

torch.manual_seed(0)
torch.backends.cuda.matmul.allow_tf32 = True
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(OUT)
rows, accum = MICRO // SEQ, BATCH // MICRO
tst_step, grow_step = int(BAGS * STEPS), int(GROW_AT * STEPS)
decay_step = int(STEPS * (1 - DECAY_FRAC))
sample_end, long_step, slots = int(0.85 * STEPS), int(LONG_FROM * STEPS), LONG_LEN // MICRO


def source(name):
    parts, core = name.split("."), NARROW.layers - ATTN_EVERY
    if parts[0] == "blocks" and int(parts[1]) >= ATTN_EVERY + core:
        if parts[2] in ("dar1", "dar2"):
            return None
        parts[1] = str(int(parts[1]) - core)
    return ".".join(parts)


with torch.device("meta"):
    wide = Model(WIDE)
    non_embed = matmul_params(wide, blocks_only=True)
    grown_fpt = flops_per_token(wide, SEQ)
    narrow = {k: v.shape for k, v in Model(NARROW).state_dict().items()}
    widened = {n: [(a, b) for a, b, _ in width_axes(n, narrow[source(n)], p.shape, WIDE)]
               for n, p in wide.named_parameters() if source(n) is not None}
    del wide


def make(c):
    m = Model(c).cuda()
    table = torch.from_numpy(np.load(os.path.join(TOKENIZER, "mome_rows.npy")).astype(np.int64))
    for mome in m.momes:
        mome.row_of.copy_(table)
    if c is WIDE:
        for n, p in m.named_parameters():
            if widened.get(n):
                p.widened = widened[n]
    mu, ad = build(m, MUON_LR if c is WIDE else LR)
    to_fp8(m)
    return m, mu, ad


cfg = NARROW
model, muon, adamw = make(cfg)
opts = (muon, adamw)
fpt = flops_per_token(model, SEQ)


def long_rate(step):
    return 0 if step < long_step else LONG_RATE[0] if step < grow_step else LONG_RATE[1]


def long_at(b):
    step, k = divmod(b, accum)
    rate = long_rate(step)
    return k % slots == 0 and k // slots < int((step + 1) * rate) - int(step * rate)


def displaced(m, step):
    f = long_rate(step) * LONG_LEN / BATCH
    total = sum(m.values())
    web = sum(v for k, v in m.items() if k in WEB) / total
    if not f or web <= f:
        return m
    return {k: v / total * (1 - f / web if k in WEB else 1) / (1 - f) for k, v in m.items()}


base = [(0, "bag", BAG_MIX), (tst_step, "tok", MIX), (decay_step, "decay_meta", DECAY_MIX),
        (max(decay_step, int(META_UNTIL * STEPS)), "decay", DECAY_MIX)]
phases = []
for cut in sorted({s for s, _, _ in base} | {long_step, grow_step}):
    _, ph, mix = next(e for e in reversed(base) if e[0] <= cut)
    phases.append((cut * accum, ph, displaced(mix, cut)))
ramp_steps = RAMP * STEPS
window = lambda b: None if b / accum >= ramp_steps else int(RAMP_START + (SEQ - RAMP_START) * b / accum / ramp_steps)
prefix_table = prefix_tokens(TOKENIZER)
prefix_lam = lambda step: PREFIX_LAMBDA * min(1.0, max(0.0, 2 * (1 - step / STEPS / PREFIX_UNTIL)))


def sampled(b):
    s = b // accum
    if s >= sample_end:
        return 0
    return int(SAMPLED * (2.25 if s < tst_step else 1) * (2 if s >= 0.9 * decay_step else 1))


loader = Rows(DATA, phases, SEQ, rows, bag=BAG, window=window, kd=KD, sampled=sampled, prefix=prefix_table.numpy(),
              vocab=VOCAB, copy=COPY_ID, long=dict(mix=LONG_MIX, len=LONG_LEN, slots=slots, at=long_at))
prefix_table = prefix_table.cuda()
val = {}
for n in loader.names:
    v = Rows(DATA, [(0, "val", {n: 1})], SEQ, rows)
    val[n] = [v.batch()[:3] for _ in range(EVAL_BATCHES)]
train = Prefetcher(loader)
moes = [m for m in model.modules() if isinstance(m, MoE)]
compile_blocks(model, graphs=True)
log = open(f"{OUT}/log.jsonl", "w")


def grow():
    global cfg, model, muon, adamw, opts, moes, fpt, loss, o, m, pairs
    plain = lambda n: n.replace("._orig_mod", "")
    host = lambda st: {k: v.cpu() if torch.is_tensor(v) else v for k, v in st.items()}
    old = host({plain(k): v for k, v in model.state_dict().items()})
    shapes = {plain(n): p.shape for n, p in model.named_parameters()}
    states = {plain(n): [host(o_old.state[p]) if p in o_old.state else None for o_old in (muon, adamw)]
              for n, p in model.named_parameters()}
    model = muon = adamw = opts = moes = loss = o = m = pairs = None
    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()
    new, mu, ad = make(WIDE)
    with torch.no_grad():
        for k, v in new.state_dict().items():
            if source(k) is not None:
                v.copy_(widen(k, old[source(k)].to(v.device), v.shape, WIDE))
    for n, p in new.named_parameters():
        if source(n) is None:
            continue
        for st, o_new in zip(states[source(n)], (mu, ad)):
            if st is not None:
                st = {k: v.to(p.device) if torch.is_tensor(v) else v for k, v in st.items()}
                o_new.state[p] = widen_state(st, n, shapes[source(n)], p.shape, WIDE)
    cfg, model, muon, adamw = WIDE, new, mu, ad
    opts, moes, fpt = (muon, adamw), [m for m in model.modules() if isinstance(m, MoE)], flops_per_token(model, SEQ)
    del new, mu, ad, old, shapes, states, st, p
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    compile_blocks(model, graphs=False)


def emit(**rec):
    rec["time"] = round(time.time(), 2)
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
            seq = dataclasses.replace(seq, plans={})
            with torch.autocast("cuda", dtype=torch.bfloat16):
                torch.compiler.cudagraph_mark_step_begin()
                losses.append(m(x, seq, y))
        out[name] = torch.stack(losses).mean().item()
    m.train()
    out["mean"] = sum(out[n] for n in val) / len(val)
    return out


saving = {}


def save(step, blocking=False):
    if saving.get("thread") is not None:
        saving["thread"].join()
    pinned = saving.setdefault("pinned", {})
    tensors = {}
    for k, v in model.state_dict().items():
        k, v = k.replace("._orig_mod", ""), v.detach().contiguous()
        if k not in pinned or pinned[k].shape != v.shape or pinned[k].dtype != v.dtype:
            pinned[k] = torch.empty(v.shape, dtype=v.dtype, pin_memory=True)
        pinned[k].copy_(v, non_blocking=True)
        tensors[k] = pinned[k]
    torch.cuda.synchronize()
    meta = dict(step=step, tokens_seen=tokens_seen, config=dataclasses.asdict(cfg))
    name = f"step_{step:07d}"

    def write():
        tmp = f"{OUT}/.{name}"
        os.makedirs(tmp)
        save_file(tensors, f"{tmp}/model.safetensors")
        json.dump(meta, open(f"{tmp}/meta.json", "w"))
        os.replace(tmp, f"{OUT}/{name}")
        pinned.clear()
        torch._C._host_emptyCache()

    if blocking:
        write()
    else:
        saving["thread"] = threading.Thread(target=write)
        saving["thread"].start()


tsa_every, tsa = max(1, round(0.0107 * STEPS)), {}


@torch.no_grad()
def terminal_average(step):
    params = list(model.parameters())
    if tsa.get("shapes") != [p.shape for p in params]:
        tsa.update(shapes=[p.shape for p in params], n=0, thread=None,
                   sum=[torch.zeros(p.shape, dtype=torch.float32) for p in params],
                   stage=[torch.empty(p.shape, dtype=torch.float32, pin_memory=True) for p in params])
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
    if step == STEPS - 1:
        tsa["thread"].join()
        n = tsa["n"]
        emit(step=step, val_raw=evaluate(model), tsa_snapshots=n)
        for p, a in zip(model.parameters(), tsa["sum"]):
            p.copy_((0.5 * p.float() + 0.5 / n * a.to(p.device)).to(p.dtype))
        tsa.clear()
        fp8._steps[0] += 1


tuned = f"{OUT}/tunableop.csv"
inductor_config.triton.force_cudagraphs_warmup = True
tokens_seen, skipped = 0, 0
emit(event="start", step=0, params=sum(p.numel() for p in model.parameters()), active_non_embed=non_embed,
     tokens=STEPS * BATCH, steps=STEPS, accum=accum, flops_per_token=fpt, decay_start=decay_step,
     schedule=dict(batch_tokens=BATCH, tst_frac=BAGS, tst_bag=BAG, grow_at=GROW_AT, decay_frac=DECAY_FRAC,
                   eval_every=EVAL_EVERY, layers=NARROW.layers, grown_layers=WIDE.layers, grown_flops_per_token=grown_fpt))
t0, tok_window, pos_window = time.time(), 0, 0
for step in range(STEPS):
    if step == grow_step:
        grow()
        emit(event="grow", step=step, layers=cfg.layers, params=sum(p.numel() for p in model.parameters()), flops_per_token=fpt)
    if step == tst_step:
        emit(event="tst_end", step=step)
    frac = wsd(step, STEPS, WARMUP, DECAY_FRAC, decay_step)
    if step >= decay_step:
        frac = TSA_FLOOR + (1 - TSA_FLOOR) * frac
    set_lr(opts, frac, 1 + (WIDE_RHO - 1) * min(1.0, (step - grow_step) / WIDE_WARMUP) if step >= grow_step else 1.0)
    muon.param_groups[0]["momentum"] = 0.85 + (MOMENTUM - 0.85) * min(1.0, step / MOMENTUM_WARMUP)
    if step == decay_step:
        emit(event="decay_mix", step=step, mix=DECAY_MIX)
    total, small = torch.zeros((), device="cuda"), SmallGrads(model) if cfg is NARROW else None
    kd_alpha = (KD_ALPHA * min(1.0, (step - tst_step + 1) / max(1, int(0.015 * STEPS)))
                * (frac if step >= decay_step else 1.0) if step >= tst_step else 0.0)
    pairs, got, lam, micro = mults(model), 0, prefix_lam(step), 0
    while got < BATCH:
        x, y, seq, extra = train.batch()
        wgrad_mode(micro, got + len(x) >= BATCH)
        micro += 1
        targets = y
        seq.recompute = seq.max_len > SEQ and cfg is WIDE
        if y.dim() == 1 and (kd_alpha or lam):
            ids, w = soft_targets(y, extra.get("kd_ids"), extra.get("kd_cnt"), kd_alpha, prefix_table, lam)
            targets = dict(ids=ids, weights=w, y=y)
        if "candidates" in extra:
            targets = dict(targets if isinstance(targets, dict) else dict(ids=y, y=y), candidates=extra["candidates"])
        if step >= sample_end:
            targets = dict(targets if isinstance(targets, dict) else dict(ids=y, y=y), fp8=True)
        torch.compiler.cudagraph_mark_step_begin()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(x, seq, targets) * (len(x) / BATCH)
        got += len(x)
        loss.backward()
        if small:
            small.collect()
        for m in moes:
            m.commit()
        total += loss.detach()
    if small:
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
    if (STEPS - 1 - step) % tsa_every == 0 and STEPS - 1 - step < 8 * tsa_every:
        terminal_average(step)
    raw = BATCH * (BAG if step < tst_step else 1)
    tokens_seen += raw
    tok_window += raw
    pos_window += BATCH
    last = step == STEPS - 1
    if step % LOG_EVERY == 0 or last:
        torch.cuda.synchronize()
        dt = time.time() - t0
        loss_v = total.item()
        emit(step=step, loss=loss_v, lr=frac * LR, gnorm=gnorm, tok_s=round(tok_window / dt),
             mfu=round(fpt * pos_window / dt / PEAK_BF16, 3),
             mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1), moe_max_load=round(moe_imbalance.item(), 2),
             tokens_seen=tokens_seen, skipped=skipped)
        if not math.isfinite(loss_v):
            raise SystemExit("non-finite loss")
        t0, tok_window, pos_window = time.time(), 0, 0
    if step % EVAL_EVERY == 0 or last:
        emit(step=step, val=evaluate(model))
    if (step + 1) % SAVE_EVERY == 0:
        save(step + 1, blocking=last)
emit(event="done", step=STEPS, tokens_seen=tokens_seen)
