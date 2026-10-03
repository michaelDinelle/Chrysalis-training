"""Train one Chrysalis model. Runs on the GPU box.

  python train.py --rung A --out runs/a-chrysalis                         # full stack, 20 tokens/param
  python train.py --rung A --arch plain --out runs/a-plain                # a strong standard transformer
  python train.py --rung C --set moe_experts=0,residual=prenorm --out runs/c-ablation

  python train.py --out runs/a-chrysalis                                  # resume: the run's own settings
  python train.py --out runs/a-chrysalis --steps 12000                    # extend it to 12,000 steps
  python train.py --out runs/a-chrysalis --steps 12000 --keep-decay       # extend, keeping the decay done so far

  python train.py ... --tst-frac 0.3 --tst-bag 6                         # token superposition for the first 30%
  python train.py ... --grow-at 0.5                                       # depth growth: core doubled at 50%
  python train.py --out runs/b-arm --init-from runs/b/ckpt/pre_decay ...  # a new run from another run's state

Resumes automatically from OUT/ckpt/LATEST, with the arguments the run was trained with (flags given now override
only the bookkeeping and the extension's own: --steps/--tokens, --keep-decay, --max-steps, cadences). Extending a run
still in its stable phase moves its decay to the new end. Extending a run that already began its decay archives it as
runs/archive/<name>-<old steps> and continues from the last state before the decay (ckpt/pre_decay), as if the longer
run had been planned; with --keep-decay it instead keeps the decay done so far and stretches the rest of it over the
new steps, the learning rate going on from where it is. Checkpoints (safetensors, async, atomic, last 3 kept) every
--save-every steps, at the end, and on SIGTERM/SIGINT/SIGUSR1 (preemption). Logs JSON lines to OUT/log.jsonl.
On the GPU box, rental/launch.sh runs this in the background with the CORE scorer alongside.
"""
import argparse
import copy
import dataclasses
import gc
import json
import math
import os
import signal
import sys
import time

import torch

from chrysalis.ckpt import Checkpointer, branch, saved_args
from chrysalis.data import Loader, Prefetcher
from chrysalis.model import RUNGS, Model, MoE, compile_blocks, flops_per_token, make_config, matmul_params, to_fp8
from chrysalis.optim import SmallGrads, build, clip_grads, set_lr, wsd

PEAK_BF16 = 209.5e12  # RTX 5090 dense BF16 spec

ap = argparse.ArgumentParser(allow_abbrev=False)  # exact flags: what was given explicitly is known
ap.add_argument("--rung", default="A", choices=list(RUNGS))
ap.add_argument("--out", required=True)
ap.add_argument("--data", default=os.environ.get("CHRYSALIS_DATA", "/root/data"))
ap.add_argument("--mix", default="ew_hq=0.25,dclm=0.2,finephrase=0.1,ufw_style=0.1,ufw_qa=0.1,finepdfs=0.1,math=0.07,code=0.08",
                help="stable-phase data mix (prior: real web 45%%, rephrased 30%%, PDFs/math/code 25%%; research/05, /07)")
ap.add_argument("--decay-mix", default="ew_hq=0.2,dclm=0.1,finephrase=0.1,ufw_style=0.1,ufw_qa=0.05,finepdfs=0.2,math=0.1,code=0.1,nemo_spec=0.05",
                help="mix for the decay phase: up-weights curated PDFs, math, code and knowledge Q&A (Nemotron, Index-1.9B)")
ap.add_argument("--tokens", type=float, default=0, help="training tokens; 0 = 20 x active non-embedding params")
ap.add_argument("--steps", type=int, default=0, help="training steps (instead of --tokens); to extend a run, its new total")
ap.add_argument("--seq-len", type=int, default=4096)
ap.add_argument("--batch-tokens", type=int, default=262144)
ap.add_argument("--micro-tokens", type=int, default=16384)
ap.add_argument("--lr", type=float, default=0.008, help="calibrated at rung A (experiments/a_lr_sweep.sh)")
ap.add_argument("--wd", type=float, default=0.1)
ap.add_argument("--embed-lr", type=float, default=None, help="input embedding's peak LR, no weight decay (default: --lr)")
ap.add_argument("--table-lr", type=float, default=None, help="memory tables' peak LR (default: 5x --lr)")
ap.add_argument("--warmup", type=int, default=100)
ap.add_argument("--keep-decay", action="store_true", help="extending a run in its decay: keep it, stretching the rest of the "
                "decay over the new steps so the learning rate goes on from where it is (default: redo the decay at the "
                "new end from the last state before it)")
ap.add_argument("--rewarm", type=int, default=0, help="on resume, ramp the learning rate up over this many steps: needed "
                "when resuming weights without optimizer state, or a decayed state")
ap.add_argument("--decay-frac", type=float, default=0.25)
ap.add_argument("--clip", type=float, default=0.5)
ap.add_argument("--ema", type=float, default=0.0, help="weight EMA over the decay phase (ablation; at rung A it scored worse than raw)")
ap.add_argument("--arch", default="chrysalis", choices=["chrysalis", "plain", "custom"],
                help="chrysalis: the full stack; plain: a strong standard transformer; custom: Config defaults")
ap.add_argument("--set", default="", help="Config overrides, e.g. moe_experts=0,residual=prenorm,engram_layers=1/3")
ap.add_argument("--no-compile", action="store_true")
ap.add_argument("--no-fp8", action="store_true")
ap.add_argument("--eval-every", type=int, default=250)
ap.add_argument("--eval-batches", type=int, default=8)
ap.add_argument("--save-every", type=int, default=250)
ap.add_argument("--keep", type=int, default=3, help="checkpoints kept")
ap.add_argument("--log-every", type=int, default=10)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps this session (schedule still spans --tokens)")
ap.add_argument("--tst-frac", type=float, default=0.0, help="token superposition (arXiv 2605.06546) for this share of the "
                "steps: each position is the mean embedding of a bag of --tst-bag tokens and predicts the next bag")
ap.add_argument("--tst-bag", type=int, default=6)
ap.add_argument("--grow-at", type=float, default=0.0, help="depth growth (arXiv 2609.19107): train with the core (every layer "
                "group after the first) at half length, then at this share of the steps append a copy of it, weights and "
                "optimizer state. --rung/--set give the final model")
ap.add_argument("--init-from", default="", help="start a new run from this checkpoint directory (weights, optimizer, data "
                "position and step), with this run's own arguments: e.g. a decay-phase variant of another run")
args = ap.parse_args()
given = {a.dest for a in ap._actions for o in a.option_strings for x in sys.argv[1:] if x == o or x.startswith(o + "=")}
saved = saved_args(args.out)
if saved:  # resuming: the run's own settings. Only bookkeeping and the extension's own knobs may change.
    extendable = {"tokens", "steps", "keep_decay", "rewarm", "max_steps", "eval_every", "eval_batches", "save_every", "keep",
                  "log_every", "no_compile", "data", "out"}
    changed = {k: (saved[k], getattr(args, k)) for k in given & saved.keys() - extendable if saved[k] != getattr(args, k)}
    if changed:
        raise SystemExit(f"resume: these arguments differ from the run's (run, now): {changed}. Only {sorted(extendable)} "
                         f"may change.")
    budget = {"tokens", "steps"} & given  # a new budget replaces the old one, however it was given
    for k, v in saved.items():
        if k not in given and k not in {"max_steps", "rewarm", "keep_decay", "out"} and not (budget and k in {"tokens", "steps"}):
            setattr(args, k, v)

torch.manual_seed(args.seed)
torch.backends.cuda.matmul.allow_tf32 = True
os.makedirs(args.out, exist_ok=True)
final_cfg = cfg = make_config(args.rung, args.arch, args.set)
if args.grow_at:  # before growth: the first layer group, then the core at half length
    g, core = cfg.attn_every, cfg.layers - cfg.attn_every
    if core <= 0 or core % (2 * g):
        raise SystemExit(f"--grow-at: the core ({core} layers after the first group) must be a whole even number of "
                         f"{g}-layer groups, so its copy keeps the layer pattern")
    per_block = max(1, cfg.layers // cfg.attnres_blocks)  # AttnRes block size, kept across growth
    cfg = dataclasses.replace(cfg, layers=g + core // 2, attnres_blocks=max(1, (g + core // 2) // per_block))
with torch.device("meta"):  # the token budget follows the final model
    non_embed = matmul_params(Model(final_cfg), blocks_only=True)  # active: routed experts count for their top-k share
steps = args.steps or int(args.tokens or 20 * non_embed) // args.batch_tokens
tokens = steps * args.batch_tokens
rows = args.micro_tokens // args.seq_len
accum = args.batch_tokens // args.micro_tokens
tst_step, grow_step = int(args.tst_frac * steps), int(args.grow_at * steps) if args.grow_at else -1


def make(c):
    """The model at config c with its optimizers (built before to_fp8, which keeps the same Parameters)."""
    m = Model(c).cuda()
    mu, ad = build(m, args.lr, args.wd, embed_lr=args.embed_lr, table_lr=args.table_lr)
    if not args.no_fp8:
        to_fp8(m)
    return m, mu, ad


model, muon, adamw = make(cfg)
opts = (muon, adamw)
fpt = flops_per_token(model, args.seq_len)

parse = lambda m: {k: float(v) for k, v in (kv.split("=") for kv in m.split(",") if kv)}
mix, decay_mix = parse(args.mix), parse(args.decay_mix) or parse(args.mix)
decay_start = steps * (1 - args.decay_frac)  # where the learning rate starts to decay (a float when stretched)
ckpt = Checkpointer(args.out, keep=args.keep)
latest = ckpt.latest()
if not latest and args.init_from:  # a new run from another run's state
    latest = args.init_from
elif not latest and os.path.exists(f"{args.out}/log.jsonl") and os.path.getsize(f"{args.out}/log.jsonl"):
    raise SystemExit(f"{args.out} already has a training log but no checkpoint to resume (a finished or archived run whose "
                     f"checkpoints are elsewhere): start a new run in a new --out, or put its checkpoint back in ckpt/")
if latest:  # how this session continues the run: the same schedule, a longer one, or a longer one from before the decay
    m = json.load(open(os.path.join(latest, "meta.json")))
    old = m.get("steps") or int((saved or {}).get("tokens") or 20 * non_embed) // args.batch_tokens  # the budget so far
    old_start = m.get("decay_start", int(old * (1 - args.decay_frac)))
    if steps < m["step"]:
        raise SystemExit(f"resume: the run is at step {m['step']}, past the {steps} steps asked for")
    if steps == old:  # resume: the run's own schedule, exactly
        decay_start = old_start
    elif m["step"] > old_start and args.keep_decay:  # extend, keeping the decay: stretch the rest of it
        p = (m["step"] - old_start) / (old - old_start)
        if p >= 1:
            raise SystemExit("--keep-decay: this run's decay already ended, at a learning rate of zero, so there is "
                             "nothing left to stretch. Extend without it to redo the decay from the last state before it")
        decay_start = (m["step"] - p * steps) / (1 - p)  # the same point of the decay now: no jump in the learning rate
    elif m["step"] > old_start and not args.rewarm:  # extend a run in its decay: from the last state before it
        if not os.path.isdir(os.path.join(ckpt.root, "pre_decay")):
            raise SystemExit("extend: this run has no ckpt/pre_decay (it predates them), so it can't continue cleanly "
                             "from before its decay. Use --keep-decay to stretch its decay instead, point ckpt/LATEST at "
                             "a scored copy from before the decay and pass --rewarm N, or resume the decayed state with "
                             "--rewarm N (that costs most of the decay's gain)")
        branch(args.out, str(old))
        latest = ckpt.latest()
decay_step = int(decay_start)  # the data mix switches at this step (the learning rate turns down from decay_start)
loader = Loader(args.data, mix, args.seq_len, rows, "train", args.seed, switch=(decay_step * accum, decay_mix),
                bags=(tst_step * accum, args.tst_bag) if tst_step else None)
val = {n: Loader(args.data, {n: 1}, args.seq_len, rows, "val").fixed_batches(args.eval_batches) for n in loader.names}
ema = copy.deepcopy(model) if args.ema else None
start_step, tokens_seen = 0, 0
if latest:  # resume: weights, optimizer moments, loader position, RNG states
    if json.load(open(os.path.join(latest, "meta.json")))["config"]["layers"] != cfg.layers:  # saved after growth
        assert ema is None, "--ema with --grow-at is not supported"
        cfg = final_cfg
        model, muon, adamw = make(cfg)
        opts, fpt = (muon, adamw), flops_per_token(model, args.seq_len)
    meta = ckpt.load(latest, model, muon, adamw, ema)
    if meta.get("fresh_optimizer") and not args.rewarm:
        raise SystemExit("resume: this checkpoint has weights but no optimizer state; pass --rewarm N so the learning "
                         "rate ramps up while the moments rebuild")
    loader.load_state(meta["loader"])
    start_step, tokens_seen = meta["step"], meta["tokens_seen"]
train = Prefetcher(loader)
moes = [m for m in model.modules() if isinstance(m, MoE)]
if not args.no_compile:  # after loading: compiled wrappers prefix parameter names
    compile_blocks(model)
    if ema is not None:
        compile_blocks(ema)
log = open(f"{args.out}/log.jsonl", "a")


def grow():
    """Depth growth: a model at the final depth whose core is the trained core followed by a copy of it (untied), the
    first group kept, every weight, MoE balancing state and optimizer moment copied from its source layer."""
    global cfg, model, muon, adamw, opts, moes, fpt, loss, o, m
    plain = lambda n: n.replace("._orig_mod", "")  # noqa: E731  (compiled blocks prefix their names)
    core = cfg.layers - cfg.attn_every  # before growth

    def source(name):  # the layer a parameter of the grown model copies
        parts = name.split(".")
        if parts[0] == "blocks" and int(parts[1]) >= cfg.attn_every + core:
            parts[1] = str(int(parts[1]) - core)
        return ".".join(parts)

    old = {plain(k): v for k, v in model.state_dict().items()}
    old_p = {plain(n): p for n, p in model.named_parameters()}
    new, mu, ad = make(final_cfg)
    new.load_state_dict({k: old[source(k)] for k in new.state_dict()})
    for n, p in new.named_parameters():
        q = old_p[source(n)]
        for o_old, o_new in ((muon, mu), (adamw, ad)):
            if q in o_old.state:
                o_new.state[p] = {k: v.clone() if torch.is_tensor(v) else v for k, v in o_old.state[q].items()}
    cfg, model, muon, adamw = final_cfg, new, mu, ad  # drops the old model, its optimizers' states and MoE list
    opts, moes, fpt = (muon, adamw), [m for m in model.modules() if isinstance(m, MoE)], flops_per_token(model, args.seq_len)
    # ...and so must the training loop's own names: `o` is the old AdamW (its moments and, through its groups, the old
    # embedding, head and memory tables: 2.5 GB at rung B, kept through the whole first step after growth), the last
    # loss's graph holds every old parameter, `m` the old last MoE.
    loss = o = m = None
    del new, mu, ad, old, old_p, p, q, o_old, o_new
    torch._dynamo.reset()  # compiled graphs hold the old blocks; the grown model compiles anew anyway
    gc.collect()
    torch.cuda.empty_cache()  # only now is the old model's memory free to hand back (the scorer shares the card)
    torch.cuda.reset_peak_memory_stats()  # the log's mem_gb is the grown model's own peak from here
    if not args.no_compile:
        compile_blocks(model)

stop = {"signal": None}
for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
    signal.signal(sig, lambda s, f: stop.update(signal=s))


def emit(**rec):
    rec["time"] = round(time.time(), 2)  # wall clock, for the dashboard (monitor/server.py) and incident timelines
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
                losses.append(m(x, seq, y))
        out[name] = torch.stack(losses).mean().item()
    m.train()
    out["mean"] = sum(out[n] for n in val) / len(val)
    return out


def save(step, blocking=False, pin=None):
    ckpt.save(step, model, muon, adamw, dict(tokens_seen=tokens_seen, loader=train.state(), config=vars(cfg), args=vars(args),
                                             steps=steps, decay_start=decay_start), ema=ema, blocking=blocking, pin=pin)


emit(event="resume" if start_step and not (args.init_from and not saved) else "start", step=start_step, rung=args.rung, arch=args.arch,
     params=sum(p.numel() for p in model.parameters()), active_non_embed=non_embed, tokens=tokens, steps=steps,
     accum=accum, flops_per_token=fpt, decay_start=decay_start, config=vars(cfg), args=vars(args))
t0, tok_window, pos_window, skipped = time.time(), 0, 0, 0
step = start_step
for step in range(start_step, steps):
    if step == grow_step and cfg.layers != final_cfg.layers:
        assert ema is None, "--ema with --grow-at is not supported"
        grow()
        emit(event="grow", step=step, layers=cfg.layers, params=sum(p.numel() for p in model.parameters()), flops_per_token=fpt)
    if step == tst_step and step > 0:  # the loader turns bags off at this step's first batch
        emit(event="tst_end", step=step)
    frac = wsd(step, steps, args.warmup, args.decay_frac, decay_start)
    if args.rewarm and start_step:
        frac *= min(1.0, (step - start_step + 1) / args.rewarm)
    set_lr(opts, frac)
    if step == decay_step:  # the loader switches to the curriculum mix at this step's first batch
        if step > start_step:  # the last state before the decay, kept for good: extending the run branches from it
            save(step, pin="pre_decay")
        emit(event="decay_mix", step=step, mix=decay_mix)
    total, small = torch.zeros((), device="cuda"), SmallGrads(model)
    for _ in range(accum):
        x, y, seq = train.batch()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(x, seq, y) / accum
        loss.backward()
        small.collect()
        for m in moes:
            m.commit()
        total += loss.detach()
    small.release()
    gnorm = clip_grads(model.parameters(), args.clip)  # one host sync per optimizer step
    if math.isfinite(gnorm):
        for o in opts:
            o.step()
    else:  # a non-finite gradient skips the update instead of poisoning the weights
        skipped += 1
        emit(event="skip", step=step, reason="non-finite gradient norm")
    model.zero_grad(set_to_none=True)
    for m in moes:
        m.step_balance()
    moe_imbalance = torch.stack([m.balance() for m in moes] or [torch.ones((), device="cuda")]).max()
    if ema is not None and step >= decay_step:  # the EMA starts from the weights at the start of the decay phase
        with torch.no_grad():
            if step == decay_step:
                torch._foreach_copy_(list(ema.parameters()), list(model.parameters()))
            else:
                torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - args.ema)
    raw = args.batch_tokens * (args.tst_bag if step < tst_step else 1)  # a bag position reads tst_bag tokens
    tokens_seen += raw
    tok_window += raw
    pos_window += args.batch_tokens
    last = step == steps - 1 or bool(args.max_steps and step + 1 - start_step >= args.max_steps)
    if step % args.log_every == 0 or last:
        torch.cuda.synchronize()
        dt = time.time() - t0
        tps = tok_window / dt
        loss_v = total.item()
        emit(step=step, loss=loss_v, lr=frac * args.lr, gnorm=gnorm, tok_s=round(tps),
             mfu=round(fpt * pos_window / dt / PEAK_BF16, 3),
             mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1), moe_max_load=round(moe_imbalance.item(), 2),
             tokens_seen=tokens_seen, skipped=skipped)
        if not math.isfinite(loss_v):
            save(step + 1, blocking=True)
            raise SystemExit("non-finite loss")
        t0, tok_window, pos_window = time.time(), 0, 0
    if step % args.eval_every == 0 or last:
        emit(step=step, val=evaluate(model), **({"val_ema": evaluate(ema)} if ema is not None else {}))
    if stop["signal"] is not None:  # preemption: save synchronously and exit cleanly
        save(step + 1, blocking=True)
        emit(event="preempted", step=step + 1, signal=int(stop["signal"]))
        raise SystemExit(0)
    if last or (step + 1) % args.save_every == 0:
        save(step + 1, blocking=last)
    if last:
        break
ckpt.wait()
train.close()
emit(event="done", step=step + 1, tokens_seen=tokens_seen)
