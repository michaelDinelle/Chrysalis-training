"""Train one Chrysalis model. Runs on the GPU box.

  python train.py --rung A --out runs/a-chrysalis                         # full stack, 20 tokens/param
  python train.py --rung A --arch plain --out runs/a-plain                # a strong standard transformer
  python train.py --rung C --set moe_experts=0,residual=prenorm --out runs/c-ablation

  python train.py --out runs/a-chrysalis                                  # resume: the run's own settings
  python train.py --out runs/a-chrysalis --steps 12000                    # extend it to 12,000 steps
  python train.py --out runs/a-chrysalis --steps 12000 --keep-decay       # extend, keeping the decay done so far

  python train.py ... --tst-frac 0.3 --tst-bag 6                         # token superposition for the first 30%
  python train.py ... --grow-at 0.5                                       # depth growth: core doubled at 50%
  python train.py ... --grow-at 0.4 --grow-width                          # width growth inside it: d, FFNs doubled
  python train.py ... --packed --dyck 0.01                                # 1% more steps, on k-Shuffle Dyck, first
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
import dataclasses
import gc
import json
import math
import os
import signal
import sys
import time

import numpy as np
import torch
from torch._inductor import config as inductor_config

from chrysalis.ckpt import Checkpointer, branch, saved_args
from chrysalis.data import Loader, Packed, Prefetcher, load_graft, prefix_tokens
from chrysalis.model import (COPY, RUNGS, Model, MoE, compile_blocks, flops_per_token, make_config, matmul_params, mults,
                             power_iters, pull_backs, soft_targets, to_fp8, tune_gemms, widen, widen_state, width_axes)
from chrysalis.optim import MetaStep, SmallGrads, build, clip_grads, set_lr, wsd, zero_grads

PEAK_BF16 = 209.5e12  # RTX 5090 dense BF16 spec

ap = argparse.ArgumentParser(allow_abbrev=False)  # exact flags: what was given explicitly is known
ap.add_argument("--rung", default="A", choices=list(RUNGS))
ap.add_argument("--out", required=True)
ap.add_argument("--data", default=os.environ.get("CHRYSALIS_DATA", "/root/data"))
ap.add_argument("--mix", default="ew_hq=0.25,dclm=0.2,finephrase=0.1,ufw_style=0.1,ufw_qa=0.1,finepdfs=0.1,math=0.07,code=0.08",
                help="stable-phase data mix (prior: real web 45%%, rephrased 30%%, PDFs/math/code 25%%; research/05, /07)")
ap.add_argument("--bag-mix", default="", help="the bag phase's mix (--packed), when not --mix: prep/selection.py pack's")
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
ap.add_argument("--table-lr", type=float, default=None, help="memory tables' peak LR (default: 5x --lr; grouped MoME "
                "tables: 0.2 at 768 wide, chrysalis/optim.build)")
ap.add_argument("--muon-wd", type=float, default=None, help="Muon's weight decay (default: --wd, which the AdamW group keeps)")
ap.add_argument("--query-lr", type=float, default=None, help="AttnRes pseudo-queries' peak LR, no decay (default: --lr)")
ap.add_argument("--momentum", type=float, default=0.95, help="Muon's momentum")
ap.add_argument("--muon-vs", action="store_true", help="Muon-VS: variance-scaled Nesterov proxy (arXiv 2601.14603)")
ap.add_argument("--lookahead", type=float, default=0.0, help="EMA-Nesterov's gamma for Muon's weights (arXiv 2605.25395; "
                "0 = off; 0.99 for small models)")
ap.add_argument("--meta-step", type=float, default=0.0, help="MetaStep's L2 move of the MLP matrices between a step's "
                "micro-batch halves (Slowrun PR #99: 0.3-0.5); 0 = off; from the end of the bags")
ap.add_argument("--lookahead-beta", type=float, default=0.5, help="the lookahead's beta at peak LR, proportional to the LR "
                "schedule, from the end of the bags")
ap.add_argument("--momentum-warmup", type=int, default=0, help="ramp Muon's momentum from 0.85 to --momentum over this "
                "many steps (nanochat; long memory hurts while the landscape moves fast)")
ap.add_argument("--warmup", type=int, default=100)
ap.add_argument("--keep-decay", action="store_true", help="extending a run in its decay: keep it, stretching the rest of the "
                "decay over the new steps so the learning rate goes on from where it is (default: redo the decay at the "
                "new end from the last state before it)")
ap.add_argument("--rewarm", type=int, default=0, help="on resume, ramp the learning rate up over this many steps: needed "
                "when resuming weights without optimizer state, or a decayed state")
ap.add_argument("--decay-frac", type=float, default=0.25)
ap.add_argument("--clip", type=float, default=0.5)
ap.add_argument("--tsa", action="store_true", help="terminal shrinkage averaging (arXiv 2609.25482): the decay ends at 15%% of "
                "the peak LR, and the final weights are 0.3 x the last iterate + 0.7 x the mean of the last 8 iterates, "
                "1.07%% of the run apart (the last iterate is kept as the raw_final pin)")
ap.add_argument("--arch", default="chrysalis", choices=["chrysalis", "chrysalis6", "plain", "custom"],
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
ap.add_argument("--grow-width", action="store_true", help="width growth inside the depth growth (SPARKLING, arXiv "
                "2602.02472): train at half the hidden width d and half the FFN and expert widths, the heads kept, and "
                "double them at --grow-at, the new entries copies (chrysalis/model.widen) whose optimizer state starts at "
                "zero and whose learning rate re-warms to 1.3x over 250 steps")
ap.add_argument("--init-from", default="", help="start a new run from this checkpoint directory (weights, optimizer, data "
                "position and step), with this run's own arguments: e.g. a decay-phase variant of another run")
# Chrysalis 6's data path (chrysalis/data.py Packed over prep/selection.py's rows) and the losses it carries
ap.add_argument("--packed", action="store_true", help="read prep/selection.py's packed rows ($DATA/c6) instead of windows")
ap.add_argument("--dyck", type=float, default=0.0, help="procedural pre-pretraining (arXiv 2502.19249, 2609.39827): "
                "this share of the steps on prep/selection.py's k-Shuffle Dyck rows before step 0, as steps -N to -1, "
                "warming up as the run does; then fresh optimizer moments and the run's own schedule from its start")
ap.add_argument("--meta-until", type=float, default=0.85, help="rows carry metadata until this share of the steps (MeCo: "
                "a 10-20%% cooldown without it)")
ap.add_argument("--ramp", type=float, default=0.0, help="context ramp (SkyLadder): windows grow from --ramp-start to "
                "--seq-len positions over this share of the steps")
ap.add_argument("--ramp-start", type=int, default=8)
ap.add_argument("--kd", type=int, default=0, help="teacher slots per position in the packed rows' targets; 0 = no KD")
ap.add_argument("--kd-alpha", type=float, default=0.8, help="KD weight after the bags, decayed with the LR (WSD-alpha)")
ap.add_argument("--kd-hard", type=float, default=1.0, help="weight ratio of the positions the teacher is least sure of")
ap.add_argument("--prefix-lambda", type=float, default=0.0, help="weight of the longest byte-prefix token as a second target")
ap.add_argument("--mile", type=float, default=0.0, help="MiLe entropy-weighting exponent (arXiv 2310.19531); 0 = off")
ap.add_argument("--graft", default="", help="Memory Grafting table folder (prep/graft.py); '' = off")
ap.add_argument("--sampled", type=int, default=0, help="sampled-softmax candidates per token-row micro-batch through the "
                "stable phase (2.25x in the bags, doubled over its last 10%%); the full softmax from the decay; 0 = off")
ap.add_argument("--fp8-head", action="store_true", help="the LM head and loss in FP8 from the decay (K1's FP8 path)")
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
if cfg.lift and not (args.packed and args.kd):
    raise SystemExit("lift: its states are the teacher's samples in the packed rows' targets: it needs --packed and --kd")
if cfg.graft != bool(args.graft) or cfg.graft and not args.packed:
    raise SystemExit("graft: the packed loader gathers the donor states, so --set graft=1 goes with --packed --graft PATH")
graft = load_graft(args.graft) if args.graft else None
if args.grow_at:  # before growth: the first layer group, then the core at half length (--grow-width: at half width)
    g, core = cfg.attn_every, cfg.layers - cfg.attn_every
    if core <= 0 or core % (2 * g):
        raise SystemExit(f"--grow-at: the core ({core} layers after the first group) must be a whole even number of "
                         f"{g}-layer groups, so its copy keeps the layer pattern")
    per_block = max(1, cfg.layers // cfg.attnres_blocks)  # AttnRes block size, kept across growth
    cfg = dataclasses.replace(cfg, layers=g + core // 2, attnres_blocks=max(1, (g + core // 2) // per_block),
                              **(dict(d=cfg.d // 2, d_ff=cfg.d_ff // 2) if args.grow_width else {}))
elif args.grow_width:
    raise SystemExit("--grow-width widens the model at the depth growth: it needs --grow-at")
first_cfg = cfg  # the model before growth
WIDE_RHO, WIDE_WARMUP = 1.3, 250  # SPARKLING §4.3: the copies' learning rate re-warms to 1.3x (App. H: 1.25-1.3, <= 250)


def source(name):
    """The tensor of the model before growth that tensor `name` of the grown one starts from: its own, or for a layer of
    the copied core its source layer's; None: it keeps its init (DAR's branches in the copy are new)."""
    parts, core = name.split("."), first_cfg.layers - first_cfg.attn_every
    if parts[0] == "blocks" and int(parts[1]) >= first_cfg.attn_every + core:
        if parts[2] in ("dar1", "dar2"):
            return None
        parts[1] = str(int(parts[1]) - core)
    return ".".join(parts)


with torch.device("meta"):  # the token budget follows the final model
    final = Model(final_cfg)
    non_embed = matmul_params(final, blocks_only=True)  # active: routed experts count for their top-k share
    if args.grow_width:  # each grown parameter's widened axes (width_axes checks that every width exactly doubles)
        narrow = {k: v.shape for k, v in Model(first_cfg).state_dict().items()}
        widened = {n: [(a, b) for a, b, _ in width_axes(n, narrow[source(n)], p.shape, final_cfg)]
                   for n, p in final.named_parameters() if source(n) is not None}
steps = args.steps or int(args.tokens or 20 * non_embed) // args.batch_tokens
tokens = steps * args.batch_tokens
rows = args.micro_tokens // args.seq_len
accum = args.batch_tokens // args.micro_tokens
tst_step, grow_step = int(args.tst_frac * steps), int(args.grow_at * steps) if args.grow_at else -1
dyck_steps = int(args.dyck * steps)  # the Dyck phase: steps -dyck_steps to -1, before the run's own step 0
if dyck_steps and not args.packed:
    raise SystemExit("--dyck reads prep/selection.py's rows: it needs --packed")


def make(c):
    """The model at config c with its optimizers (built before to_fp8, which keeps the same Parameters)."""
    m = Model(c).cuda()
    if c.mome_group > 1:  # MoME's token groups (prep/mome_rows.py, beside the tokenizer); a resumed run loads its own
        d = c.tokenizer if os.path.isdir(c.tokenizer) else os.path.dirname(c.tokenizer)
        rows = torch.from_numpy(np.load(os.path.join(d, "mome_rows.npy")).astype(np.int64))
        for mome in m.momes:
            mome.row_of.copy_(rows)
    if c.graft:  # the validation batches' lookups (Model.graft_lookup) read the loader's tables
        m.graft_dir = args.graft
    if args.grow_width and c is final_cfg:  # the grown model: the entries width growth adds, at their own learning rate
        for n, p in m.named_parameters():  # (chrysalis/optim.set_lr)
            if widened.get(n):
                p.widened = widened[n]
    mu, ad = build(m, args.lr, args.wd, embed_lr=args.embed_lr, table_lr=args.table_lr, muon_wd=args.muon_wd,
                   query_lr=args.query_lr, momentum=args.momentum, muon_vs=args.muon_vs, lookahead=args.lookahead)
    if not args.no_fp8:
        to_fp8(m)
    return m, mu, ad


model, muon, adamw = make(cfg)
opts = (muon, adamw)
fpt = flops_per_token(model, args.seq_len)

parse = lambda m: {k: float(v) for k, v in (kv.split("=") for kv in m.split(",") if kv)}
mix, decay_mix = parse(args.mix), parse(args.decay_mix) or parse(args.mix)
bag_mix = parse(args.bag_mix) or mix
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
if args.packed:  # rows from prep/selection.py: bags, then token rows, then the decay's with metadata, then without
    phases = ([(0, "bag", bag_mix)] if tst_step else []) + [(tst_step * accum, "tok", mix), (decay_step * accum, "decay_meta",
              decay_mix), (max(decay_step, int(args.meta_until * steps)) * accum, "decay", decay_mix)]
    if dyck_steps:  # procedural pre-pretraining's rows before them, in the batches before 0
        phases.insert(0, (-dyck_steps * accum, "dyck", {"dyck": 1.0}))
    ramp_steps = args.ramp * steps
    window = (lambda b: None if not 0 <= b / accum < ramp_steps else int(  # whole rows in the Dyck phase (b < 0)
        args.ramp_start + (args.seq_len - args.ramp_start) * b / accum / ramp_steps)) if args.ramp else None
    prefix_table = prefix_tokens(cfg.tokenizer) if args.prefix_lambda else None

    def sampled(b):  # the sampled-softmax candidate count for batch b (0: the full softmax, in the Dyck phase too)
        s = b // accum
        if not args.sampled or not 0 <= s < decay_step:
            return 0
        return int(args.sampled * (2.25 if s < tst_step else 1) * (2 if s >= 0.9 * decay_step else 1))

    loader = Packed(args.data, phases, args.seq_len, rows, args.seed, bag=args.tst_bag, window=window, kd=args.kd, graft=graft,
                    sampled=sampled if args.sampled else None, prefix=None if prefix_table is None else prefix_table.numpy(),
                    vocab=cfg.vocab, copy=COPY if cfg.cplm else None)
    prefix_table = None if prefix_table is None else prefix_table.cuda()
else:
    loader = Loader(args.data, mix, args.seq_len, rows, "train", args.seed, switch=(decay_step * accum, decay_mix),
                    bags=(tst_step * accum, args.tst_bag) if tst_step else None)
val = {n: Loader(args.data, {n: 1}, args.seq_len, rows, "val").fixed_batches(args.eval_batches) for n in loader.names
       if n != "dyck"}
start_step, tokens_seen = -dyck_steps, 0
if latest:  # resume: weights, optimizer moments, loader position, RNG states
    if json.load(open(os.path.join(latest, "meta.json")))["config"]["layers"] != cfg.layers:  # saved after growth
        cfg = final_cfg
        model, muon, adamw = make(cfg)
        opts, fpt = (muon, adamw), flops_per_token(model, args.seq_len)
    meta = ckpt.load(latest, model, muon, adamw)
    if meta.get("fresh_optimizer") and not args.rewarm:
        raise SystemExit("resume: this checkpoint has weights but no optimizer state; pass --rewarm N so the learning "
                         "rate ramps up while the moments rebuild")
    loader.load_state(meta["loader"])
    start_step, tokens_seen = meta["step"], meta["tokens_seen"]
train = Prefetcher(loader)
moes = [m for m in model.modules() if isinstance(m, MoE)]


def meta_params():
    """MetaStep's MLP matrices: every expert's and the dense MLPs' (their gradients accumulate in .grad; SmallGrads holds
    the small ones'). Called per step: depth growth replaces the model."""
    out = []
    for name, p in model.named_parameters():
        if name.endswith(("w_gu", "w_down")) or (".mlp." in name and ".shared." not in name and name.endswith(
                ("up.weight", "down.weight", "gate.weight")) and p.numel() >= 2**20):
            out.append(p)
    return out
if not args.no_compile:  # after loading: compiled wrappers prefix parameter names. As CUDA graphs: the host's work
    compile_blocks(model, tune=False, graphs=True)  # per micro-batch halves. GEMM tuning starts after the first step
log = open(f"{args.out}/log.jsonl", "a")


def grow():
    """Depth growth: a model at the final depth whose core is the trained core followed by a copy of it (untied), the
    first group kept, every weight, MoE balancing state and optimizer moment copied from its source layer. DAR's
    branches in the copy are new, at their init. With --grow-width, every widened tensor through chrysalis/model.widen:
    weights as RMS-preserving copies, optimizer moments kept for the old entries and zero for the copies. The narrow
    model, its optimizers' states and its CUDA graphs leave the card first, their tensors waiting on the host: beside
    the grown model they overflowed the 5090's 32 GB at Chrysalis 6's growth (step 2,360)."""
    global cfg, model, muon, adamw, opts, moes, fpt, loss, o, m, pairs, meta
    plain = lambda n: n.replace("._orig_mod", "")  # noqa: E731  (compiled blocks prefix their names)
    host = lambda st: {k: v.cpu() if torch.is_tensor(v) else v for k, v in st.items()}  # noqa: E731
    old = host({plain(k): v for k, v in model.state_dict().items()})
    shapes = {plain(n): p.shape for n, p in model.named_parameters()}
    states = {plain(n): [host(o_old.state[p]) if p in o_old.state else None for o_old in (muon, adamw)]
              for n, p in model.named_parameters()}
    # Every name holding the old model goes, the training loop's too: `o` is the old AdamW (its moments and, through its
    # groups, the old embedding, head and memory tables), the last loss's graph holds every old parameter, `m` the old
    # last MoE, `pairs` and `meta` old weights and Mults.
    model = muon = adamw = opts = moes = loss = o = m = pairs = meta = None
    torch._dynamo.reset()  # compiled graphs and their CUDA graph pools hold the old blocks; the grown model compiles anew
    gc.collect()
    torch.cuda.empty_cache()
    new, mu, ad = make(final_cfg)
    with torch.no_grad():
        for k, v in new.state_dict().items():  # one widened tensor at a time
            if source(k) is not None:
                v.copy_(widen(k, old[source(k)].to(v.device), v.shape, final_cfg))
    for n, p in new.named_parameters():
        if source(n) is None:
            continue
        for st, o_new in zip(states[source(n)], (mu, ad)):
            if st is not None:  # every optimizer state tensor lives beside its parameter
                st = {k: v.to(p.device) if torch.is_tensor(v) else v for k, v in st.items()}
                o_new.state[p] = widen_state(st, n, shapes[source(n)], p.shape, final_cfg)
    cfg, model, muon, adamw = final_cfg, new, mu, ad
    opts, moes, fpt = (muon, adamw), [m for m in model.modules() if isinstance(m, MoE)], flops_per_token(model, args.seq_len)
    del new, mu, ad, old, shapes, states, st, p
    gc.collect()
    torch.cuda.empty_cache()  # the transition's temporaries back to the driver (a box scorer shares the card)
    torch.cuda.reset_peak_memory_stats()  # the log's mem_gb is the grown model's own peak from here
    if not args.no_compile:
        compile_blocks(model, tune=False, graphs=True)  # tuning stays on from the first step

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
            # the pass's own Seq: a forward files its tensors there (GDN's values, Memory Grafting's states, ...), which
            # the fixed batches kept on the GPU from one evaluation to the next (8 GB over Chrysalis 6's 152 grown)
            seq = dataclasses.replace(seq, plans={})
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if m.lift is not None:  # LIFT: refined once, as it scores (Model.refine)
                    torch.compiler.cudagraph_mark_step_begin()
                    m.refine(x, seq)
                torch.compiler.cudagraph_mark_step_begin()  # a new pass: the last one's graph outputs may be reused
                losses.append(m(x, seq, y))
        out[name] = torch.stack(losses).mean().item()
    m.train()
    out["mean"] = sum(out[n] for n in val) / len(val)
    return out


def save(step, blocking=False, pin=None, weights_only=False):
    ckpt.save(step, model, muon, adamw, dict(tokens_seen=tokens_seen, loader=train.state(), config=vars(cfg), args=vars(args),
                                             steps=steps, decay_start=decay_start), blocking=blocking, pin=pin,
              weights_only=weights_only)


TSA_FLOOR, tsa_every, tsa_sum = 0.15, max(1, round(0.0107 * steps)), None


@torch.no_grad()
def terminal_average(step, n):
    """Terminal shrinkage averaging (arXiv 2609.25482, at its d22 settings): adds the weights to a host fp32 sum at each
    of the run's last 8 snapshot steps; at the last step, keeps the raw iterate as the raw_final pin and sets the weights
    to 0.3 x it + 0.7 x the snapshots' mean (after a resume or a depth growth inside the window, of those taken since).
    The sum lives in a disk-backed file (RUN/tsa_sum.f32, deleted at the end), the raw iterate's pin keeps the weights
    only (it is for scoring), and the sum goes before the final save: the box has 30 GB of RAM, and a checkpoint's
    staging takes 13. Returns the count."""
    global tsa_sum
    from kernels import fp8
    params = list(model.parameters())
    if tsa_sum is None or [a.shape for a in tsa_sum] != [p.shape for p in params]:  # the first, or the model grew since
        # on disk: page cache the kernel can reclaim, not 7 GB of the process's own memory
        flat = np.memmap(f"{args.out}/tsa_sum.f32", dtype=np.float32, mode="w+", shape=(sum(p.numel() for p in params),))
        at = np.cumsum([0] + [p.numel() for p in params])
        tsa_sum, n = [torch.from_numpy(flat[a:b]).view(p.shape) for a, b, p in zip(at, at[1:], params)], 0
    for a, p in zip(tsa_sum, params):  # one weight at a time
        (a.copy_ if n == 0 else a.add_)(p.detach().float().cpu())
    n += 1
    if step == steps - 1:
        save(step + 1, blocking=True, pin="raw_final", weights_only=True)  # to score, beside the averaged weights
        emit(step=step, val_raw=evaluate(model), tsa_snapshots=n)
        for p, a in zip(model.parameters(), tsa_sum):
            p.copy_((0.3 * p.float() + 0.7 / n * a.to(p.device)).to(p.dtype))
        tsa_sum = None  # gone before the final save stages weights and moments
        os.remove(f"{args.out}/tsa_sum.f32")
        power_iters(mults(model))  # the PC layer's vectors, for the averaged weights
        fp8._steps[0] += 1  # weight caches keyed on the optimizer-step count rebuild from the averaged weights
    return n


tune, tuned = not args.no_compile and os.environ.get("CHRYSALIS_TUNE_GEMMS", "1") == "1", f"{args.out}/tunableop.csv"
if tune and os.path.exists(tuned):  # a resume: the run's own choices from its first step on, as it had them (bitwise)
    tune_gemms(tuned)
# CUDA graphs record their GEMMs' algorithms, and TunableOp tunes nothing while a graph records: a fresh run's graphs
# record from the step after the first with tuning on, whose unrecorded runs of the compiled parts (as without graphs)
# tuned their GEMMs
inductor_config.triton.force_cudagraphs_warmup = tune and not torch.cuda.tunable.is_enabled()
emit(event="resume" if latest and not (args.init_from and not saved) else "start", step=start_step, rung=args.rung, arch=args.arch,
     params=sum(p.numel() for p in model.parameters()), active_non_embed=non_embed, tokens=tokens, steps=steps,
     accum=accum, flops_per_token=fpt, decay_start=decay_start, config=vars(cfg), args=vars(args))
t0, tok_window, pos_window, skipped, tsa_n = time.time(), 0, 0, 0, 0
step = start_step
if not latest:  # the PC layer's power iteration once before the first step (a checkpoint carries its vectors)
    power_iters(mults(model))
for step in range(start_step, steps):
    if step == 0 and dyck_steps:  # the Dyck phase is over: fresh optimizer moments, the run's schedule from its start
        for o in opts:
            o.state.clear()
        emit(event="dyck_end", step=step)
    if step == grow_step and cfg.layers != final_cfg.layers:
        grow()
        emit(event="grow", step=step, layers=cfg.layers, params=sum(p.numel() for p in model.parameters()), flops_per_token=fpt)
    if step == tst_step and step > 0:  # the loader turns bags off at this step's first batch
        emit(event="tst_end", step=step)
    t = step + dyck_steps if step < 0 else step  # the step within its phase: the Dyck phase warms up as the run does
    frac = wsd(t, steps, args.warmup, args.decay_frac, decay_start)
    if args.tsa and step >= decay_start:  # the decay ends at TSA's floor, not at zero
        frac = TSA_FLOOR + (1 - TSA_FLOOR) * frac
    if args.rewarm and start_step:
        frac *= min(1.0, (step - start_step + 1) / args.rewarm)
    set_lr(opts, frac, 1 + (WIDE_RHO - 1) * min(1.0, (step - grow_step) / WIDE_WARMUP)
           if args.grow_width and step >= grow_step else 1.0)
    if args.lookahead:  # beta proportional to the LR from the end of the bags (0 before), this step's and the next's
        la_beta = lambda s: args.lookahead_beta * wsd(s, steps, args.warmup, args.decay_frac, decay_start) if s >= tst_step else 0.0  # noqa: E731
        muon.param_groups[0].update(la_beta=la_beta(step), la_beta_next=la_beta(step + 1) if step + 1 < steps else 0.0)
    if args.momentum_warmup:
        muon.param_groups[0]["momentum"] = 0.85 + (args.momentum - 0.85) * min(1.0, t / args.momentum_warmup)
    if step == decay_step:  # the loader switches to the curriculum mix at this step's first batch
        if step > start_step:  # the last state before the decay, kept for good: extending the run branches from it
            save(step, pin="pre_decay")
        emit(event="decay_mix", step=step, mix=decay_mix)
    total, small = torch.zeros((), device="cuda"), SmallGrads(model)
    # KD's weight: none during the bags, ramped up over 1.5% of the steps after them, then down with the LR in the decay
    kd_alpha = (args.kd_alpha * min(1.0, (step - tst_step + 1) / max(1, int(0.015 * steps)))
                * (frac if step >= decay_start else 1.0) if args.kd and step >= tst_step else 0.0)
    pairs = mults(model)  # (weight, Mult): learnable multipliers and the PC layer
    meta = MetaStep(meta_params(), args.meta_step, pairs, moes) if args.meta_step and step >= tst_step else None
    for micro in range(accum):
        if meta is not None and micro == accum // 2:
            meta.shift()  # the second half's gradients at the first half's lookahead (MetaStep)
        x, y, seq, *extra = train.batch()
        extra, targets = (extra[0] if extra else {}), y
        if args.packed and y.dim() == 1 and step >= 0 and (kd_alpha or args.prefix_lambda or args.mile):  # Dyck: plain
            ids, w, rw = soft_targets(y, extra.get("kd_ids"), extra.get("kd_cnt"), kd_alpha, prefix_table,
                                      args.prefix_lambda, args.kd_hard)
            targets = dict(ids=ids, weights=w, rows=rw, gamma=args.mile, gamma_norm=True, y=y)
        if "candidates" in extra:  # the sampled-softmax head (bags too)
            targets = dict(targets if isinstance(targets, dict) else dict(ids=y, y=y), candidates=extra["candidates"])
        if args.fp8_head and step >= decay_step:  # the decay's full softmax in FP8 (the stable phase samples instead)
            targets = dict(targets if isinstance(targets, dict) else dict(ids=y, y=y), fp8=True)
        if cfg.cplm and step < 0:  # CPLM's mixture is on from the end of the bags, so not in the Dyck phase before them
            targets = dict(targets if isinstance(targets, dict) else dict(ids=y, y=y), mixture=False)
        seq.graft = (extra["graft"], extra["graft_hit"]) if "graft" in extra else None
        if cfg.lift and "kd_ids" in extra:  # LIFT's states: the teacher's samples, fed back one position later
            seq.lift = (extra["kd_ids"], extra["kd_cnt"])
        torch.compiler.cudagraph_mark_step_begin()  # a new micro-batch: the last one's graph outputs may be reused
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(x, seq, targets) / accum
        loss.backward()
        small.collect()
        for m in moes:
            m.commit()
        total += loss.detach()
    small.release()
    pull_backs(pairs)  # each such matrix's ∂L/∂W_eff to W, r and c, before clipping (MetaStep's moved PC ones: per half)
    if meta is not None:
        meta.restore()
    unclipped = {id(p) for _, mult in pairs for p in mult.parameters()}  # the multipliers stay out of the norm (TII §4.3)
    gnorm = clip_grads([p for p in model.parameters() if id(p) not in unclipped], args.clip)  # one host sync per step
    if math.isfinite(gnorm):
        for o in opts:
            o.step()
    else:  # a non-finite gradient skips the update instead of poisoning the weights
        skipped += 1
        emit(event="skip", step=step, reason="non-finite gradient norm")
    zero_grads(model)  # the gradients CUDA graphs add into stay where they are
    power_iters(pairs)  # the PC layer's power iteration, after each step
    if tune and step == start_step and not torch.cuda.tunable.is_enabled():
        tune_gemms(tuned)  # only now: on zero-initialized weights its bitwise check is vacuous
    elif step > start_step:  # a step with tuning on has run every compiled part: from here the graphs record
        inductor_config.triton.force_cudagraphs_warmup = False
    for m in moes:
        m.step_balance()
    moe_imbalance = torch.stack([m.balance() for m in moes] or [torch.ones((), device="cuda")]).max()
    if args.tsa and (steps - 1 - step) % tsa_every == 0 and steps - 1 - step < 8 * tsa_every:
        tsa_n = terminal_average(step, tsa_n)
    raw = args.batch_tokens * (args.tst_bag if 0 <= step < tst_step else 1)  # a bag position reads tst_bag tokens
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
        emit(step=step, val=evaluate(model))
    if stop["signal"] is not None:  # preemption: save synchronously and exit cleanly
        save(step + 1, blocking=True)
        emit(event="preempted", step=step + 1, signal=int(stop["signal"]))
        raise SystemExit(0)
    if last or (step >= 0 and (step + 1) % args.save_every == 0):  # the Dyck phase saves only on stopping
        save(step + 1, blocking=last)
    if last:
        break
ckpt.wait()
train.close()
emit(event="done", step=step + 1, tokens_seen=tokens_seen)
