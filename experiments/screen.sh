#!/usr/bin/env bash
# Screens for the next Chrysalis (research/10 §5): each lever against the current recipe at 384x6, 512x8 and 640x10,
# compute-matched, paired (same seed and data order as the baseline). Built for wall-clock on one GPU:
# - successive halving: every lever runs at 384x6; only those ahead there run at 512x8, and only those still ahead at
#   640x10 (pre-registered rule: experiments/screen_report.py survivors). A lever must win at all three sizes to pass.
# - the card stays full: 3 runs at once at 384, 2 at 512 and 640 (small models use a fraction of a 5090).
# - ~5 tokens per parameter at 384 and 512, ~2.5 at 640 (the 15-minute speed run's multipliers held at 1.6).
# Re-runnable: finished runs and scores are skipped. Report: python experiments/screen_report.py runs/screens
#   bash experiments/screen.sh            # GPU box, repo root (stage by stage)
#   python experiments/screen.py          # the same jobs, one queue across sizes: faster (see its docstring)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PATH=$PWD/.venv/bin:$PATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=runs/screens
B=262144
declare -A SHAPE=([384]=d=384,d_ff=1024,kv_heads=3 [512]=d=512,d_ff=1408,kv_heads=4 [640]=d=640,d_ff=1728,kv_heads=5)
declare -A LAYERS=([384]=6 [512]=8 [640]=10)
declare -A STEPS=([384]=204 [512]=492 [640]=474)
declare -A WARM=([384]=10 [512]=25 [640]=25)
declare -A SLOTS=([384]=3 [512]=2 [640]=2)       # measured: a 384x6 run holds ~8 GB of the 32
declare -A MICRO=([384]=16384 [512]=16384 [640]=8192)  # 640: smaller micro-batches so two fit
declare -A MOME=([384]=16384 [512]=16384 [640]=32768)  # memory rows: ~20-25% of the experts' parameters
MIX="ew_hq=0.25,dclm=0.2,finephrase=0.1,ufw_style=0.1,ufw_qa=0.1,finepdfs=0.1,math=0.07,code=0.08"
DECAY="ew_hq=0.2,dclm=0.1,finephrase=0.1,ufw_style=0.1,ufw_qa=0.05,finepdfs=0.2,math=0.1,code=0.1,nemo_spec=0.05"
# Screen 1: ~30% of the decay mix from knowledge and reading data (the rest scaled to 70%) ...
KNOW="ew_hq=0.14,dclm=0.07,finephrase=0.07,ufw_style=0.07,ufw_qa=0.035,finepdfs=0.14,math=0.07,code=0.07,nemo_spec=0.035,nemo_fact=0.12,finephrase_table=0.06,finephrase_faq=0.06,finephrase_tutorial=0.06"
# ... and the same share from a pool a quarter the size of what the decay reads, so each fact is seen ~4 times
KNOW_REP="ew_hq=0.14,dclm=0.07,finephrase=0.07,ufw_style=0.07,ufw_qa=0.035,finepdfs=0.14,math=0.07,code=0.07,nemo_spec=0.035,know_rep_W=0.3"
# Screen 2: 20% of the stable phase from reasoning traces (the rest scaled to 80%)
REASON="ew_hq=0.2,dclm=0.16,finephrase=0.08,ufw_style=0.08,ufw_qa=0.08,finepdfs=0.08,math=0.056,code=0.064,reason_math_qwen=0.08,reason_math_oss=0.04,reason_code=0.08"
ALL="base-seed1 base-seed2 tst4 tst8 nitp e64 mome nomem reason fixed12 grow50 grow70 lr0.004 lr0.016 know know-rep"
mkdir -p $R

pool() {  # WIDTH: the knowledge sources' first documents, a quarter of what that size's decay draws from them
  local w=$1 n=$(( ${STEPS[$1]} / 4 * B * 3 / 10 / 4 ))
  python - know_rep_$w $n <<'EOF'
import json, os, sys
import numpy as np
name, n = sys.argv[1], int(sys.argv[2])
root = os.environ.get("CHRYSALIS_DATA", "/root/data") + "/tokens"
if os.path.exists(f"{root}/{name}/meta.json"):
    raise SystemExit
parts = []
for src, share in (("nemo_fact", 0.4), ("finephrase_table", 0.2), ("finephrase_faq", 0.2), ("finephrase_tutorial", 0.2)):
    t = np.memmap(f"{root}/{src}/train_000.bin", dtype=np.uint16, mode="r")
    k = int(np.flatnonzero(np.asarray(t[: int(n * share) + 1]) == 0)[-1])  # whole documents only
    parts.append(np.asarray(t[:k]))
os.makedirs(f"{root}/{name}", exist_ok=True)
pool = np.concatenate(parts)
pool.tofile(f"{root}/{name}/train_000.bin")
os.symlink(f"{root}/nemo_fact/val_000.bin", f"{root}/{name}/val_000.bin")  # unused in scoring: arms are compared on the baseline's sources
json.dump({"val": 0, "train": int(pool.size)}, open(f"{root}/{name}/meta.json", "w"))
EOF
}

job() {  # WIDTH ARM: train one arm (paired with the baseline: same seed and data order) and score it
  local w=$1 a=$2 name=$1-$2 l=${LAYERS[$1]} set="" args=()
  case $a in
    base|base-rerun) ;;  # the rerun: same seed and data order, so the gap to the baseline is the paired noise
    base-seed1) args=(--seed 1) ;;
    base-seed2) args=(--seed 2) ;;
    tst*) args=(--tst-frac 0.3 --tst-bag ${a#tst}) ;;
    nitp) set=,nitp=1.0 ;;
    e64) set=,moe_experts=64 ;;
    mome) set=,engram_rows=0,mome_rows=${MOME[$w]} ;;
    nomem) set=,engram_rows=0 ;;
    reason) args=(--mix $REASON) ;;
    fixed12) l=12 ;;
    grow50) l=12 args=(--grow-at 0.5) ;;
    grow70) l=12 args=(--grow-at 0.7) ;;
    lr*) args=(--lr ${a#lr}) ;;
    know|know-rep)  # decay-phase variants: start from the baseline's state at the decay
      until [ -f $R/$w-base/ckpt/pre_decay/meta.json ] || grep -qs '"event": "done"\|Traceback' $R/$w-base/log.jsonl $R/$w-base.out; do
        sleep 10
      done
      [ -f $R/$w-base/ckpt/pre_decay/meta.json ] || { echo "no baseline state to start $name from"; return 0; }
      if [ $a = know ]; then args=(--decay-mix $KNOW); else pool $w; args=(--decay-mix ${KNOW_REP/_W/_$w}); fi
      args+=(--init-from $R/$w-base/ckpt/pre_decay) ;;
    *) echo "unknown arm $a"; return 0 ;;
  esac
  if ! grep -qs '"event": "done"' $R/$name/log.jsonl; then
    echo "$(date +%H:%M) $name"
    python train.py --out $R/$name --rung A --set ${SHAPE[$w]},layers=$l$set --steps ${STEPS[$w]} --batch-tokens $B \
      --micro-tokens ${MICRO[$w]} \
      --warmup ${WARM[$w]} --lr 0.008 --mix $MIX --decay-mix $DECAY --save-every ${STEPS[$w]} --keep 1 \
      --eval-every $(( ${STEPS[$w]} / 8 )) --eval-batches 8 "${args[@]}" > $R/$name.out 2>&1 \
      || { echo "FAILED: $name"; tail -5 $R/$name.out; rm -rf $R/$name; return 0; }  # a rerun starts it fresh
  fi
  score $name
}

score() {  # CORE (500 per task) of a finished run, then only what later steps need stays on disk: the baseline's
  # pre-decay state (the decay arms start from it) and final weights, and the memory arms' final weights (to zero the
  # memory at inference). Everything else is in the logs and core.log.
  grep -qs "^CORE" $R/$1/core.log || python eval/core.py $R/$1 --max-per-task 500 > $R/$1/core.log 2>&1 \
    || { echo "CORE failed: $1 (checkpoints kept)"; return 0; }
  local ck=$R/$1/ckpt
  case $1 in
    *-base) rm -f $ck/$(cat $ck/LATEST)/optim.safetensors ;;
    *-mome|*-nomem) rm -rf $ck/pre_decay $ck/$(cat $ck/LATEST)/optim.safetensors ;;
    *) rm -rf $ck ;;
  esac
}

stage() {  # WIDTH ARM...: the baseline first (the decay arms branch from it), then the arms, SLOTS[WIDTH] at a time
  local w=$1 a
  shift
  echo "$(date +%H:%M) stage $w: base $*"
  job $w base &
  for a in "$@"; do
    while [ "$(jobs -rp | wc -l)" -ge ${SLOTS[$w]} ]; do wait -n || true; done
    job $w $a &
  done
  wait
  python experiments/screen_report.py $R | tee $R/report-$w.txt
}

[ "${1:-}" = --functions ] && return 0  # sourced by experiments/screen.py for job()
stage 384 $ALL
for w in 512 640; do
  prev=$([ $w = 512 ] && echo 384 || echo 512)
  next=$(python experiments/screen_report.py survivors $R $prev)
  [ -n "$next" ] || { echo "no lever survived $prev"; break; }
  stage $w $next
done
