#!/usr/bin/env bash
# Screens for Chrysalis 4: each change on its own against Chrysalis 2's recipe (MoME memory, depth growth to 12 layers
# at 50%, LR 0.004), paired with it (same seed and data order), at 384 and 512 wide. One hour of GPU time in all, so
# the arms are run by hand, packed by memory; three fit at once with 8k-token micro-batches.
#   source experiments/screen_c4.sh --functions; job 384 emb    # GPU box, repo root
# Arms (research/11): emb = the input embedding at 10x LR without weight decay (a rare token's row otherwise decays
# ~18x over a run); mome = one memory row per token (65,536, no sharing) at the MoME paper's table LR (0.2);
# decay = the LR decay over the last 50% instead of 25%; wd = weight decay 0.25 instead of 0.1; emb11 = the embedding
# at 0.11 (about sqrt(d) x the base LR); qb = MoE balancing once per step over the whole batch instead of per
# micro-batch; tstc3 / tstfix = token superposition as in Chrysalis 3 (bags skip MoME) / with MoME trained in bags;
# pkg = mome and qb together. MICRO=4096 (environment) halves the micro-batch so a 512-wide pair fits beside a 384 run.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PATH=$PWD/.venv/bin:$PATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=runs/screens-c4
B=262144
declare -A SHAPE=([384]=d=384,d_ff=1024,kv_heads=3 [512]=d=512,d_ff=1408,kv_heads=4)
declare -A STEPS=([384]=204 [512]=492)
declare -A WARM=([384]=10 [512]=25)
declare -A MOME=([384]=16384 [512]=16384)  # Chrysalis 2's screens' memory rows at these widths
MIX="ew_hq=0.25,dclm=0.2,finephrase=0.1,ufw_style=0.1,ufw_qa=0.1,finepdfs=0.1,math=0.07,code=0.08"
DECAY="ew_hq=0.2,dclm=0.1,finephrase=0.1,ufw_style=0.1,ufw_qa=0.05,finepdfs=0.2,math=0.1,code=0.1,nemo_spec=0.05"
mkdir -p $R

job() {  # WIDTH ARM: train one arm and score it, then delete its checkpoint (the logs and core.log stay)
  local w=$1 a=$2 name=$1-$2 rows=${MOME[$1]} set="" args=()
  case $a in
    base) ;;
    emb) args=(--embed-lr 0.04) ;;
    mome) rows=65536 args=(--table-lr 0.2) ;;
    decay) args=(--decay-frac 0.5) ;;
    wd) args=(--wd 0.25) ;;
    emb11) args=(--embed-lr 0.11) ;;
    qb) set=,moe_global_balance=1 ;;
    tstc3) set=,mome_bags=0 args=(--tst-frac 0.3 --tst-bag 8) ;;
    tstfix) args=(--tst-frac 0.3 --tst-bag 8) ;;
    pkg) rows=65536 set=,moe_global_balance=1 args=(--table-lr 0.2) ;;
    *) echo "unknown arm $a"; return 1 ;;
  esac
  if ! grep -qs '"event": "done"' $R/$name/log.jsonl; then
    python train.py --out $R/$name --rung A --set ${SHAPE[$w]},layers=12,engram_rows=0,mome_rows=$rows$set --grow-at 0.5 \
      --steps ${STEPS[$w]} --batch-tokens $B --micro-tokens ${MICRO:-8192} --warmup ${WARM[$w]} --lr 0.004 --mix $MIX \
      --decay-mix $DECAY --save-every ${STEPS[$w]} --keep 1 --eval-every $(( ${STEPS[$w]} / 8 )) --eval-batches 8 \
      "${args[@]}" > $R/$name.out 2>&1 || { echo "FAILED: $name"; tail -5 $R/$name.out; return 1; }
  fi
  grep -qs "^CORE" $R/$name/core.log || python eval/core.py $R/$name --max-per-task 500 > $R/$name/core.log 2>&1
  rm -rf $R/$name/ckpt
}

[ "${1:-}" = --functions ] && return 0
job "$@"
