#!/usr/bin/env bash
# The 15-minute speed run: is Chrysalis ready to scale? Hard cap 15 minutes, verdict included.
#   bash experiments/speedrun15.sh               # GPU box, repo root
#   bash experiments/speedrun15.sh --preflight   # every step at toy length: checks the pipeline, warms compile caches
#
# Chrysalis vs a strong plain transformer at 384x6 and 512x8: same data order, batch and step schedule. Plain gets a
# learning-rate bracket at 384x6 (Chrysalis's 0.008 comes from its own sweep). Validation loss every 1/8 of each run
# gives the learning curves the compute multipliers are read from; the finals are scored on CORE answer loss. Both
# architectures train at once on the one GPU. Report and verdict: experiments/speedrun15_report.py.
set -euo pipefail
source "$(dirname "$0")/speedrun.sh"
R=runs/speedrun15
SIZES=${SIZES:-"384 512"}  # SIZES=640 adds the third size to the same run directory and report
declare -A STEPS=([384]=72 [512]=160 [640]=304)  # 1.8, 1.6, 1.6 tokens per plain non-embedding parameter, 262k a step
declare -A WARM=([384]=6 [512]=12 [640]=24)
PER_TASK=40  # CORE examples per task for answer loss (paired across the two architectures)
T0=$(date +%s)
DEADLINE=$(( T0 + ${TRAIN_SECONDS:-690} ))            # training ends by 11:30
EVAL_END=$(( DEADLINE + ${EVAL_SECONDS:-165} ))       # answer loss by 14:15, report after
if [ "${1:-}" = "--preflight" ]; then
  R=runs/preflight
  STEPS=([384]=8 [512]=8 [640]=8)
  WARM=([384]=1 [512]=1 [640]=1)
  PER_TASK=12  # 10-shot tasks need 11+ examples to draw shots from
  rm -rf $R
fi
mkdir -p $R
# Three processes share the GPU (two trainings and a scoring pass): expandable segments stop each caching allocator
# from stranding memory in fragments, which ran cuBLAS out of memory in the first run.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run() {  # NAME ARCH WIDTH LR: final checkpoint only, validation loss every 1/8 of the run
  train $1 $2 $3 $4 ${STEPS[$3]} --save-every ${STEPS[$3]} --eval-every $(( ${STEPS[$3]} / 8 )) --eval-batches 4
}

answers() {  # CORE answer loss for a finished run, cut at EVAL_END
  grep -qs "^ANSWER_LOSS" $R/$1/core.log && return 0
  local left=$(( EVAL_END - $(date +%s) ))
  if [ $left -lt 20 ]; then echo "no time left to score $1"; return 0; fi
  timeout $left python eval/core.py $R/$1 --max-per-task $PER_TASK --budget 8192 > $R/$1/core.log 2>&1 || echo "answer loss cut: $1"
}

lane_chrysalis() {
  local w
  for w in $SIZES; do
    run $w-chrysalis-lr0.008 chrysalis $w 0.008
    answers $w-chrysalis-lr0.008 &  # scored while the next size trains
  done
  wait
}

lane_plain() {
  local lr w
  if [[ " $SIZES " == *" 384 "* ]]; then
    for lr in 0.008 0.004 0.016; do run 384-plain-lr$lr plain 384 $lr; done
  fi
  lr=$(python experiments/speedrun15_report.py best $R/384-plain-lr)  # the bracket's winner, from this or an earlier run
  for w in $SIZES; do
    [ $w = 384 ] || run $w-plain-lr$lr plain $w $lr
    answers $w-plain-lr$lr &
  done
  wait
}

echo "$(date +%H:%M:%S) start: training until $(date -d @$DEADLINE +%H:%M:%S), verdict by $(date -d @$((EVAL_END + 30)) +%H:%M:%S)"
(lane_chrysalis > $R/lane-chrysalis.log 2>&1) &
(lane_plain > $R/lane-plain.log 2>&1) &
wait
python experiments/speedrun15_report.py $R | tee $R/report.txt
echo "$(date +%H:%M:%S) done in $(( $(date +%s) - T0 ))s"
