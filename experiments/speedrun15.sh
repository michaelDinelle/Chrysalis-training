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
declare -A STEPS=([384]=72 [512]=160)  # 1.8 and 1.6 tokens per plain non-embedding parameter, 262k tokens a step
declare -A WARM=([384]=6 [512]=12)
PER_TASK=40  # CORE examples per task for answer loss (paired across the two architectures)
T0=$(date +%s)
DEADLINE=$(( T0 + 690 ))   # training ends by 11:30
EVAL_END=$(( T0 + 855 ))   # answer loss by 14:15, report after
if [ "${1:-}" = "--preflight" ]; then
  R=runs/preflight
  STEPS=([384]=8 [512]=8)
  WARM=([384]=1 [512]=1)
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
  run 384-chrysalis-lr0.008 chrysalis 384 0.008
  answers 384-chrysalis-lr0.008 &  # scored while the 512x8 model trains
  run 512-chrysalis-lr0.008 chrysalis 512 0.008
  answers 512-chrysalis-lr0.008
  wait
}

lane_plain() {
  local lr
  for lr in 0.008 0.004 0.016; do run 384-plain-lr$lr plain 384 $lr; done
  lr=$(python experiments/speedrun15_report.py best $R/384-plain-lr)
  answers 384-plain-lr$lr &
  run 512-plain-lr$lr plain 512 $lr
  answers 512-plain-lr$lr
  wait
}

echo "$(date +%H:%M:%S) start: training until $(date -d @$DEADLINE +%H:%M:%S), verdict by $(date -d @$((T0 + 900)) +%H:%M:%S)"
(lane_chrysalis > $R/lane-chrysalis.log 2>&1) &
(lane_plain > $R/lane-plain.log 2>&1) &
wait
python experiments/speedrun15_report.py $R | tee $R/report.txt
echo "$(date +%H:%M:%S) done in $(( $(date +%s) - T0 ))s"
