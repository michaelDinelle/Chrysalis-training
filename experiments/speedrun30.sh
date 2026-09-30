#!/usr/bin/env bash
# The 30-minute speed run: is Chrysalis on track versus a strong plain transformer? Hard cap: 30 minutes, verdict
# included. Run on the GPU box from the repo root:  bash experiments/speedrun30.sh
#
# Two sizes (384x6, 512x8) at ~3 tokens per plain non-embedding parameter, same data order, batch and schedule for
# both. Plain gets a learning-rate bracket at 384x6 (Chrysalis's 0.008 came from its own sweep). Each main run gets two
# short decays branched at 1/4 and 1/2: a loss-vs-compute curve per model. The two architectures train at the same
# time on the one GPU, so compiles and idle gaps overlap. Runs still going at the deadline are cut; the report uses
# whatever finished. The full 3-size design with CORE is experiments/speedrun.sh.
set -euo pipefail
source "$(dirname "$0")/speedrun.sh"
R=runs/speedrun30
declare -A STEPS=([384]=144 [512]=252)  # divisible by 12, so both branch points land exactly
declare -A WARM=([384]=8 [512]=12)
DEADLINE=$(( $(date +%s) + 28 * 60 ))  # leaves ~2 minutes for the report inside the 30
mkdir -p $R
touch $R/.concurrent

lane_chrysalis() {
  for w in 384 512; do
    train $w-chrysalis-lr0.008 chrysalis $w 0.008 ${STEPS[$w]}
    decays $w-chrysalis-lr0.008 chrysalis $w 0.008
    prune $w-chrysalis-lr0.008
  done
}

lane_plain() {
  local lr
  for lr in 0.008 0.004 0.016; do train 384-plain-lr$lr plain 384 $lr ${STEPS[384]}; done
  lr=$(best 384-plain-lr)
  decays 384-plain-lr$lr plain 384 $lr
  train 512-plain-lr$lr plain 512 $lr ${STEPS[512]}
  decays 512-plain-lr$lr plain 512 $lr
}

echo "$(date +%H:%M) start (deadline $(date -d @$DEADLINE +%H:%M))"
(lane_chrysalis > $R/lane-chrysalis.log 2>&1) &
(lane_plain > $R/lane-plain.log 2>&1) &
wait
python experiments/speedrun_report.py $R | tee $R/report.txt
echo "$(date +%H:%M) done"
