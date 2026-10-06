#!/usr/bin/env bash
# On the GPU box: train a run in the background, keeping its checkpoints for scoring. The same command starts a run,
# resumes it (with its own saved settings) and extends it (--steps N; a run already in its decay continues from the
# last state before it, the old ending archived in runs/archive/).
#   rental/launch.sh RUN [train.py flags]      e.g. rental/launch.sh chrysalis-2 --rung B     (start)
#                                                   rental/launch.sh chrysalis-2               (resume)
#                                                   rental/launch.sh chrysalis-2 --steps 12000 (extend)
# Checkpoints are scored on the Mac (eval/follow.py RUN, run there): the box only keeps every 1,000-step checkpoint for it
# (rental/keep.sh), so training has the whole GPU. SCORER=box scores them here instead, sharing the card.
# Logs: runs/RUN.out (trainer), runs/RUN-evals.log (keeper or scorer). runs/RUN.DONE appears when both have finished.
set -euo pipefail
cd "$(dirname "$0")/.."
run=$1
shift
flags=${*:+$(printf " %q" "$@")}  # none when resuming (printf alone would pass an empty argument)
if pgrep -f "train.py --out runs/$run( |\$)" > /dev/null; then
  echo "runs/$run is already training" >&2
  exit 1
fi
rm -f "runs/$run.DONE"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # no stranded fragments (after growth, or beside a box scorer)
if [ "${SCORER:-mac}" = box ]; then
  side=".venv/bin/python eval/core.py runs/$run --watch 1000 --max-per-task 500"
else
  side="rental/keep.sh $run 1000"
fi
setsid nohup bash -c "
  $side >> runs/$run-evals.log 2>&1 &
  scorer=\$!
  if .venv/bin/python train.py --out runs/$run$flags >> runs/$run.out 2>&1; then wait \$scorer; else kill \$scorer; fi
  touch runs/$run.DONE" < /dev/null > /dev/null 2>&1 &
echo "runs/$run: training in the background; trainer log runs/$run.out, scores runs/$run-evals.log, runs/$run.DONE when finished"
