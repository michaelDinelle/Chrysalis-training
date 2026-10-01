#!/usr/bin/env bash
# On the GPU box: train a run in the background with its CORE scorer alongside. The same command starts a run,
# resumes it (with its own saved settings) and extends it (--steps N; a run already in its decay continues from the
# last state before it, the old ending archived in runs/archive/).
#   rental/launch.sh RUN [train.py flags]      e.g. rental/launch.sh b-chrysalis --rung B     (start)
#                                                   rental/launch.sh b-chrysalis               (resume)
#                                                   rental/launch.sh b-chrysalis --steps 12000 (extend)
# Logs: runs/RUN.out (trainer), runs/RUN-evals.log (scores). runs/RUN.DONE appears when both have finished.
set -euo pipefail
cd "$(dirname "$0")/.."
run=$1
shift
flags=$(printf " %q" "$@")
if pgrep -f "train.py --out runs/$run( |\$)" > /dev/null; then
  echo "runs/$run is already training" >&2
  exit 1
fi
rm -f "runs/$run.DONE"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # the scorer shares the card: no stranded fragments
setsid nohup bash -c "
  .venv/bin/python eval/core.py runs/$run --watch 1000 --max-per-task 500 >> runs/$run-evals.log 2>&1 &
  scorer=\$!
  if .venv/bin/python train.py --out runs/$run$flags >> runs/$run.out 2>&1; then wait \$scorer; else kill \$scorer; fi
  touch runs/$run.DONE" < /dev/null > /dev/null 2>&1 &
echo "runs/$run: training in the background; trainer log runs/$run.out, scores runs/$run-evals.log, runs/$run.DONE when finished"
