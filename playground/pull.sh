#!/usr/bin/env bash
# From the Mac: copy every main run's scored checkpoints (weights + meta, 2.5 GB each for the 635M model), its
# benchmark log and its latest checkpoint's weights from the GPU box into checkpoints/<run>/. Only reads on the box;
# rsync skips what's already here. The playground lists new checkpoints within 30 s.
#   playground/pull.sh PORT USER@HOST      (the parts of Vast's "ssh -p PORT USER@HOST" connect command)
set -euo pipefail
cd "$(dirname "$0")/.."
port=$1
host=$2
for run in $(ssh -p "$port" "$host" 'cd chrysalis/runs && for d in */; do [ -f "$d/log.jsonl" ] && echo "${d%/}"; done'); do
  mkdir -p "checkpoints/$run"
  ssh -p "$port" "$host" "test -d chrysalis/runs/$run/scored" && \
    rsync -a -e "ssh -p $port" "$host:chrysalis/runs/$run/scored/" "checkpoints/$run/"
  rsync -a -e "ssh -p $port" "$host:chrysalis/runs/$run/evals.jsonl" "checkpoints/$run/" 2>/dev/null || true
  latest=$(ssh -p "$port" "$host" "cat chrysalis/runs/$run/ckpt/LATEST 2>/dev/null" || true)
  [ -n "$latest" ] && rsync -a --include=model.safetensors --include=meta.json --exclude='*' \
    -e "ssh -p $port" "$host:chrysalis/runs/$run/ckpt/$latest/" "checkpoints/$run/$latest/"
done
ls -d checkpoints/*/step_*
