#!/usr/bin/env bash
# On the GPU box, beside a training run whose checkpoints are scored on the Mac (eval/follow.py): keeps every checkpoint
# at a multiple of EVERY steps, and the run's last one, in runs/RUN/scored/ (hard links to its weights and meta.json),
# so the trainer's rotation of ckpt/ never deletes one before the Mac has copied it. Uses no GPU.
#   rental/keep.sh RUN [EVERY]      (rental/launch.sh starts it)
set -uo pipefail
cd "$(dirname "$0")/.."
run=runs/$1 every=${2:-1000}
dones() { local n; n=$(grep -c '"event": "done"' "$run/log.jsonl" 2>/dev/null); echo "${n:-0}"; }  # 0 before the log exists
before=$(dones)  # a resumed run's log already holds the earlier session's "done"
keep() {  # hard-link a checkpoint's weights into scored/ (a link survives the trainer deleting ckpt/step_N)
  mkdir -p "$run/scored/$(basename "$1")"
  for f in model.safetensors meta.json; do
    [ -e "$run/scored/$(basename "$1")/$f" ] || ln "$1/$f" "$run/scored/$(basename "$1")/$f" 2>/dev/null
  done
}
while true; do
  done=$(( $(dones) > before ))
  for d in "$run"/ckpt/step_*; do
    [ -f "$d/meta.json" ] || continue
    [[ ${d##*_} == -* ]] && continue  # before step 0: the Dyck phase (train.py --dyck), never scored
    step=$((10#${d##*_}))
    (( step % every == 0 )) && keep "$d"
  done
  if (( done )); then  # the last checkpoint, whatever its step
    last=$(ls -d "$run"/ckpt/step_* 2>/dev/null | sort | tail -1)
    [ -n "$last" ] && keep "$last"
    exit 0
  fi
  sleep 30
done
