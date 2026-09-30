#!/usr/bin/env bash
# Step 2: wait for the LR sweep, take the best LR from it, train the full-length rung A baseline, score CORE.
set -u
while pgrep -f a_lr_sweep.sh >/dev/null; do sleep 30; done
lr=$(python3 experiments/summarize.py runs/a-lr-* | awk 'NR==2 {print $1}' | sed 's/a-lr-//')
echo "best lr from sweep: $lr"
python train.py --rung A --fp8 --compile --lr "$lr" --out runs/a-base
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python eval/core.py runs/a-base/ckpt.pt
