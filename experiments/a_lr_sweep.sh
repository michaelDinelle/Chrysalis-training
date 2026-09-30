#!/usr/bin/env bash
# Rung A learning-rate sweep on a short horizon (100M tokens, ~8 min each on the 5090). Run on the box from the repo root.
set -u
for lr in 0.002 0.004 0.008 0.016 0.032; do
  python train.py --rung A --fp8 --compile --tokens 1e8 --warmup 20 --eval-every 100 --lr $lr --out runs/a-lr-$lr
done
