#!/usr/bin/env bash
# Equal GPU time at 512x8: each model gets ~600 s of solo 5090 time at its own best measured speed
# (plain 380.7k tok/s with 32k micro-batches, Chrysalis 239.2k tok/s with 16k), trained concurrently.
cd "$(dirname "$0")/.." && . .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
out=runs/isotime; mkdir -p $out; rm -f $out/DONE
common="--rung A --lr 0.008 --batch-tokens 262144 --eval-batches 4"
python train.py --out $out/plain --arch plain --set kv_heads=4 $common --tokens $((872*262144)) --micro-tokens 32768 \
  --warmup 44 --save-every 872 --eval-every 109 > $out/plain.out 2>&1 &
python train.py --out $out/chrysalis --arch chrysalis --set kv_heads=4 $common --tokens $((544*262144)) --micro-tokens 16384 \
  --warmup 27 --save-every 544 --eval-every 68 > $out/chrysalis.out 2>&1 &
wait
for a in plain chrysalis; do
  python eval/core.py $out/$a --max-per-task 100 --budget 8192 > $out/$a/core.log 2>&1 &
done
wait
touch $out/DONE
