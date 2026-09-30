#!/usr/bin/env bash
# Speed run: is Chrysalis on the right track versus a strong plain transformer, and does its edge hold with size?
# Run on the GPU box from the repo root:  bash experiments/speedrun.sh   (re-runnable: finished runs are skipped)
#
# Both architectures get the same data order, tokenizer, batch, schedule and precision; each gets its own best
# learning rate, bracketed at the smallest size. Three sizes (width 64 x depth, head_dim 128, MHA):
# 384x6, 512x8, 640x10, each trained on ~10 tokens per plain non-embedding parameter. Every main run is WSD, and two
# more decays branch from its stable phase at 1/4 and 1/2 of the budget: a loss-vs-compute curve for 1.25x the cost.
# Smallest size first, so the first read comes early. Report and verdict: experiments/speedrun_report.py.
set -euo pipefail
cd "$(dirname "$0")/.."
R=runs/speedrun
B=262144  # batch tokens
declare -A SHAPE=([384]=d=384,layers=6,d_ff=1024,kv_heads=3 [512]=d=512,layers=8,d_ff=1408,kv_heads=4
                  [640]=d=640,layers=10,d_ff=1728,kv_heads=5)
declare -A STEPS=([384]=408 [512]=984 [640]=1896)  # divisible by 12, so both branch points land exactly
declare -A WARM=([384]=20 [512]=50 [640]=100)
mkdir -p $R

done_() { grep -qs '"event": "done"' $R/$1/log.jsonl; }

train() {  # NAME ARCH WIDTH LR STEPS [more train.py args]
  local name=$1 arch=$2 w=$3 lr=$4 steps=$5
  shift 5
  done_ $name && return 0
  local left=$(( ${DEADLINE:-9999999999} - $(date +%s) ))
  if [ $left -lt 60 ]; then echo "deadline: skipping $name"; return 1; fi
  echo "$(date +%H:%M) $name"
  timeout $left python train.py --out $R/$name --arch $arch --rung A --set ${SHAPE[$w]} --lr $lr --tokens $((steps * B)) \
    --batch-tokens $B --warmup ${WARM[$w]} --save-every $((steps / 4)) --keep 8 --eval-every 1000000 "$@" \
    > $R/$name.out 2>&1 || { echo "FAILED: $name"; tail -30 $R/$name.out; exit 1; }
}

decays() {  # NAME ARCH WIDTH LR: two more decays, branched from the main run's stable phase
  local name=$1 arch=$2 w=$3 lr=$4 s b ck
  for s in $((${STEPS[$w]} / 4)) $((${STEPS[$w]} / 2)); do
    b=$name-at$s ck=step_$(printf %07d $s)
    if ! done_ $b && [ ! -d $R/$b/ckpt ]; then
      mkdir -p $R/$b/ckpt && cp -r $R/$name/ckpt/$ck $R/$b/ckpt/ && echo $ck > $R/$b/ckpt/LATEST
    fi
    train $b $arch $w $lr $((s * 4 / 3))  # --decay-frac 0.25: this run's decay starts exactly at step s
    drop $b
  done
}

core() { grep -qs "^CORE" $R/$1/core.log || python eval/core.py $R/$1 > $R/$1/core.log 2>&1 || echo "CORE failed: $1"; }
drop() { rm -rf $R/$1/ckpt; }  # runs whose logs are all we need
prune() {  # keep only the final weights (for CORE and later use)
  local ck=$R/$1/ckpt last
  [ -f $ck/LATEST ] || return 0
  last=$(cat $ck/LATEST)
  find $ck -mindepth 1 -maxdepth 1 -type d ! -name $last -exec rm -rf {} +
  rm -f $ck/$last/optim.safetensors
}
best() { python experiments/speedrun_report.py best $R/$1; }

main() {
if [ ! -f $R/.smoke_ok ]; then  # every config builds, trains two steps and checkpoints, before hours of runs
  for w in 384 512 640; do
    for arch in plain chrysalis; do
      python train.py --out $R/smoke --arch $arch --rung A --set ${SHAPE[$w]} --tokens 2e6 --batch-tokens 65536 \
        --warmup 1 --max-steps 2 --eval-batches 1 --no-compile > $R/smoke.out 2>&1 \
        || { echo "smoke test failed: $w $arch"; tail -30 $R/smoke.out; exit 1; }
      rm -rf $R/smoke
    done
  done
  touch $R/.smoke_ok
fi

# 1. Smallest size: a learning-rate bracket per architecture (factor 2 apart, extended once if the best is an edge).
declare -A LR
for arch in plain chrysalis; do
  for lr in 0.004 0.008 0.016; do train 384-$arch-lr$lr $arch 384 $lr ${STEPS[384]}; done
  case $(best 384-$arch-lr) in
    0.004) train 384-$arch-lr0.002 $arch 384 0.002 ${STEPS[384]} ;;
    0.016) train 384-$arch-lr0.032 $arch 384 0.032 ${STEPS[384]} ;;
  esac
  LR[$arch]=$(best 384-$arch-lr)
  for lr in 0.002 0.004 0.008 0.016 0.032; do  # the bracket's other runs: keep their logs only
    if [ $lr != ${LR[$arch]} ]; then drop 384-$arch-lr$lr; fi
  done
  decays 384-$arch-lr${LR[$arch]} $arch 384 ${LR[$arch]}
  core 384-$arch-lr${LR[$arch]}
  prune 384-$arch-lr${LR[$arch]}
done

# Controls: seed noise for both architectures, and what FP8 costs the plain model (its MLPs run FP8; Chrysalis's
# experts run bf16 in K6).
for arch in plain chrysalis; do
  train 384-$arch-lr${LR[$arch]}-seed1 $arch 384 ${LR[$arch]} ${STEPS[384]} --seed 1
  core 384-$arch-lr${LR[$arch]}-seed1
  drop 384-$arch-lr${LR[$arch]}-seed1
done
train 384-plain-lr${LR[plain]}-bf16 plain 384 ${LR[plain]} ${STEPS[384]} --no-fp8
drop 384-plain-lr${LR[plain]}-bf16
python experiments/speedrun_report.py $R | tee $R/report-384.txt

# 2-3. The larger sizes, each architecture at its own learning rate.
for w in 512 640; do
  for arch in plain chrysalis; do
    train $w-$arch-lr${LR[$arch]} $arch $w ${LR[$arch]} ${STEPS[$w]}
    decays $w-$arch-lr${LR[$arch]} $arch $w ${LR[$arch]}
    core $w-$arch-lr${LR[$arch]}
    prune $w-$arch-lr${LR[$arch]}
  done
  python experiments/speedrun_report.py $R | tee $R/report-$w.txt
done
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then main; fi  # experiments/speedrun30.sh sources this file for its functions
