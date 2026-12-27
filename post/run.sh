#!/usr/bin/env bash
# Explicit stages only. No setup, build, server or evaluation command chains to training.
set -euo pipefail
cd "$(dirname "$0")"/..
usage() { echo 'usage: bash post/run.sh sft|rl|dev|bench|check PARENT_ID RECIPE' >&2; exit 2; }
[[ $# == 3 && -t 0 && -t 1 ]] || usage
stage=$1 parent=$2 recipe=$3
case "$stage/$recipe" in
    sft/broad|sft/concise|sft/practice|rl/loo8|dev/greedy|bench/frozen|check/parity) ;;
    *) usage ;;
esac
[[ $parent =~ ^[0-9]{8}T[0-9]{6}Z-[a-f0-9]{6}$ ]] || usage
base="$PWD/runs/$parent"
[[ -d "$base" && ! -L "$base" && -x .cache/app/tune ]]
if [[ -f "$base/at-3600/model" ]]; then
    checkpoint="$base/at-3600"
    for at in 300 900 1800 3600; do
        test -s "$base/at-$at/scores"
        test -s "$base/at-$at/eval.seconds"
    done
    grep -Eq '^ENGINE=v3$' "$base/source/recipe.env"
    at=3600
else
    checkpoint="$base/final"
    test -s "$base/log.jsonl"
    tail -1 "$base/log.jsonl" | grep -Fq '"finished":true'
    at=
fi
[[ -f "$checkpoint/model" && ! -L "$checkpoint" && ! -L "$checkpoint/model" ]]
if [[ $stage == bench ]]; then
    test -n "$at" && usage
    echo "Frozen comparison. No additional training or checkpoint selection from these scores."
fi
rate=$(./lab rate)
[[ -n $rate ]]
id="$(date -u +%Y%m%dT%H%M%SZ)-$(od -An -N3 -tx1 /dev/urandom | tr -d ' ')"
out="$PWD/runs/$id"
mkdir -m700 "$out"
mkdir -p "$out/source/lib"
cp -R post control prep main.blood package.blood Makefile "$out/source/"
# Preserve the selected parent's kernels, including experimental layers.
# Older native releases predate the tuning ABI and use its compatible reader.
engine=$PWD
if [[ -s $base/source/native/post.cuh ]]; then engine=$base/source; fi
cp -R "$engine/native" "$out/source/"
cp "$engine/lib/libchcuda.so" "$out/source/lib/"
cp "$base/source/recipe.env" "$out/source/"
if [[ -s $base/source/identity ]];then
    cp "$base/source/identity" "$out/source/"
else
    sed -n 's/^RECIPE=//p' "$base/source/recipe.env" >"$out/source/identity"
fi
cp .cache/app/tune "$out/source/"
printf 'Stage %s  run %s  parent %s\n' "$stage" "$id" "$parent"
printf '%s\n' "$rate" >"$out/usd_h"
env_args=(CH_SECONDS=3600 CH_ROWS=8 CH_FP4=0 CH_CLIP=1 CH_OUT="$out" CH_GRAPH=1)
if [[ $stage == rl || $stage == sft ]]; then
    env_args+=(CH_RESUME="$checkpoint")
else
    env_args+=(CH_RESUME="$base")
    if [[ -n $at ]]; then env_args+=(CH_AT="$at");fi
fi
exec env -i PATH=/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin LC_ALL=C.UTF-8 \
    HOME="$HOME" LD_LIBRARY_PATH="$out/source/lib:/usr/local/cuda/lib64" "${env_args[@]}" \
    "$out/source/tune" "$stage" "$id" "$parent" "$recipe"
