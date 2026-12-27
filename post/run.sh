#!/usr/bin/env bash
# Every operation is explicit. Never chain a stage after an evaluation.
set -euo pipefail
cd "$(dirname "$0")"/..
usage() { echo 'usage: bash post/run.sh base scratch v1 [SECONDS] | resume ID v1 | validate ID SNAPSHOT_SECONDS|final | sft|rl|dev|bench|check PARENT_ID RECIPE' >&2; exit 2; }
[[ ( $# == 3 || ( $# == 4 && $1 == base ) ) && -t 0 && -t 1 ]] || usage
stage=$1 parent=$2 recipe=$3
seconds=${4:-3600}
[[ $seconds =~ ^(3600|7200|10800|14400)$ ]] || usage
check_plan() {
    local n
    n=$(sed -n 's/^CH_SECONDS=//p' "$1")
    [[ $n =~ ^(3600|7200|10800|14400)$ ]] || usage
    cmp "$1" <(sed "s/^CH_SECONDS=.*/CH_SECONDS=$n/" post/base.env)
}
case "$stage/$recipe" in
    validate/*) [[ $recipe == final || $recipe =~ ^[1-9][0-9]{1,4}$ ]] || usage ;;
    base/v1|resume/v1|sft/broad|sft/concise|sft/practice|sft/balanced|sft/transfer|rl/loo8|dev/greedy|bench/frozen|check/parity) ;;
    *) usage ;;
esac
[[ -x .cache/app/tune ]]
if [[ $stage == base ]]; then [[ $parent == scratch ]] || usage
else [[ $parent =~ ^[0-9]{8}T[0-9]{6}Z-[a-f0-9]{6}$ ]] || usage; fi
rate=$(./lab rate)
test -n "$rate"
if [[ $stage == validate ]];then
    dir="$PWD/runs/$parent"
    at=$recipe
    if [[ $at == final ]];then at=;fi
    [[ -d "$dir" && ! -L "$dir" && -s "$dir/source/v1/model.cuh" && -s "$dir/source/lib/libchcuda.so" ]]
    exec env -i PATH=/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin LC_ALL=C.UTF-8 HOME="$HOME" \
      LD_LIBRARY_PATH="$dir/source/lib:/usr/local/cuda/lib64" CH_RESUME="$dir" CH_OUT="$dir" CH_AT="$at" \
      .cache/app/tune validate "$parent" "${at:-0}"
fi
env_args=()
engine=$PWD
if [[ $stage == base || $stage == resume ]]; then
    test -d .cache/post/omissions
    test "$(find .cache/post/audits -type f -name '*.clean' -size +0c |wc -l)" == 20
    env_args+=("CH_DATA=$PWD/data/v4" "CH_EXCLUSIONS=$PWD/.cache/post/omissions")
    test "$(find .cache/post/omissions -type f -name '*.bin' | wc -l)" = 72
    cmp -s .cache/v1-parity/libchcuda.so lib/v1/libchcuda.so || { echo 'Replay the four V1 checkpoints with make verify-v1 first.' >&2;exit 1; }
    ./lab verify
else
    base="$PWD/runs/$parent"
    [[ -d "$base" && ! -L "$base" ]]
    if [[ ! -f "$base/final/model.safetensors" && -f "$base/at-3600/model.safetensors" ]];then
        [[ $stage == check ]] || usage
        checkpoint="$base/at-3600"
        env_args+=(CH_AT=3600)
    else
        checkpoint="$base/final"
        tail -1 "$base/log.jsonl" | grep -Fq '"finished":true'
    fi
    [[ -f "$checkpoint/model.safetensors" && ! -L "$checkpoint" && ! -L "$checkpoint/model.safetensors" ]]
    if [[ $stage == rl || $stage == sft ]];then
        test -s "$base/source/v1/model.cuh"
        check_plan "$base/source/recipe.env"
        diff -qr "$base/source/v1" v1
    fi
    env_args+=("CH_EVAL=$PWD/data/eval.bin")
    if [[ $stage == rl || $stage == sft ]];then
        env_args+=("CH_RESUME=$checkpoint" CH_OBSERVATIONS=5)
    else
        env_args+=("CH_RESUME=$base")
    fi
fi
if [[ $stage == resume ]];then
    id=$parent
    parent=scratch
    out="$PWD/runs/$id"
    cmp "$out/source/lib/libchcuda.so" lib/v1/libchcuda.so
    check_plan "$out/source/recipe.env"
    [[ -s $out/resume/model.safetensors && -s $out/resume/sampler && ! -d $out/final && ! -L $out ]]
    for f in .cache/post/prompts.tsv .cache/post/audits/*.clean .cache/post/omissions/*/*.bin;do
        [[ -s $f && ! $f -nt $out/source/tune ]] || { echo 'Release inputs changed since launch. Start fresh.' >&2;exit 1; }
    done
    [[ $(find .cache/post/omissions -name '*.bin' -type f |wc -l) == 72 ]]
    env_args+=("CH_RESUME=$out")
else
    id="$(date -u +%Y%m%dT%H%M%SZ)-$(od -An -N3 -tx1 /dev/urandom | tr -d ' ')"
    out="$PWD/runs/$id"
    mkdir -m700 "$out"
    mkdir -p "$out/source/lib"
    cp -R post control prep v1 main.blood package.blood Makefile "$out/source/"
    cp -R "$engine/native" "$out/source/"
    cp "$engine/lib/v1/libchcuda.so" "$out/source/lib/"
    cp .cache/app/tune "$out/source/"
    if [[ $stage == base ]];then
        sed "s/^CH_SECONDS=.*/CH_SECONDS=$seconds/" post/base.env >"$out/source/recipe.env"
        echo "$recipe" > "$out/source/identity"
    else
        cp "$base/source/recipe.env" "$out/source/"
        if [[ -s $base/source/identity ]];then cp "$base/source/identity" "$out/source/"
        else sed -n 's/^RECIPE=//p' "$base/source/recipe.env" >"$out/source/identity";fi
    fi
    if [[ $stage == bench && -s .cache/post/peer/answers.jsonl ]];then
        cp --reflink=auto .cache/post/peer/requests.jsonl "$out/peer-input.jsonl"
        cp --reflink=auto .cache/post/peer/answers.jsonl "$out/peer.jsonl"
    fi
    printf '%s\n' "$rate" >"$out/usd_h"
fi
if [[ $stage == base || $stage == resume ]];then
    while IFS= read -r arg; do
        [[ $arg =~ ^(CH_[A-Z0-9_]+|V3_BAG)=-?[.0-9]+$ ]] || usage
        env_args+=("$arg")
    done <"$out/source/recipe.env"
fi
printf 'Stage %s  run %s  parent %s\n' "$stage" "$id" "$parent"
exec env -i PATH=/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin LC_ALL=C.UTF-8 \
    HOME="$HOME" LD_LIBRARY_PATH="$out/source/lib:/usr/local/cuda/lib64" CH_OUT="$out" "${env_args[@]}" \
    "$out/source/tune" "$stage" "$id" "$parent" "$recipe"
