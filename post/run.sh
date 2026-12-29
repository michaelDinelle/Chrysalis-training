#!/usr/bin/env bash
# Explicit operations only. No stage submits a successor or a public score.
set -euo pipefail
cd "$(dirname "$0")"/..
source post/model-source.sh
usage() { echo 'usage: bash post/run.sh ue RUN_ID | base scratch v1 20000000000 | resume ID | replay ID | cap5 ID dev|confirm | dialogue5 ID dev|confirm|audit | blind5|contrast5 ID | validate|measure ID 100m|...|final | sft|rl|dev|bench|check PARENT_ID RECIPE' >&2; exit 2; }
[[ -t 0 && -t 1 && $# -ge 2 ]] || usage
stage=$1 parent=$2 recipe=${3:-}
token_recipe() { sed 's/^CH_SECONDS=3600$/CH_TARGETS=20000000000/' post/base.env; }
check_plan() {
    if grep -q '^CH_TARGETS=' "$1";then cmp "$1" <(token_recipe);else cmp "$1" post/base.env;fi
}
verify_worker(){
    cmp -s .cache/v1-parity/libchcuda.so lib/v1/libchcuda.so || { echo 'Replay the four V1 checkpoints with make verify-v1 first.' >&2;exit 1; }
}
[[ -x .cache/app/tune ]]
engine="$PWD/lib/v1"
profile=0
binding=0
practice=()
# Always load a saved adapter through its own captured runtime. The
# baseline loader rejects adapter-only weights if a marker is missing.
read_engine(){
    local src="$PWD/runs/$parent/source"
    if [[ -f "$src/workspace" ]];then
        [[ -s $src/foundation.safetensors && ! -L $src/foundation.safetensors && ! -L $src/lib/libchcuda.so ]]
        local kind ancestor name extra
        read -r kind ancestor name extra < "$src/stage"
        local expected owner withpairs
        if [[ $kind == rl ]];then
            read -r expected owner < <(./lab v5-policy-config "$name")
            [[ $expected == 13 && $ancestor =~ ^[0-9]{8}T[0-9]{6}Z-[a-f0-9]{6}$ ]]
            [[ $owner == shared || $ancestor == "$owner" ]]
        else
            read -r expected owner withpairs < <(./lab v5-config "$name")
            [[ $kind == sft && $ancestor == "$owner" ]]
        fi
        [[ -z $extra && $expected != 0 && $(cat "$src/workspace") == "$expected" ]]
        engine="$src/lib"
    fi
}
if [[ $stage != base ]];then [[ $parent =~ ^[0-9]{8}T[0-9]{6}Z-[a-f0-9]{6}$ ]] || usage;fi
restore_parent() {
    if [[ -s runs/$1/final/model.safetensors.delta && ! -f runs/$1/final/model.safetensors ]];then ./lab restore-post "$1";fi
}
# Public October 2026 test/content, unfiltered. Keep documents out of Git.
if [[ $stage == ue || $stage == replay || $stage == base || $stage == sft || $stage == rl || $stage == resume ]];then
    if [[ $stage == ue ]];then [[ $# == 2 && -s runs/$parent/final/model.safetensors ]] || usage;fi
    file=.cache/ue-2026-10.parquet
    exec 7<>.cache/ue-2026-10.lock; flock -nx 7
    if [[ ! -s $file ]];then
        curl -qfsSL --proto '=https' --proto-redir '=https' --retry 3 \
            https://huggingface.co/datasets/Jellyfish042/UncheatableEval-2026-10/resolve/87a300906c15c2433c5285035042dabdcbec0725/data/test-00000-of-00001.parquet -o "$file.part"
        mv "$file.part" "$file"
    fi
    echo "bf8a59a3b4a248bfcb1af454594e83a39eee129340e049a11784a2536840748f  $file" | sha256sum -c -
    .cache/post/duckdb -init /dev/null -batch -bail :memory: \
        "COPY (SELECT category,content FROM '$file' ORDER BY category,url) TO '.cache/ue-2026-10.jsonl' (FORMAT JSON)"
fi
if [[ $stage == ue || $stage == replay || $stage == cap5 || $stage == dialogue5 || $stage == blind5 || $stage == contrast5 ]];then
    if [[ $stage != cap5 && $stage != dialogue5 ]];then [[ $# == 2 ]] || usage;else [[ $# == 3 && ($recipe == dev || $recipe == confirm || ($stage == dialogue5 && $recipe == audit)) ]] || usage;fi
    [[ -s runs/$parent/final/model.safetensors && ! -L runs/$parent &&
       ! -L runs/$parent/final && ! -L runs/$parent/final/model.safetensors ]]
    verify_worker
    read_engine
    cmp "runs/$parent/source/lib/libchcuda.so" "$engine/libchcuda.so"
    out="$PWD/.cache"
    if [[ $stage == ue ]];then out="$PWD/runs/$parent";else bash post/production.sh check-post;fi
    exec env -i PATH=/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin LC_ALL=C.UTF-8 HOME="$HOME" \
      LD_LIBRARY_PATH="$engine:/usr/local/cuda/lib64" CH_RESUME="$PWD/runs/$parent" CH_OUT="$out" \
      CH_EVAL="$PWD/data/eval.bin" .cache/app/tune "$@"
fi
rate=$(./lab rate)
test -n "$rate"
recover=0
if [[ $stage == resume ]];then
    [[ $# == 2 ]] || usage
    id=$parent;out=$PWD/runs/$id
    [[ -d "$out" && ! -L "$out" && ! -e "$out/final" && -s "$out/source/stage" ]]
    [[ -s "$out/resume/commit" || -s "$out/resume.prev/commit" ]]
    read -r stage parent recipe < "$out/source/stage"
    [[ $stage =~ ^(base|rl|sft)$ ]] || usage
    if [[ -f "$out/source/workspace" ]];then
        [[ $(cat "$out/source/workspace") == "$(./lab workspace-kind "$recipe")" ]]
        engine="$out/source/lib"
    else cmp "$out/source/lib/libchcuda.so" lib/v1/libchcuda.so;fi
    check_plan "$out/source/recipe.env"
    check_model_source "$out/source"
    for f in .cache/post/prompts.tsv .cache/post/audits/*.clean .cache/post/omissions/*/*.bin;do
        [[ -s $f && ! $f -nt $out/source/tune ]] || { echo 'Changed input since launch. Cannot resume.' >&2;exit 1; }
    done
    recover=1
elif [[ $stage == base ]];then
    [[ $# == 4 && $parent == scratch && $recipe == v1 ]] || usage
    case "$4" in
        20000000000) recipe=v1-text;;
        3600) recipe=v1;;
        *) usage;;
    esac
else
    [[ $# == 3 ]] || usage
fi
case "$stage/$recipe" in
    validate/*|measure/*) [[ $recipe == final || $recipe =~ ^[1-9][0-9]{1,4}m?$ ]] || usage ;;
    rl/v41-adaptive|rl/v41-fixed|sft/v41-clean-u1503|sft/v41-pairs-u1503|sft/v41-contrast-u1503|sft/v41-retain-u1503|sft/v41-combine-u1503|sft/v41-wide-u1503|sft/v41-ground-u1503|sft/v41-calibrate-u1503|sft/v41-emphasis-u1503) ;;
    rl/v5-*) read -r profile policy_source < <(./lab v5-policy-config "$recipe") || usage ;;
    sft/v5-*) [[ $recipe =~ ^v5-[a-z0-9-]+$ ]] || usage ;;
    sft/v4-*) [[ $recipe =~ ^v4-(mixed|cover|half|coverhalf|quarter)-u[1-9][0-9]*$ ]] || usage ;;
    base/v1|base/v1-text|sft/broad|sft/concise|sft/practice|sft/balanced|sft/mixed|sft/transfer|sft/joint|sft/rank|rl/loo8|rl/long8|rl/focused8|dev/greedy|bench/frozen|check/parity|check/transfer|check/dev|check/confirm) ;;
    *) usage ;;
esac
if [[ $stage == base ]]; then [[ $parent == scratch ]] || usage
else [[ $parent =~ ^[0-9]{8}T[0-9]{6}Z-[a-f0-9]{6}$ ]] || usage; fi
if [[ $stage != base ]];then restore_parent "$parent";fi
if [[ $stage == validate || $stage == measure ]];then
    read_engine
    dir="$PWD/runs/$parent"
    at=$recipe; tag=${recipe%m}
    if [[ $at == final ]];then at=;tag=0;fi
    [[ -d "$dir" && ! -L "$dir" && ( -s "$dir/source/model/model.cuh" || -s "$dir/source/v1/model.cuh" ) && -s "$dir/source/lib/libchcuda.so" ]]
    exec env -i PATH=/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin LC_ALL=C.UTF-8 HOME="$HOME" \
      LD_LIBRARY_PATH="$engine:/usr/local/cuda/lib64" CH_RESUME="$dir" CH_OUT="$dir" CH_AT="$at" CH_EVAL="$PWD/data/eval.bin" \
      .cache/app/tune "$stage" "$parent" "$tag"
fi
env_args=()
if [[ $stage == base ]]; then
    verify_worker
    test "$(find .cache/post/audits -name '*.clean' -type f -size +0c |wc -l)" == 20
    test "$(find .cache/post/omissions -name '*.bin' -type f |wc -l)" == 72
    env_args+=("CH_EVAL=$PWD/data/eval.bin" "CH_DATA=$PWD/data/v4" "CH_EXCLUSIONS=$PWD/.cache/post/omissions")
    if [[ $recipe == v1-text ]];then
        bash post/production.sh check "$recover"
        env_args+=("CH_STOCK=$PWD/.cache/production")
    else ./lab verify;fi
else
    base="$PWD/runs/$parent"
    [[ -d "$base" && ! -L "$base" ]]
    if [[ $stage != check ]];then bash post/production.sh check-post;fi
    if [[ ! -f "$base/final/model.safetensors" && -f "$base/at-3600/model.safetensors" ]];then
        [[ $stage == check ]] || usage
        checkpoint="$base/at-3600"
        env_args+=(CH_AT=3600)
    else
        checkpoint="$base/final"
        tail -1 "$base/log.jsonl" | grep -Fq '"finished":true'
    fi
    [[ -f "$checkpoint/model.safetensors" && ! -L "$checkpoint" && ! -L "$checkpoint/model.safetensors" ]]
    env_args+=("CH_EVAL=$PWD/data/eval.bin")
    if [[ $stage == rl || $stage == sft ]];then
        if [[ $recipe == v5-* ]];then
            if [[ $stage == sft ]];then
                read -r profile expected binding < <(./lab v5-config "$recipe")
                [[ $parent == "$expected" ]] || { echo 'Wrong V5 parent' >&2;exit 1; }
            elif [[ $profile != 0 ]];then
                if [[ $policy_source != shared ]];then
                    [[ $profile == 13 && $parent == "$policy_source" && ! -e $base/source/workspace ]]
                    read -r origin prior trained extra < "$base/source/stage"
                    [[ -z $extra && ( ( $origin == sft && $trained == v41-wide-u1503 ) || ( $origin == rl && $trained == v41-fixed ) ) ]]
                else
                    [[ $profile == 13 && $(cat "$base/source/workspace") == 13 ]]
                    read -r origin prior trained extra < "$base/source/stage"
                    read -r kind owner _ < <(./lab v5-config "$trained")
                    [[ $origin == sft && $trained == v5-correct-* && $prior == "$owner" && $kind == 13 && -z $extra ]]
                    [[ -f "$base/source/foundation.safetensors" && ! -L "$base/source/foundation.safetensors" ]]
                    cmp "$base/source/foundation.safetensors" "runs/$owner/final/model.safetensors"
                fi
            fi
            if [[ $profile != 0 ]];then
                [[ $profile =~ ^[1-9][0-9]*$ ]]
                work="$PWD/.cache/workspace-${SM:-120}"
                cmp "$work/libchcuda.so" "$work/verified"
                for input in workspace.cuh workspace.patch gradient_test.cu workspace_test.cc;do
                    cmp "post/worker/$input" "$work/$input"
                done
                if [[ $recover == 0 ]];then engine="$work";else cmp "$engine/libchcuda.so" "$work/verified";fi
            fi
            read -r -a practice < <(./lab v5-inputs "$recipe")
            [[ ${#practice[@]} -gt 0 ]]
            for name in "${practice[@]}";do
                [[ $name =~ ^[a-z0-9]+\.(pack|clean)$ ]]
                cmp ".cache/post/$name" ".cache/production/inputs/$name"
                if [[ $recover == 1 ]];then cmp ".cache/post/$name" "$out/source/$name";fi
            done
            for component in capability environment points;do cmp "post/$component.blood" ".cache/v5/protected/$component.blood";done
        fi
        if [[ $recipe == v41-* && $recipe != v41-clean-* ]];then
            cmp .cache/post/requests.pack .cache/production/inputs/requests.pack
            if [[ $recover == 1 ]];then cmp .cache/post/requests.pack "$out/source/requests.pack";fi
        fi
        verify_worker
        check_plan "$base/source/recipe.env"
        check_model_source "$base/source"
        env_args+=("CH_RESUME=$checkpoint" CH_OBSERVATIONS=5)
        if [[ $stage == rl ]];then env_args+=("CH_POLICY_REF=$checkpoint");fi
        if [[ $recipe == mixed || $recipe == joint || $recipe == v4-* || $recipe == v5-* || ( $recipe == v41-* && $stage == sft ) ]];then ./lab verify;fi
        if [[ $recipe == v4-cover* || $recipe == v41-wide-* || $recipe == v41-ground-* || $recipe == v5-* ]];then ./lab verify-stock;fi
        # Account for the rolling pair and a third generation in staging.
        # The final weights link to the last generation after validation.
        free=$(df -PB1 . |awk 'END{print $4}')
        need=$((recover ? 2900000000 : 7900000000))
        # Compact arms store the trained tensors and their two moments.
        # Keep room for three generations, captured inputs and 2 GB spare.
        if (( profile == 16 ));then need=3400000000
        elif (( profile >= 14 ));then need=2900000000
        elif (( profile >= 12 ));then need=2550000000
        elif (( profile != 0 ));then need=2200000000;fi
        (( free >= need )) || { echo 'Insufficient space for durable post-training recovery' >&2;exit 1; }
    else
        read_engine
        env_args+=("CH_RESUME=$base")
    fi
fi
if [[ $recover == 1 ]];then
    env_args+=("CH_RESUME=$out" CH_RECOVER=1)
else
    id="$(date -u +%Y%m%dT%H%M%SZ)-$(od -An -N3 -tx1 /dev/urandom | tr -d ' ')"
    out="$PWD/runs/$id"
    mkdir -m700 "$out"
    mkdir -p "$out/source/lib"
    cp -R post control prep model main.blood package.blood Makefile "$out/source/"
    cp -R native "$out/source/"
    cp -p "$engine/libchcuda.so" "$out/source/lib/"
    if [[ $profile != 0 ]];then
        printf '%s\n' "$profile" >"$out/source/workspace"
        if [[ $stage == rl && -e $base/source/workspace ]];then
            ln "$base/source/foundation.safetensors" "$out/source/foundation.safetensors"
        else
            ln "$checkpoint/model.safetensors" "$out/source/foundation.safetensors"
        fi
    fi
    cp .cache/app/tune "$out/source/"
    if [[ $recipe == v41-* && $recipe != v41-clean-* ]];then cp .cache/post/requests.pack "$out/source/";fi
    if [[ $recipe == v5-* ]];then
        for name in "${practice[@]}";do cp -p ".cache/post/$name" "$out/source/$name";done
    fi
    printf '%s %s %s\n' "$stage" "$parent" "$recipe" >"$out/source/stage"
    if [[ $stage == base ]];then
        if [[ $recipe == v1-text ]];then
            token_recipe >"$out/source/recipe.env"
            cp .cache/production/{batches,supply,dry-run} "$out/source/"
        else cp post/base.env "$out/source/recipe.env";fi
        echo "$recipe" > "$out/source/identity"
    else
        cp "$base/source/recipe.env" "$out/source/"
        if [[ -s $base/source/identity ]];then cp "$base/source/identity" "$out/source/"
        else sed -n 's/^RECIPE=//p' "$base/source/recipe.env" >"$out/source/identity";fi
    fi
    if [[ $stage == bench ]];then
        verify_worker
        test "$(wc -l < .cache/post/peer/requests.jsonl)" = 19514
        test "$(wc -l < .cache/post/peer/answers.jsonl)" = 19514
        cp --reflink=auto .cache/post/peer/requests.jsonl "$out/peer-input.jsonl"
        cp --reflink=auto .cache/post/peer/answers.jsonl "$out/peer.jsonl"
    fi
    printf '%s\n' "$rate" >"$out/usd_h"
fi
if [[ $stage == base ]];then
    while IFS= read -r arg; do
        [[ $arg =~ ^(CH_[A-Z0-9_]+|V3_BAG)=-?[.0-9]+$ ]] || usage
        env_args+=("$arg")
    done <"$out/source/recipe.env"
    if [[ $recipe == v1-text ]];then cmp "$out/source/batches" .cache/production/batches;fi
fi
printf 'Stage %s  run %s  parent %s\n' "$stage" "$id" "$parent"
exec env -i PATH=/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin LC_ALL=C.UTF-8 \
    HOME="$HOME" LD_LIBRARY_PATH="$out/source/lib:/usr/local/cuda/lib64" CH_OUT="$out" "${env_args[@]}" \
    "$out/source/tune" "$stage" "$id" "$parent" "$recipe"
