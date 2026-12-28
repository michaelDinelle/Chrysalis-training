#!/usr/bin/env bash
# Declarative recipe selection only. Blood owns the lock, clock, source
# snapshot, launch, recovery, evaluation and transactional results write.
set -euo pipefail
[[ $# == 3 ]]
if [[ $1 != --recipe ]];then
    exec ./lab run screened "$1" "$2,$3"
fi
name=$2 budget=$3
[[ $name =~ ^[a-z0-9-]+$ && ( $budget == 300 || $budget == 3600 ) ]]
[[ $PWD == /root/chrysalis && $(git branch --show-current) == rental-only ]]
./lab check-original >&2
./lab check-holdout >&2
./lab verify-stock >&2
bash post/production.sh check-post >&2
./lab audit >&2
backend=native
width=256 layers=12 ff=1088 e=0 top=1 moe=512 copy=0 bag=1 loops=1 repeat=1 fp4=0
lr=0.0012
case "$name" in
    first-*)
        backend=first;arm=${name#first-}
        case "$arm" in control|memory|bigrams|pointer|experts|depth|local|norm|attention|delta|prefix|fp8|tokens|plain) ;;*)exit 2;;esac
        [[ $budget == 300 ]]
        layers=8 ff=640 e=128 top=3 moe=240 copy=1 bag=8 lr=0.004
        if [[ $arm == tokens || $arm == plain ]];then bag=1;fi
        if [[ $arm == pointer ]];then copy=0;fi
        ;;
    *)
        case "${name%%-*}" in
            dense) ;;
            sparse) e=8 top=2 ;;
            *)exit 2 ;;
        esac
        shape=${name#*-}
        if [[ $shape == *-low ]];then lr=0.00065;shape=${shape%-low};fi
        case "$shape" in
            base) ;;
            low) lr=0.00065 ;;
            bag) bag=8 ;;
            copy) copy=1 ;;
            tiny) width=128 layers=6 ff=512 moe=256 ;;
            small) width=192 layers=8 ff=768 moe=384 ;;
            medium) width=320 layers=14 ff=1280 moe=640 ;;
            wide) width=384 layers=16 ff=1536 moe=768 ;;
            double) repeat=2 ;;
            fp4) fp4=3 ;;
            loop) loops=2 ;;
            *)exit 2 ;;
        esac ;;
esac
need=$((2000000000 + 4 * (131072 * width + layers * (4*width*width + 2*width*(ff+e*moe) + e*(width+1)) + 1000000) * (budget/3600*3+1)))
if [[ $backend == first ]];then need=3500000000;fi
(( $(df -PB1 .|awk 'END{print $4}') >= need ))
opts=("CH_SECONDS=$budget" "CH_WIDTH=$width" "CH_LAYERS=$layers" "CH_FF=$ff" "CH_LR=$lr" "CH_EXPERTS=$e" "CH_MOE_K=$top" "CH_MOE_WIDTH=$moe" "CH_INNER=$repeat" "CH_COPY=$copy" "V3_BAG=$bag" "CH_LOOPS=$loops" "CH_FP4=$fp4")
if [[ $backend == native ]];then
    opts+=(CH_HD=64 CH_ROWS=8 CH_CLIP=0.5 CH_OPT=0 CH_PROFILE=1 CH_GRAPH=1 CH_WD=1.2 CH_EMBED_LR=0.045 CH_HEAD_LR=0.0038 CH_K=12288 CH_SKIP=0 CH_SPLIT=0 CH_LEX_BITS=0 CH_SENSE=0 CH_HSEQ=0 CH_PLE=0 CH_SMOOTH=0 CH_HARMONIC=0)
else
    opts+=(CH_HD=128 CH_ROWS=16 CH_CLIP=0.5 CH_WD=0.1 CH_MOE_EVERY=2)
fi
printf '%s\n' "ENGINE=$backend" "RECIPE=$name" "SCREEN=release" "${opts[@]}"
