#!/usr/bin/env bash
# Explicit screening only. Each invocation runs one recipe through the shared
# training clock and full evaluator. Pilots cannot publish or select models.
set -euo pipefail
umask 077
test "$#" = 3 || exit 2
src=$(cd "$(dirname "$0")"/.. && pwd -P)
home=$PWD
id=$1 name=$2 budget=$3
[[ $id =~ ^[0-9]{8}T[0-9]{6}Z-[0-9a-f]{6}$ && $name =~ ^[a-z0-9-]+$ && ( $budget == 300 || $budget == 3600 ) ]]
[[ $home == /root/chrysalis && $(git branch --show-current) == rental-only && ! -e runs/$id ]]
# Preserve the same protected data checks as the production workers.
./lab check-original
./lab check-holdout
./lab verify
./lab verify-stock
bash post/production.sh check-post
./lab audit >/dev/null
[[ -t 0 && -t 1 ]] || { echo "Run a named study explicitly in the rental terminal." >&2;exit 2; }
exec 8<>logs/generation.lock 9<>logs/trial.lock
flock -nx 8;flock -nx 9
[[ $(nvidia-smi --query-gpu=name --format=csv,noheader) == 'NVIDIA GeForce RTX 5090' ]]
[[ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -lt 1024 ]]
rate=$(./lab rate); test -n "$rate"
for f in native/data.{h,cu} native/eval.{h,cu} main.blood; do cmp "$src/$f" "$home/$f";done
diff -qr "$src/v1" v1
target=$home/runs/$id
backend=native
lib=lib
extra=()
width=256 layers=12 ff=1088 e=0 top=1 moe=512 copy=0 bag=1 loops=1 repeat=1 fp4=0
lr=0.0012
case "$name" in
    first-*)
        backend=first;lib=lib/ablation;arm=${name#first-}
        case "$arm" in control|memory|bigrams|pointer|experts|depth|local|norm|attention|delta|prefix|fp8|tokens|plain) ;;*)exit 2;;esac
        [[ $budget == 300 ]]
        layers=8 ff=640 e=128 top=3 moe=240 copy=1 bag=8 lr=0.004
        if [[ $arm == tokens || $arm == plain ]];then bag=1;fi
        if [[ $arm == pointer ]];then copy=0;fi
        extra+=("CH_ABLATE=$arm" "CH_PREFIX=$target/source/prefix") ;;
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
mkdir "$target";mkdir -p "$target/source/lib"
cp -p "$src/$lib/libchcuda.so" "$target/source/lib/"
cp -pr "$src"/{Makefile,main.blood,package.blood,chrysalis,native,v1,control,post,prep} "$target/source/"
if [[ $backend == first ]];then "$src/lab" token-prefixes >"$target/source/prefix";fi
printf '%s\n' "$rate" > "$target/usd_h"
printf '%s\n' "ENGINE=$backend" "RECIPE=$name" "SCREEN=release" "STUDY_SECONDS=$budget" "${opts[@]}" > "$target/source/recipe.env"
printf '%s\n' "${opts[@]}" >"$target/recipe.env"
printf '%s' "$id" >logs/trial.lock
run_model(){
    env -i PATH=/usr/local/cuda/bin:/usr/bin:/bin LC_ALL=C HOME="$HOME" LD_LIBRARY_PATH="$target/source/lib:/usr/local/cuda/lib64" \
        CH_DATA="$home/data/v4" CH_EXCLUSIONS="$home/.cache/post/omissions" CH_EVAL="$home/data/eval.bin" \
        CH_OUT="$out" CH_RESUME="$target" "${opts[@]}" "${extra[@]}" "${at[@]}" "$target/source/chrysalis" "$1"
}
out=$target;at=()
start=$(date +%s.%N)
echo "$id $name start $start"
run_model train >"$target/log.jsonl" 2>"$target/profile.log" || { tail -8 "$target/profile.log";exit 1; }
awk -v start="$start" -v end="$(date +%s.%N)" 'BEGIN{print end-start}' >"$target/train.seconds"
tail -1 "$target/log.jsonl"
points=(final)
if [[ $budget == 3600 ]];then points=(300 900 1800 3600);fi
for t in "${points[@]}";do
    if [[ $t == final ]];then out="$target/final";else out="$target/at-$t";at=("CH_AT=$t");fi
    [[ -d $out && ! -e "$out/scores" ]]
    start=$(date +%s.%N)
    run_model eval >"$out/output.log" 2>"$out/eval.log" || { tail -8 "$out/eval.log";exit 1; }
    awk -v start="$start" -v end="$(date +%s.%N)" 'BEGIN{print end-start}' >"$out/eval.seconds"
    awk -F '\t' 'NF!=6||$1<=0 {exit 1}END{if(NR!=1)exit 1}' "$out/scores"
    echo "$name $t $(cut -f1 "$out/scores") BPB $(cat "$out/eval.seconds") seconds to score"
done
