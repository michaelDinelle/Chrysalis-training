#!/usr/bin/env bash
# Explicit engineering checks on the private 5090. Short full-batch updates
# use disposable weights and never launch the campaign or record scores.
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
root=$PWD
bin="$root/$1"
[[ ${2:-all} == plans || ${2:-all} == all ]] || exit 2
cuda=${CUDA:-/usr/local/cuda}/lib64
export LD_LIBRARY_PATH="$root/lib/v1:$cuda" BLOOD_TOOLCHAIN=local BLOOD_STD_STORE=0
export PATH="$root/.cache/blood/bin:$root/.cache/build-tools:${CUDA:-/usr/local/cuda}/bin:$PATH"
unset CH_AT CH_TARGETS CH_POLICY_REF CH_STOCK CH_DEPTH_REPLAY V3_BAG
export CH_DATA="$root/data/v4" CH_EXCLUSIONS="$root/.cache/post/omissions" CH_DEPTH_SEED=0
cmp lib/v1/libchcuda.so .cache/v1-parity/libchcuda.so
./lab verify
./lab verify-stock
./lab check-holdout
./lab audit
work=$(mktemp -d "$root/.cache/depth-test.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
./lab token-prefixes > "$work/prefix"
# Independent production byte counter, bound to the requested test plan.
sed 's/constexpr uint64_t total=20000000000ULL;/const uint64_t total=std::stoull(std::getenv("DEPTH_TARGETS"));/' \
    model/continuity_test.cu > "$work/byte-count.cu"
grep -q DEPTH_TARGETS "$work/byte-count.cu"
nvcc -std=c++17 -O2 -arch=sm_120 -Xcompiler=-pthread -I native -I model "$work/byte-count.cu" \
    -Llib/v1 -lchcuda -o "$work/byte-count"
./lab token-lengths > "$work/lengths"

# Reuse the release scheduler and dry reader with separate output directories.
# The compile changes only the disposable worker entry point.
cp -a .cache/stack "$work/sdk"
cp post/{base,points}.blood native/study/depth_plan.blood "$work/sdk/pkg/lab/"
sed 's/lab.post_training()/lab.depth_plan()/' post/worker/main.blood > "$work/sdk/pkg/tune/main.blood"
grep -q 'lab.depth_plan()' "$work/sdk/pkg/tune/main.blood"
(cd "$work/sdk"; blood --db db build tune.main -o depth-plan)
for n in 2000000000 4000000000 8000000000 20000000000; do
    here="$work/$n"
    mkdir -p "$here"/.cache/{post,production}
    ln -s "$root/data" "$here/data"
    ln -s "$root/.cache/post/omissions" "$here/.cache/post/"
    ln -s "$root"/.cache/production/{extra,omissions} "$here/.cache/production/"
    (cd "$here"
        export DEPTH_TARGETS="$n"
        "$work/sdk/depth-plan"
        "$work/byte-count" --exposure < "$work/lengths" | tee bytes
    )
done
for f in batches supply;do cmp "$work/20000000000/.cache/production/$f" ".cache/production/approved/$f";done
if [[ -f .cache/production/bytes.log ]];then cmp "$work/20000000000/bytes" .cache/production/bytes.log;fi
echo 'Matched the complete 20B rehearsal'
if [[ ${2:-all} == plans ]];then exit 0;fi

exec 8<>logs/generation.lock; flock -nx 8
exec 9<>logs/trial.lock; flock -ns 9
[[ $(nvidia-smi --query-gpu=name --format=csv,noheader) == "NVIDIA GeForce RTX 5090" ]]
[[ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -lt 1024 ]]
# Compare instruction words by kernel. Link order and the generated
# anonymous namespace of engine.cu may vary between build directories.
export PATH="$PATH:$root/.venv/lib/python3.12/site-packages/triton/backends/nvidia/bin"
if command -v cuobjdump >/dev/null; then
    for lib in "$root/lib/v1" "$bin/8"; do
        cuobjdump --dump-sass "$lib/libchcuda.so" | perl -ne '
          if (/Function : (\S+)/) {
            $k=$1; $k=~s/(_GLOBAL__N__)[a-f0-9]{8}(_9_engine_cu)/$1id$2/g;
            die "duplicate symbol" if exists $h{$k}; $h{$k}="";
          } elsif (defined($k) && /\/\* 0x([[:xdigit:]]{16}) \*\//) { $h{$k}.=$1 }
          END { die "no kernels" unless keys %h;
                for (sort keys %h) { die "empty function" unless $h{$_}; print "$_ $h{$_}\n" } }
        ' > "$work/${lib##*/}.words"
    done
    cmp "$work/v1.words" "$work/8.words"
    echo "Identical instructions in $(wc -l < "$work/8.words") kernels"
else
    echo 'cuobjdump unavailable. Compiled device instruction check skipped.'
fi

# Resolve retained references from the ledger only. No substitution.
for recipe in v1-text v41-fixed; do
    path=$(awk -F'\t' -v recipe="$recipe" '($3=="base"||$3=="rl") && $28==recipe && $23=="runs/"$1"/final" {print $23}' results.tsv)
    [[ $path =~ ^runs/[0-9]{8}T[0-9]{6}Z-[0-9a-f]{6}/final$ && -s $path/model.safetensors ]]
    echo "Replaying $recipe"
    for lib in "$root/lib/v1" "$bin/8";do
        CH_OUT="$work" CH_RESUME="$root/${path%/final}" LD_LIBRARY_PATH="$lib:$cuda" \
            "$bin/check" replay "$work/$recipe-${lib##*/}"
    done
    "$bin/check" compare "$work/$recipe-v1" "$work/$recipe-8"
done

# Use the same full update and save ABI for the release and the study.
run_case(){
    local key=$1 depth=$2 mode=$3 replay=$4 seed=$5
    local library="$bin/$depth" resume="$work/$key"
    if [[ $depth == reference ]];then library="$root/lib/v1";depth=8;fi
    case "$mode" in
        fork) resume="$work/original";;
        resident) resume="$work/fit$depth";;
    esac
    mkdir "$work/$key"
    echo "Testing $key with $depth blocks, $replay recomputed"
    CH_DEPTH_SEED="$seed" CH_DEPTH_REPLAY="$replay" EXPECTED_BLOCKS="$depth" \
        CH_OUT="$work/$key" CH_RESUME="$resume" LD_LIBRARY_PATH="$library:$cuda" \
        "$bin/check" "$mode" "$work/$key.trace" < "$work/prefix" | tee "$work/$key.log"
}
# Four full-vocabulary vectors per probe. The warmed decoder must remain
# unchanged even as the trainable weights advance.
bytes=$((4*65536*4))
run_case original reference train-test 0 0
for variant in 'fit8 8 0' 'recompute 8 4' 'fit4 4 0' 'fit12 12 0' 'fit16 16 4';do
    read -r key n count <<<"$variant"
    run_case "$key" "$n" train-test "$count" 0
    cmp "$work/original/resume/sampler" "$work/$key/resume/sampler"
    cmp -n "$bytes" -i "0:$bytes" "$work/$key.trace" "$work/$key.trace"
    cmp -n "$bytes" -i "0:$((2*bytes))" "$work/$key.trace" "$work/$key.trace"
    if [[ $n == 8 ]];then
        cmp -n "$bytes" "$work/original.trace" "$work/$key.trace"
    else
        run_case "suite$n" "$n" resident "$count" 0
    fi
    rm -rf -- "$work/$key"
done
run_case seed1 8 init 0 1
run_case repeat1 8 init 0 1
cmp "$work/seed1.trace" "$work/repeat1.trace"
if cmp -s -n "$bytes" "$work/seed1.trace" "$work/fit8.trace";then echo "Seed ignored" >&2;exit 1;fi
for variant in 'ref reference 0' 'study 8 0' 'reuse 8 4';do
    read -r key n count <<<"$variant"
    run_case "$key" "$n" fork "$count" 0
    for f in model.safetensors meta.json optimizer sampler;do
        cmp "$work/original/resume/$f" "$work/$key/resume/$f"
    done
    rm -rf -- "$work/$key"
done
# Use the existing V1 continuity tolerance for losses and gradient norms.
# A full trajectory need not be bitwise reproducible with atomic reductions.
awk '
    function near(a,b) {d=a-b; if(d<0)d=-d;return d<=1.e-4*(a>1?a:1)}
    $1=="fork" {
        split($2,x,"="); split($3,y,"=")
        if(!count++) {l=x[2];g=y[2];n=$4}
        if(!near(l,x[2])||!near(g,y[2])||$4!=n)bad=1
    }
    END {exit (bad||count!=3)}
' "$work"/{ref,study,reuse}.log
echo 'Depth checks passed on retained references. Historical four-checkpoint replay remains separate.'
