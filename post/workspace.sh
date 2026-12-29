#!/usr/bin/env bash
# Build an explicitly separate adapter library in a disposable copy of V1.
# Use the exact verified V1 dependency objects and the unchanged CVE3 ABI.
set -euo pipefail
cd "$(dirname "$0")"/..
source post/model-source.sh
cuda=${CUDA:-/usr/local/cuda}
sm=${SM:-120}
[[ $sm =~ ^[0-9]+$ ]]
first=".cache/first-$sm"
obj=".cache/obj-$sm"
dst=.cache/workspace-$sm
mkdir -p "$dst"
exec 9>"$dst/build.lock";flock 9
cmp lib/v1/libchcuda.so .cache/v1-parity/libchcuda.so
if [[ ${1:-} == time ]];then
    [[ $# == 2 && $2 =~ ^[0-9]{8}T[0-9]{6}Z-[a-f0-9]{6}$ && -s runs/$2/final/model.safetensors ]]
    [[ -f runs/$2/source/stage && -x "$dst/check-training" ]]
    exec 6>>logs/generation.lock 7>>logs/trial.lock 8>>logs/post.lock
    flock -xn 6;flock -xn 7;flock -xn 8
    exec "$dst/check-training" --time "$PWD/runs/$2/source/lib/libchcuda.so" "$PWD/runs/$2"
fi
if [[ ${1:-} == verify ]];then
    [[ $# == 2 && $2 =~ ^[0-9]{8}T[0-9]{6}Z-[a-f0-9]{6}$ ]]
    [[ -s runs/$2/final/model.safetensors && -f "$dst/compiled" ]]
    check_model_source "runs/$2/source"
    for input in workspace.cuh workspace.patch gradient_test.cu workspace_test.cc; do cmp "$dst/$input" "post/worker/$input";done
    cmp "$dst/libchcuda.so" "$dst/compiled"
    exec 6>>logs/generation.lock 7>>logs/trial.lock 8>>logs/post.lock
    flock -xn 6;flock -xn 7;flock -xn 8
    ulimit -c 0
    testdir=$(mktemp -d "$PWD/.cache/workspace-check.XXXXXX")
    trap 'rm -rf -- "$testdir"' EXIT
    "$dst/check-gradient"
    "$dst/check-training" "$PWD/lib/v1/libchcuda.so" "$PWD/$dst/libchcuda.so" "$PWD/runs/$2" "$testdir"
    cp -p "$dst/libchcuda.so" "$dst/verified.tmp"
    mv -f "$dst/verified.tmp" "$dst/verified"
    echo "Verified isolated adapter gradients, zero-output start, causality, recovery and inference"
    exit
fi
cp model/*.{cuh,cu,h} "$dst"/
cp post/worker/workspace.cuh native/attention.cu "$dst/"
patch -s --fuzz=0 -d "$dst" -p1 <post/worker/workspace.patch
"$cuda/bin/nvcc" -std=c++17 -O3 --expt-relaxed-constexpr --expt-extended-lambda \
    -Xcompiler=-fPIC,-pthread,-mavx2,-mfma -arch=sm_"$sm" -I native -I "$first/fla" \
    -I .cache/fa2/cutlass/include -I "$dst" -I .venv/lib/python3.12/site-packages/torch/include \
    -c "$dst/engine.cu" -o "$dst/engine.o"
"$cuda/bin/nvcc" -std=c++17 -O3 --expt-relaxed-constexpr --expt-extended-lambda \
    -Xcompiler=-fPIC,-pthread -arch=sm_"$sm" -I native -I "$first/fla" \
    -I .cache/fa2/cutlass/include -I .cache/fa2/flash -DCH_V1_ATTENTION --split-compile=3 \
    -c "$dst/attention.cu" -o "$dst/attention.o"
g++ -shared -Wl,-z,defs -o "$dst/libchcuda.so.next" "$dst/engine.o" "$first/groups.o" "$dst/attention.o" \
    "$obj/eval.o" "$first/fla/fla.a" -L"$cuda/lib64" -lcudart -lcuda -lcublas -lcublasLt -l:libjson-c.so.5 -pthread -ldl
ldd "$dst/libchcuda.so.next" | (! grep -E 'not found|libtorch|libpython')
mv -f "$dst/libchcuda.so.next" "$dst/libchcuda.so"
echo "Built isolated V5 workspace library for sm_$sm"
if [[ ${1:-} == tests ]];then
    "$cuda/bin/nvcc" -std=c++17 -O3 --expt-relaxed-constexpr --expt-extended-lambda \
        -Xcompiler=-fPIC,-pthread,-mavx2,-mfma -arch=sm_"$sm" -I native -I "$first/fla" \
        -I .cache/fa2/cutlass/include -I "$dst" -I .venv/lib/python3.12/site-packages/torch/include \
        post/worker/gradient_test.cu "$first/groups.o" "$dst/attention.o" "$obj/eval.o" "$first/fla/fla.a" \
        -Xlinker -l:libjson-c.so.5 -lcuda -lcublas -lcublasLt -o "$dst/check-gradient"
    g++ -std=c++17 -O2 post/worker/workspace_test.cc -ldl -o "$dst/check-training"
    cp post/worker/{workspace.patch,gradient_test.cu,workspace_test.cc} "$dst/"
    cp -p "$dst/libchcuda.so" "$dst/compiled"
fi
