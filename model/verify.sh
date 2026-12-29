#!/usr/bin/env bash
# GPU work is always explicitly requested, never part of an ordinary build.
set -eu -o pipefail
cd "$(dirname "$0")/.."
dir=.cache/v1-parity
mkdir -p "$dir" logs
exec 8<>logs/generation.lock; flock -nx 8
exec 9<>logs/trial.lock; flock -ns 9
id=$(awk -F '\t' '$26=="fresh-60-v4" && $27=="V1" && $29==3600 && $33=="historical-v1" {print $1}' results.tsv)
[[ $id =~ ^[0-9]{8}T[0-9]{6}Z-[a-f0-9]{6}$ ]]
for h in 300 900 1800 3600;do
    test -s "runs/$id/at-$h/model.safetensors"
    awk -F '\t' -v h="$h" -v id="$id" '$1==id&&$29==h{print $4,$5,$6,$7,$8,$9}' OFS=$'\t' results.tsv | cmp - "runs/$id/at-$h/scores"
done
g++ -std=c++17 -O3 -I native model/verify.cc -Llib/v1 -lchcuda -Wl,-rpath-link,"${CUDA:-/usr/local/cuda}/lib64" -o "$dir/replay"
cp lib/v1/libchcuda.so "$dir/pending.so"
LD_LIBRARY_PATH="$PWD/lib/v1:${CUDA:-/usr/local/cuda}/lib64" "$dir/replay" "runs/$id" data/eval.bin
cmp lib/v1/libchcuda.so "$dir/pending.so"
mv "$dir/pending.so" "$dir/libchcuda.so"
