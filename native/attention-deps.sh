#!/bin/sh
# Pin FA2 and its exact CUTLASS submodule. Both use BSD-3-Clause.
# Usage: sh attention-deps.sh "$CACHE" then -I"$CACHE/flash" -I"$CACHE/cutlass/include".
set -eu
mkdir -p "$1"
cd "$1"
test ! -f flash/flash_fwd_kernel.h || test ! -f cutlass/include/cute/tensor.hpp || exit 0
fetch() {
    curl -fsSL --retry 3 --max-time 120 "$1" -o "$2.tar.gz"
    echo "$3  $2.tar.gz" | sha256sum -c -
}
fetch https://codeload.github.com/Dao-AILab/flash-attention/tar.gz/refs/tags/v2.8.3 fa \
    61cd5e91507ad7f04dc7c207d8bc8bfb1e43b56b806e51febbc27faeaee208ba
fetch https://codeload.github.com/NVIDIA/cutlass/tar.gz/dc4817921edda44a549197ff3a9dcf5df0636e7b cutlass \
    f2a3a9df5e6f010c8b02716aa2644a6f071827fafa606fac5f5241cab6a1ab56
mkdir -p flash cutlass
tar xzf cutlass.tar.gz --strip-components=1 -C cutlass --wildcards '*/include' '*/LICENSE.txt'
tar xzf fa.tar.gz --strip-components=4 -C flash --wildcards '*/csrc/flash_attn/src'
tar xOf fa.tar.gz flash-attention-2.8.3/LICENSE > flash/LICENSE
# Drop only the unused Torch Philox bindings. Enforce no dropout at compile time.
sed -i '/#include <ATen\/cuda\/CUDAGeneratorImpl.h>/d; /at::PhiloxCudaState philox_args;/d' flash/flash.h
sed -i '/#include "philox_unpack.cuh"/d; s/auto seed_offset = at::cuda::philox::unpack(params.philox_args);/static_assert(!Is_dropout);/; s/std::get<[01]>(seed_offset)/uint64_t(0)/g' flash/flash_fwd_kernel.h
