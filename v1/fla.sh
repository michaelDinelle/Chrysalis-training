#!/usr/bin/env bash
# Build Flash Linear Attention 0.5.2 once as native CUDA objects.
# No trainer or model import. No framework or compiler in the runtime.
set -euo pipefail
out=$1
py=${CH_REFERENCE_PREFIX:-$PWD/.venv}
ops="$py/lib/python3.12/site-packages/fla/ops"
test -d "$(dirname "$ops")/../fla_core-0.5.2.dist-info"
test -d "$(dirname "$ops")/../triton-3.8.0.dist-info"
mkdir -p "$out"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# Remove only the dynamic autotuner and heuristic decorators. Pin all
# constexpr values and the 64-token chunk / 128-channel rule explicitly.
compile(){
 local name=$1 file=$2 symbol=$3 warps=$4 stages=$5 sig=$6
 local stem=$out/$name
 awk '/^@triton.heuristics/{skip=1} /^@triton.jit/{skip=0} !skip{print}' "$ops/$file.py" > "$stem.py"
 "$py/bin/python" -B -m triton.tools.compile "$stem.py" -n "$symbol" -s "$sig" \
     -w "$warps" -ns "$stages" -g 'gx,gy,gz' -on "$name" -o "$stem"
 local c=("$stem".*.c)
 test "${#c[@]}" = 1
 # Export a simple stable driver ABI. The launcher supplies the grid so
 # ragged document counts require no specialization at training time.
 sed -E -e 's/\bdo\b/dout/g;s/double scale/float scale/g' -e "s/${name}_[a-zA-Z0-9]+_[a-zA-Z0-9]*/${name}/g" \
   -e 's/\(CUstream stream, /(CUstream stream, int gx, int gy, int gz, /' \
   "${c[0]}" >"$stem.c"
 awk '/int shared =/{if($4+0>101376)exit 1}' "$stem.c"
 grep '^CUresult ' "$stem.c"|sed 's/ {$/;/' >"$stem.h"
 gcc -include stdlib.h -O3 -fPIC -I"${CUDA:-/usr/local/cuda}"/include -c "$stem.c" -o "$stem.o"
 printf '%s\n' "$name"
}
b='*bf16:16'; f='*fp32:16'; ix='*i64:16'; nil='*i8'
gen(){
 case $1 in
 scan) compile fl_scan utils/cumsum chunk_local_cumsum_scalar_kernel 1 3 "$b,$f,fp32,$ix,$ix,i32,1,4,64,0,1,1,0";;
 reverse) compile fl_rev utils/cumsum chunk_local_cumsum_scalar_kernel 1 3 "$f,$b,fp32,$ix,$ix,i32,1,4,64,1,0,1,0";;
 solve) compile fl_solve gated_delta_rule/chunk_fwd chunk_gated_delta_rule_fwd_kkt_solve_kernel 1 3 "$b,$f,$b,$b,$ix,$ix,i32,4,4,128,64,16,64,1,1";;
 wy) compile fl_wy gated_delta_rule/wy_fast recompute_w_u_fwd_kernel 2 2 "$b,$b,$b,$b,$b,$b,$f,$ix,$ix,i32,4,4,128,128,64,64,64,1,1";;
 h) compile fl_h common/chunk_delta_h chunk_gated_delta_rule_fwd_kernel_h_blockdim64 4 3 "$b,$b,$b,$b,$f,$nil,$b,$f,$nil,$ix,$ix,i32,4,4,128,128,64,32,1,0,1,0,1,0,1";;
 o) compile fl_o common/chunk_o chunk_fwd_kernel_o 4 3 "$b,$b,$b,$b,$f,$nil,$b,$ix,$ix,fp32,i32,4,4,128,128,64,64,64,1,0,0,1";;
 dv) compile fl_dv common/chunk_o chunk_bwd_kernel_dv_local 4 3 "$b,$b,$f,$nil,$nil,$b,$b,$ix,$ix,fp32,i32,4,4,128,128,64,64,64,1,0,0,1";;
 dh) compile fl_dh common/chunk_delta_h chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64 4 2 "$b,$b,$b,$f,$nil,$nil,$f,$b,$b,$b,$b,$ix,$ix,fp32,i32,4,4,128,128,64,32,1,0,1,0,0,1";;
 dq) compile fl_dq common/chunk_o chunk_bwd_kernel_dqkwg 4 2 "$b,$b,$b,$f,$nil,$b,$b,$b,$b,$b,$b,$b,$f,$ix,$ix,fp32,1,i32,4,4,128,128,64,64,64,1,0,1,0,1";;
 dwy) compile fl_dwy gated_delta_rule/wy_fast prepare_wy_repr_bwd_kernel 4 2 "$b,$b,$b,$f,$b,$b,$b,$b,$b,$b,$f,$ix,$ix,i32,4,4,128,128,64,64,64,1,1";;
 esac
}
pids=()
for k in scan reverse solve wy h o dv dh dq dwy;do
 gen "$k" &
 pids+=($!)
 if ((${#pids[@]}>=3));then wait "${pids[0]}"; pids=("${pids[@]:1}");fi
done
for pid in "${pids[@]}";do wait "$pid";done
cat "$out"/fl_{scan,rev,h,o,solve,wy,dh,dq,dv,dwy}.h >"$out/fla.h"
ar rcs "$out/fla.a" "$out"/fl_*.o
