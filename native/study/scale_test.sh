#!/usr/bin/env bash
# run in an empty, private scratch directory, only synthetic fixtures
set -euo pipefail
umask 077
ulimit -c 0
export LD_LIBRARY_PATH="$PWD:/usr/local/cuda/lib64:/usr/lib/x86_64-linux-gnu"
export CH_DATA="$PWD/rows" CH_EXCLUSIONS="$PWD/masks" LC_ALL=C
export DIST_TIMEOUT_S=55 V3_BAG=1 CH_COPY=0 CH_WIDTH=256 CH_FF=1088 CH_LAYERS=12 CH_HD=64
export CH_SECONDS=300 CH_GRAPH=1 CH_K=12288 CH_ROWS=8 CH_INNER=1 CH_FP4=0 CH_PROFILE=0
export CH_OPT=0 CH_LR=.0012 CH_CLIP=.5 CH_WD=1.2 CH_EMBED_LR=.045 CH_HEAD_LR=.0038
export CH_LEX_BITS=0 CH_SENSE=0 CH_HSEQ=0 CH_SPLIT=0 CH_PLE=0 CH_SMOOTH=0 CH_HARMONIC=0
export CH_MOE_WIDTH=512 CH_MOE_K=2 NCCL_DEBUG=WARN OMP_NUM_THREADS=1
ldd -r ./scale | grep -E 'chcuda|nccl|cublas|not found|undefined' || :
[[ ! -e rows && ! -e masks ]]
./scale fixture <pools
test "$(find rows -type f|wc -l)" = 72
echo "Synthetic data ready"
if [[ ${1:-} = generate ]];then exit 0;fi
devices=$(nvidia-smi --query-gpu=name --format=csv,noheader|grep -cx 'NVIDIA GeForce RTX 5090')
[[ $devices -eq 8 || ( ${1:-} = local && $devices -eq 1 ) ]]
nvidia-smi topo -m |head -12
stage(){
    local label=$1 n=$2 mode=$3 parent="$PWD/$1-$2" i
    local job="$parent-$mode"
    mkdir "$job"
    export CH_OUT="$job" CH_RESUME="$parent-start" WORLD_SIZE=$n DIST_DIR=$job
    local pids=() ret=0
    for ((i=0;i<n;i++)); do
        RANK=$i LOCAL_RANK=$i timeout -k 4s 120s ./scale "$mode" >"$job/$i.log" 2>&1 &
        pids+=("$!")
    done
    for p in "${pids[@]}";do wait "$p" || ret=1;done
    if ((ret));then
        echo "FAILED $label $n $mode";tail -6 "$job/0.log" |cut -c1-244
        if [[ -s $job/1.log ]];then tail -5 "$job/1.log" |cut -c1-244;fi
        return 1
    fi
    [[ -s $job/final/model && -s $job/final/exposure ]]
    local params=$(sed -n 's/.* P=\([0-9]*\) .*/\1/p' "$job/0.log"|tail -1)
    [[ $params =~ ^[1-9][0-9]+$ ]]
    echo "$label $(grep -E '^world=' "$job/0.log"|tail -1)"
    head -c128 "$job/final/exposure"
    if [[ $mode == resume ]];then
        echo "resume: $(./scale compare "$parent-start/final/model" "$job/final/model" "$params")"
        if cmp -s "$job/final/model" "$parent-start/final/model" && cmp -s "$job/final/exposure" "$parent-start/final/exposure";then echo "resume byte-identical";fi
        ref="$parent-start"
    elif ((n>1));then
        ref="$PWD/$label-1-start"
        echo "gradient-vs1: $(./scale compare "$ref/gradient" "$job/gradient" "$params")"
        echo "vs1: $(./scale compare "$ref/final/model" "$job/final/model" "$params")"
        cmp "$ref/resume/sampler" "$job/resume/sampler"
    else return 0
    fi
    awk '$1=="tick"{print $2,$3,$4}' "$ref/0.log" > "$job/prior"
    awk -v want="$([[ $mode == resume ]]&& echo 16 || echo 32)" 'NR==FNR{v[$1]=$2;g[$1]=$3;next}
        $1=="tick"{if(!($2 in v))exit 2;d=v[$2]-$3;if(d<0)d=-d;if(d>m)m=d;k=g[$2]-$4;if(k<0)k=-k;if(k>s)s=k;if($2==0)print "initial_loss_gap",d,"initial_norm_gap",k;n++}
        END{if(n!=want)exit 1; print "steps",n,"max_loss_gap",m+0,"max_norm_gap",s+0}' "$job/prior" "$job/0.log"
}
for label in dense sparse;do
    if [[ $label == dense ]];then export CH_EXPERTS=0;else export CH_EXPERTS=8;fi
    stage "$label" 1 start
    if [[ $devices == 8 ]];then
        stage "$label" 2 start
        stage "$label" 8 start
    fi
    stage "$label" "$devices" resume
done
echo SYNTHETIC_COMPLETE
