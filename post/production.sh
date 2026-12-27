#!/usr/bin/env bash
# Host setup and evidence checks only. This script cannot submit a training job.
set -euo pipefail
cd "$(dirname "$0")/.."
q=$PWD/.cache/production
mkdir -p "$q"
exec 7<>"$q/gate.lock";flock -nx 7
worker(){
    env -i PATH=/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin LC_ALL=C.UTF-8 HOME="$HOME" \
        LD_LIBRARY_PATH="$PWD/lib/v1:/usr/local/cuda/lib64" .cache/app/tune "$@"
}
inventory(){
    worker reserve
    if [[ ! -d "$q/extra" || $(find "$q/extra" -mindepth 1 -maxdepth 1 -type d ! -name '*.pending'|wc -l) != 20 ]];then ./lab stock;fi
    mkdir -p "$q"/{omissions,audits}
    for pool in "$q"/extra/*;do
        key=${pool##*/}
        if [[ ! -d "$q/omissions/$key" ]];then ./lab screen-supply "$key" >"$q/audits/$key.source";fi
        if [[ ! -s "$q/audits/$key.clean" ]];then
            ./lab check-supply "$key" >"$q/audits/$key.clean.new"
            grep -q 'masked=0$' "$q/audits/$key.clean.new"
            mv "$q/audits/$key.clean.new" "$q/audits/$key.clean"
        fi
    done
}
compare_session(){
    for f in .cache/app/tune lib/v1/libchcuda.so post/base.env post/run.sh post/production.sh;do cmp "$f" "$q/approved/${f##*/}";done
    for f in batches dry-run supply;do cmp "$q/$f" "$q/approved/$f";done
    grep -q '^eligible=20000000000 ' "$q/dry-run"
    cmp lib/v1/libchcuda.so .cache/v1-parity/libchcuda.so
}
space(){
    # Ten 1.40 GB snapshots. Three full generations during atomic exchange
    # including optimizer, averaging buffers and a 2 GB staging margin.
    local free need
    free=$(df -PB1 . | awk 'END{print $4}')
    need=$((10*1400000000+3*3550000000+2000000000))
    if [[ ${1:-0} == 1 ]];then need=5500000000;fi
    printf 'disk_free=%s minimum_bytes=%s\n' "$free" "$need"
    (( free >= need )) || { echo 'Insufficient storage for a verified recovery and milestones' >&2;exit 1; }
}
case "${1:-}" in
    prepare)
        ./lab verify
        inventory
        ./lab audit-stock
        ./lab seal-stock
        ;;
    dry-run)
        [[ -x .cache/app/tune && -f "$q/protected/required" ]]
        cmp lib/v1/libchcuda.so .cache/v1-parity/libchcuda.so
        ./lab verify
        ./lab verify-stock
        ./lab check-original
        ./lab check-holdout
        ./lab audit
        space
        worker dry-run | tee "$q/dry-run.pending"
        grep -q '^eligible=20000000000 ' "$q/dry-run.pending"
        test "$(wc -l < "$q/supply")" = 73
        mv "$q/dry-run.pending" "$q/dry-run"
        stage=$(mktemp -d "$q/approved.XXXXXX")
        cp .cache/app/tune lib/v1/libchcuda.so post/base.env post/run.sh post/production.sh "$q"/{batches,dry-run,supply} "$stage/"
        if [[ -d "$q/approved" ]];then mv "$q/approved" "$stage/prior";fi
        mv "$stage" "$q/approved"
        compare_session
        ./lab rate
        echo 'PASS · rehearsal only · no model updates'
        ;;
    check)
        compare_session
        ./lab verify
        ./lab verify-stock
        space "${2:-0}"
        ;;
    *) echo 'usage: bash post/production.sh prepare | dry-run | check' >&2;exit 2;;
esac
