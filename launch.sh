#!/usr/bin/env bash
# ./launch.sh GPUS_PER_NODE program [args...]
# On each node set NNODES, NODE_RANK and DIST_DIR=/shared/<fresh-job-dir>.
set -euo pipefail
n=${1:-}; nodes=${NNODES:-1}; node=${NODE_RANK:-0}
if [[ $# -lt 2 || ! $n =~ ^[1-9][0-9]{0,2}$ || ! $nodes =~ ^[1-9][0-9]{0,2}$ || ! $node =~ ^(0|[1-9][0-9]{0,2})$ ]] || ((node>=nodes)); then
    echo "Usage: NNODES=1 NODE_RANK=0 $0 GPUS_PER_NODE program [args...]" >&2; exit 2
fi
shift
export WORLD_SIZE=$((n*nodes))
case $WORLD_SIZE in
    1|2|4|8|16) ;;
    *) echo "Training loader supports 1, 2, 4, 8 or 16 ranks" >&2; exit 2 ;;
esac
if (( WORLD_SIZE==1 )); then
    export RANK=0 LOCAL_RANK=0
    exec "$@"
fi
umask 077
if (( nodes==1 )); then
    DIST_DIR=$(mktemp -d "${TMPDIR:-/tmp}/chrysalis.XXXXXXXX")
else
    : "${DIST_DIR:?Set a unique shared directory path for each multi-node launch}"
    [[ $DIST_DIR == /* ]] || { echo "DIST_DIR must be absolute" >&2; exit 2; }
    if ((node==0)); then mkdir -m 700 -- "$DIST_DIR"; fi
fi
export DIST_DIR
declare -A live=()
watcher=
finish() {
    local status=$?
    trap - EXIT INT TERM HUP
    if ((status && nodes>1)); then (set -C; : > "$DIST_DIR/abort") 2>/dev/null || true; fi
    if [[ -n $watcher ]]; then kill "$watcher" 2>/dev/null || true; fi
    if ((${#live[@]})); then
        kill -TERM "${!live[@]}" 2>/dev/null || true
        sleep 0.25
        kill -KILL "${!live[@]}" 2>/dev/null || true
    fi
    wait 2>/dev/null || true
    if ((nodes==1 || (node==0 && status==0))); then
        rm -f -- "$DIST_DIR/id" "$DIST_DIR/new"
        rmdir -- "$DIST_DIR" 2>/dev/null || true
    fi
    exit "$status"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP
if ((nodes>1)); then
    (while [[ ! -f "$DIST_DIR/abort" ]]; do sleep 0.5; done; exit 1) &
    watcher=$!
fi
for ((local=0;local<n;local++)); do
    RANK=$((node*n+local)) LOCAL_RANK=$local "$@" &
    live[$!]=$local
done
while ((${#live[@]})); do
    if wait -n -p ended; then
        unset 'live[$ended]'
    else
        code=$?
        if [[ -n ${ended:-} ]]; then unset 'live[$ended]'; fi
        echo "node $node: worker failed with status $code" >&2
        exit "$code"
    fi
done
