#!/usr/bin/env bash
# Native listeners are loopback only. They never start a GPU job on boot.
set -euo pipefail
cd "$(dirname "$0")"
[[ -x lab && -s .cache/app/board.wasm ]] || make app
mkdir -p logs runs
case ${1:-dashboard} in
    dashboard)
        exec ./lab dashboard --telemetry ;;
    playground)
        CH_PLAY_PORT=8687 ./lab playground &
        api=$!
        ./lab playground &
        web=$!
        trap 'kill "$api" "$web" 2>/dev/null || true; wait || true' EXIT
        trap 'exit 0' TERM INT HUP
        wait -n "$api" "$web" ;;
    *) echo 'Usage: dashboard.sh [dashboard|playground]' >&2;exit 2 ;;
esac
