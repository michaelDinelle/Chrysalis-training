#!/usr/bin/env bash
# The dashboard and inference API share the same loopback listener.
set -euo pipefail
cd "$(dirname "$0")"
[[ -x lab && -s .cache/app/board.wasm ]] || make app
mkdir -p logs runs
exec ./lab dashboard --telemetry
