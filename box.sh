#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
host=$1 port=$2
echo "$host $port" > .box
box() { ssh -p "$port" -o ConnectTimeout=15 "$host" "$@"; }
box 'command -v rsync >/dev/null || (apt-get update -qq && apt-get install -y -qq rsync >/dev/null); mkdir -p chrysalis/data'
box 'cuda=$(nvidia-smi | sed -n "s/.*CUDA Version: \([0-9]*\)\..*/\1/p" | head -1)
  [ "${cuda:-0}" -ge 13 ] || { echo "the host driver supports CUDA ${cuda:-?}; torch 2.14 needs 13 or newer"; exit 1; }
  cd chrysalis && [ -x .venv/bin/python ] && exit 0
  command -v uv >/dev/null || python3 -m pip install -q uv 2>/dev/null || python3 -m pip install -q --break-system-packages uv
  python3 -m uv venv -q --python 3.12 .venv
  python3 -m uv pip install -q --python .venv/bin/python torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
  python3 -m uv pip install -q --python .venv/bin/python fla-core==0.5.2 einops numpy safetensors tokenizers'
box 'test -d chrysalis/data/train' || rsync -a --partial -e "ssh -p $port" data/train/ "$host":chrysalis/data/train/
echo "box ready: $host -p $port"
