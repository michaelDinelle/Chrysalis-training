#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs runs data
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

if [[ ! -x .venv/bin/python ]]; then
  sed -i "s|http:|https:|g" /etc/apt/sources.list.d/ubuntu.sources
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install --no-install-recommends -y -qq ca-certificates python3-dev python3-venv build-essential >/tmp/pkg.log
  python3.12 -m venv .venv
  .venv/bin/pip install -q uv==0.14.0
  export UV_NO_CACHE=1
  .venv/bin/uv pip install --python .venv/bin/python torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
  .venv/bin/uv pip install --python .venv/bin/python fla-core==0.5.2 einops==0.8.2 numpy==2.5.5 pyyaml==6.0.5 jinja2==3.1.6 safetensors==0.8.0 tokenizers==0.22.2 triton==3.8.0
  .venv/bin/uv pip check
fi

if [[ ! -e data/train ]]; then
  .venv/bin/uv pip install --python .venv/bin/python --no-cache pyarrow==27.0.0 zstandard==0.26.0 requests==2.34.2
  RAYON_NUM_THREADS=3 .venv/bin/python -B -u -m prep.build
fi

.venv/bin/python -B -c 'from pathlib import Path; from prep.sources import inputs; inputs(Path.cwd())'
echo "Prepared inputs available"
