#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs runs
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
if [[ ! -x .venv/bin/python ]]; then bash prep/install.sh; fi
if [[ ! -d data/train ]]; then bash prep/prepare.sh; fi
.venv/bin/python -B -m prep.verify
