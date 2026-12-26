#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs runs sessions
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
if [[ ! -x .venv/bin/python ]]; then bash prep/install.sh; fi
if [[ ! -d data/train ]]; then
  bash prep/prepare.sh
  prep-env/bin/python - <<'PY'
import json
from pathlib import Path
names=json.load(open('plan.json'))
assert len(names)==20
meta={n:json.loads(Path('packed',n,'meta.json').read_text()) for n in names}
for n in names:Path('packed',n,'meta.json').unlink()
Path('sources.json').write_text(json.dumps(meta,indent=1))
Path('packed').rename('data/train')
PY
fi
sha256sum --quiet -c fixed.sha256
