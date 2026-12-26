set -euo pipefail
test ! -e data/train
mkdir -p logs data
test -x prep-env/bin/python || .venv/bin/uv venv prep-env --python python3.12
.venv/bin/uv pip install --python prep-env/bin/python --no-cache numpy==2.5.5 pyarrow==27.0.0 zstandard==0.26.0 requests==2.34.2 tokenizers==0.22.2 pyyaml==6.0.5
PACK_DIR=$(mktemp -d data/.pack-XXXXXXXX)
export PACK_DIR RAYON_NUM_THREADS=3
trap 'rm -rf -- "$PACK_DIR"' EXIT
prep-env/bin/python -c 'import os,numpy as np; from prep.data import eval_ngrams; np.save(os.path.join(os.environ["PACK_DIR"],"overlap.npy"),eval_ngrams())'
workers=()
for names in 'climbmix reason_ncode nemo_mc' 'dclm reason_web reason_omi2' 'code code_py tpt' 'finepdfs ufw_qa reason_stem' 'finephrase_math finephrase_faq finephrase_tutorial finephrase_table' 'math nemo_gen nemo_fact reason_nmath'; do
  prep-env/bin/python -u -m prep.build $names >"logs/${names%% *}.log" 2>&1 &
  workers+=("$!")
done
failed=0
for pid in "${workers[@]}"; do wait "$pid" || failed=1; done
test "$failed" = 0
prep-env/bin/python - <<'PY'
import os
from pathlib import Path
from prep.verify import inputs
train = Path(os.environ["PACK_DIR"]) / "train"
inputs(Path.cwd(), train)
if Path("data/train").exists():
    raise FileExistsError("data/train")
train.rename("data/train")
PY
