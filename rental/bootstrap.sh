#!/usr/bin/env bash
# Runs ON the rented GPU box (rental/remote.sh copies bench/ and rental/ there and calls this).
# Installs torch 2.14 (cu130) + FLA into a venv, records the machine, runs the first-session checks.
set -uo pipefail
cd "$(dirname "$0")/.."

gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr -c 'A-Za-z0-9\n' _)
out="results/$(date +%Y-%m-%d_%H%M)_${gpu}"
mkdir -p "$out"
nvidia-smi -q > "$out/nvidia-smi.txt"
nvidia-smi --query-gpu=name,driver_version,power.limit,power.max_limit,clocks.max.sm,clocks.max.mem,pcie.link.gen.max,pcie.link.width.max \
  --format=csv | tee "$out/gpu.csv"

cuda_major=$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9]*\)\..*/\1/p' | head -1)
if [ "${cuda_major:-0}" -lt 13 ]; then
  echo "Host driver supports CUDA ${cuda_major:-?}; torch 2.14 needs >= 13 (cu130 wheels only). Rent another host." >&2
  exit 1
fi

# Vast's base images keep pip and uv in /venv/main, which non-interactive ssh doesn't activate.
[ -f /venv/main/bin/activate ] && . /venv/main/bin/activate
if command -v uv >/dev/null; then
  uv=$(command -v uv)
else
  python3 -m pip install -q uv 2>/dev/null || python3 -m pip install -q --break-system-packages uv
  uv="$(command -v python3) -m uv"  # absolute python, so it still resolves after the venv below is activated
fi
$uv venv -q --python 3.12 .venv
. .venv/bin/activate
$uv pip install -q torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
$uv pip install -q fla-core==0.5.2 einops packaging numpy  # fla imports packaging but does not declare it
$uv pip install -q "torchao==0.18.*" safetensors tokenizers pyarrow zstandard huggingface_hub pyyaml  # FP8, ckpt, data, CORE
python -c 'import torch, fla; print("torch", torch.__version__, "| cuda", torch.version.cuda, "| fla", fla.__version__, "|",
  torch.cuda.get_device_name(), "sm_%d%d" % torch.cuda.get_device_capability())' | tee "$out/env.txt"

for b in gemm_bench fla_gradcheck attn_bench; do
  echo "== $b"
  python "bench/$b.py" 2>&1 | tee "$out/$b.txt" || echo "!! $b exited non-zero" | tee -a "$out/$b.txt"
done
echo "results in $out"
