#!/usr/bin/env bash
# Run from the checkout root on the Ubuntu 24.04 x86_64 CUDA 13.0 rental image.
# Use the image's signed Ubuntu and NVIDIA apt sources. Never install a driver.
set -euo pipefail
[[ $# == 0 || ( $# == 1 && $1 == --references ) ]] || { echo 'Usage: bash box.sh [--references]' >&2; exit 1; }
export LC_ALL=C DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=l BLOOD_TOOLCHAIN=local
die() { echo "$*" >&2; exit 1; }
. /etc/os-release
[[ $ID == ubuntu && $VERSION_ID == 24.04 && $(dpkg --print-architecture) == amd64 ]] ||
    die "This setup targets Ubuntu 24.04 amd64."
[[ -d dashboard && ! -L dashboard && ! -L .cache ]] || die "Run from the checkout root."

nccl=2.28.9-1+cuda13.0
packages=(git libzstd1 ca-certificates curl unzip zlib1g-dev make g++ clang cuda-nvcc-13-0 cuda-cccl-13-0
    cuda-cudart-dev-13-0 libcublas-dev-13-0 cuda-nvrtc-13-0 libnvjitlink-13-0
    libnccl2=$nccl libnccl-dev=$nccl)
if [[ ${1:-} == --references ]]; then packages+=(python3-dev python3-venv build-essential);fi
missing=()
for p in "${packages[@]}"; do
    current=$(dpkg-query -W -f='${db:Status-Status} ${Version}' "${p%%=*}" 2>/dev/null || :)
    if [[ $current != installed\ * ]]; then missing+=("$p")
    elif [[ $p == *=* && $current != "installed ${p#*=}" ]]; then
        die "$p required, found $current. Refusing to replace installed libraries."
    fi
done
if (( ${#missing[@]} )); then
    (( EUID == 0 )) || die "Run setup as root to install ${missing[*]}"
    apt=(apt-get -o APT::Get::AllowUnauthenticated=false -o Acquire::AllowInsecureRepositories=false)
    "${apt[@]}" -o APT::Update::Error-Mode=any update
    args=(--no-install-recommends --no-upgrade --no-remove install "${missing[@]}")
    plan=$("${apt[@]}" -s "${args[@]}")
    grep -Eq '^0 upgraded, [0-9]+ newly installed, 0 to remove' <<<"$plan" ||
        die "Refusing package changes beyond installing missing dependencies."
    if grep -Eq '^Inst (nvidia-|cuda-(compat|drivers)|linux-(image|modules))' <<<"$plan"; then
        die "Refusing driver changes."
    fi
    "${apt[@]}" -y "${args[@]}"
fi

tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
verify() { printf '%s  %s\n' "$1" "$2" | sha256sum --check --status - || die "Digest mismatch: $2"; }
download() {
    curl -qfsSL --proto '=https' --proto-redir '=https' --retry 3 --max-time 180 "$1" -o "$2"
    verify "$3" "$2"
}

blood="$PWD/.cache/blood"
archive=blood-0.0.23-linux-x86_64.tar.gz
digest=22bc7b4896607dfc0d69dab91db54416b94367b81646e77d12054f682866ec9a
if [[ ! -x $blood/bin/blood ]]; then
    mkdir -p .cache
    download https://raw.githubusercontent.com/anomalyco/blood/f3fc22cb0beab5bef698feaf274a7d472deb61af/tools/install/install.sh \
        "$tmp/blood.sh" efcfc001edd1fe2ca77705a0efbed7b780ce7efc7516ed6d64ec13699e1c6fc3
    download "https://github.com/anomalyco/blood/releases/download/v0.0.23/$archive" "$tmp/$archive" "$digest"
    printf '%s  %s\n' "$digest" "$archive" >"$tmp/SHA256SUMS.txt"
    sh "$tmp/blood.sh" --root "$blood" --version 0.0.23 --archive "$tmp/$archive" --checksums "$tmp/SHA256SUMS.txt"
fi
verify 94a976eface5c6d2aa6e47ecc67791e0efbd041c6cc01b56c430428855e3d654 "$blood/bin/blood"
if [[ ! -e dashboard/bun && ! -L dashboard/bun ]]; then
    download https://github.com/oven-sh/bun/releases/download/bun-v1.5.0/bun-linux-x64.zip \
        "$tmp/bun.zip" a88270d43012c3dd0bf41f1977af753851c383b179c889ae1dba822c43533b8e
    unzip -p "$tmp/bun.zip" bun-linux-x64/bun >"$tmp/bun"
    install -m 755 "$tmp/bun" dashboard/bun
fi
verify 323303f7f3d43ff465f76d452a6a3a4a95c1493f76a4441b3f819f9a4e197f63 dashboard/bun
"$blood/bin/blood" --version
bun=$(dashboard/bun --version)
[[ $bun == 1.5.0 ]] || die "Expected Bun 1.5.0"
printf 'Bun %s\n' "$bun"

# Setup never starts training.
for sub in dashboard playground prep; do
    (cd "$sub" && ../dashboard/bun install --frozen-lockfile --ignore-scripts)
done
export PATH="$PWD/.cache/blood/bin:/usr/local/cuda/bin:$PATH"
(cd prep/packing && blood build packing --emit cdylib --release -o ../../.cache/pack.so)
if [[ ! -d data/train ]]; then
    CH_PACK_LIB=$PWD/.cache/pack.so dashboard/bun prep/build.mjs --prepare
fi
dashboard/bun prep/build.mjs --verify
[[ -s data/eval.bin ]] || dashboard/bun prep/prepare.mjs data/eval.bin
mkdir -p logs runs
make -j${JOBS:-3}

# A V4 campaign requires the much larger, explicitly requested make stream.
# A small historical pack must never be sealed as a fresh-data cohort.
if [[ -d .cache/protocol-fresh-60-v4 ]]; then
    dashboard/bun dashboard/src/trial.ts verify
else
    echo "V4 inputs not active. Run make stream to build and verify them."
fi

# Historical engines live only in the pinned source snapshots. This optional
# compatibility step prepares the original software without invoking a trainer.
if [[ ${1:-} == --references ]]; then
    for pin in 370a366 87dce62 4880eff;do
        git cat-file -e "$pin^{commit}" || die "Fetch the full project history for the reference engines."
    done
    if [[ ! -x .venv/bin/python ]];then
        python3.12 -m venv .venv
        .venv/bin/pip install -q uv==0.14.0
        export UV_NO_CACHE=1
        .venv/bin/uv pip install --python .venv/bin/python torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
        .venv/bin/uv pip install --python .venv/bin/python fla-core==0.5.2 einops==0.8.2 numpy==2.5.5 pyyaml==6.0.5 \
          jinja2==3.1.6 safetensors==0.8.0 tokenizers==0.22.2 triton==3.8.0
        .venv/bin/uv pip check
    fi
    nano="$PWD/.cache/nanochat-d6"
    if [[ ! -s $nano/src/scripts/clocked.py ]];then
        [[ ! -e $nano ]] || die "Incomplete d6 source. Preserve the old cache before rebuilding."
        mkdir -p "$tmp/legacy" "$tmp/d6/src"
        git archive 4880eff compare.py series.py chrysalis | tar -xf - -C "$tmp/legacy"
        curl -qfsSL --proto '=https' --proto-redir '=https' --retry 3 \
          https://codeload.github.com/karpathy/nanochat/tar.gz/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd \
          | tar -xz --strip-components=1 --no-same-owner -C "$tmp/d6/src"
        pip=(.venv/bin/uv pip install --no-cache --python .venv/bin/python --target "$tmp/d6/deps")
        "${pip[@]}" --no-deps rustbpe==0.1.0 tiktoken==0.11.0 pyarrow==21.0.0 psutil==7.1.0
        "${pip[@]}" requests==2.32.5 wandb==0.21.3
        PYTHONPATH="$tmp/legacy" .venv/bin/python -B -c '
import sys, compare
from pathlib import Path
src=Path(sys.argv[1])
gpt=src/"nanochat/gpt.py"
gpt.write_text(compare.packed_gpt(gpt.read_text()))
(src/"scripts/clocked.py").write_text(compare.timed_trainer((src/"scripts/base_train.py").read_text()))
' "$tmp/d6/src"
        mv "$tmp/d6" "$nano"
    fi
fi
