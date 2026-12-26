set -e
sed -i "s|http:|https:|g" /etc/apt/sources.list.d/ubuntu.sources
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install --no-install-recommends -y -qq ca-certificates python3-dev python3-venv build-essential >/tmp/pkg.log
python3 -m venv .venv
.venv/bin/pip install -q uv
export UV_NO_CACHE=1
.venv/bin/uv pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
.venv/bin/uv pip install fla-core==0.5.2 einops numpy pyyaml jinja2 safetensors tokenizers==0.22.2
df -h .
.venv/bin/uv pip check
.venv/bin/uv pip freeze >freeze.txt
