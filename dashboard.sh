set -euo pipefail
cd "$(dirname "$0")/dashboard"
if [[ ! -x bun ]]; then
python3 - <<'PY'
import hashlib, zipfile, io
from urllib.request import urlopen
url='https://github.com/oven-sh/bun/releases/download/bun-v1.5.0/'
name='bun-linux-x64.zip'
hashes=urlopen(url+'SHASUMS256.txt',timeout=60).read().decode()
raw=urlopen(url+name,timeout=100).read()
assert any(x.split()[0]==hashlib.sha256(raw).hexdigest() and name in x for x in hashes.splitlines() if name in x)
open('bun','wb').write(zipfile.ZipFile(io.BytesIO(raw)).read('bun-linux-x64/bun'))
PY
chmod +x bun
fi
./bun install --frozen-lockfile --ignore-scripts
(cd ../playground && ../dashboard/bun install --frozen-lockfile --ignore-scripts)
mkdir -p ../runs ../logs
exec ./bun run src/server.ts
