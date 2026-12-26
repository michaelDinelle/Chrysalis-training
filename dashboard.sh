set -e
cd dashboard
if [[ ! -x bun ]]; then
../prep-env/bin/python - <<'PY'
import hashlib,requests,zipfile,io
url='https://github.com/oven-sh/bun/releases/download/bun-v1.5.0/'
name='bun-linux-x64.zip'
hashes=requests.get(url+'SHASUMS256.txt',timeout=60).text
raw=requests.get(url+name,timeout=100).content
assert any(x.split()[0]==hashlib.sha256(raw).hexdigest() and name in x for x in hashes.splitlines() if name in x)
open('bun','wb').write(zipfile.ZipFile(io.BytesIO(raw)).read('bun-linux-x64/bun'))
PY
chmod +x bun
fi
./bun install --frozen-lockfile --ignore-scripts
(cd ../playground && ../dashboard/bun install --frozen-lockfile --ignore-scripts)
mkdir -p ../runs
exec ./bun run src/server.ts
