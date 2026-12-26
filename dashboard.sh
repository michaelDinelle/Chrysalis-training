#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/dashboard"
if [[ ! -x ./bun ]]; then
  tmp=$(mktemp -d)
  trap 'rm -rf -- "$tmp"' EXIT
  curl -fsSL --retry 3 https://github.com/oven-sh/bun/releases/download/bun-v1.5.0/bun-linux-x64.zip -o "$tmp/bun.zip"
  (
    cd "$tmp"
    echo 'a88270d43012c3dd0bf41f1977af753851c383b179c889ae1dba822c43533b8e  bun.zip' | sha256sum -c -
    cmake -E tar xf bun.zip bun-linux-x64/bun
  )
  install -m 755 "$tmp/bun-linux-x64/bun" ./bun
  rm -rf -- "$tmp"
  trap - EXIT
fi
./bun install --frozen-lockfile --ignore-scripts
(cd ../playground && ../dashboard/bun install --frozen-lockfile --ignore-scripts)
mkdir -p ../runs ../logs
exec ./bun run src/server.ts
