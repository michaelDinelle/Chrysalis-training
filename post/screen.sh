#!/usr/bin/env bash
# Build a release-only exclusion map and independently verify each span, with no GPU work.
set -euo pipefail
cd "$(dirname "$0")"/..
./lab verify
test -s .cache/post/prompts.tsv
mkdir -p .cache/post/{omissions,audits}
find data/v4 -mindepth 1 -maxdepth 1 -type d -printf "%f\n" | sort | xargs -n1 -P4 bash -ec '
set -o pipefail
key=$1
if [[ ! -d ".cache/post/omissions/$key" ]];then
    nice -n 15 ./lab screen "$key" | tee ".cache/post/audits/$key.fresh"
else
    nice -n 15 ./lab inspect-fresh "$key" | tee ".cache/post/audits/$key.fresh"
fi
if [[ -d data/train/$key ]];then
    nice -n 15 ./lab inspect-original "$key" | tee ".cache/post/audits/$key.original"
fi
nice -n 15 ./lab inspect-screen "$key" | tee ".cache/post/audits/$key.clean"
' screen-pass
test "$(find .cache/post/audits -name '*.clean' -size +0c|wc -l)" = 20
./lab verify
