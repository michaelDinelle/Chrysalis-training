#!/usr/bin/env bash
# Only disposable fixtures. No training, model loading or contact with the live server.
set -euo pipefail
cd "$(dirname "$0")/.."
root="$PWD"
tmp=$(mktemp -d "$root/.cache/check.XXXXXXXX")
pids=()
cleanup(){
    if (("${#pids[@]}"));then
        kill "${pids[@]}" 2>/dev/null || true
        wait "${pids[@]}" 2>/dev/null || true
    fi
    rm -rf -- "$tmp"
}
trap cleanup EXIT
export CH_DASH_PORT=$((20000+$$%15000)) CH_PLAY_PORT=$((35000+$$%15000))
mkdir -p "$tmp/.cache" "$tmp/logs"
cp lab "$tmp/"
ln -s "$root/.cache/app" "$tmp/.cache/app"
cd "$tmp"
if ./lab run historical-v1 20301225T000000Z-111111 </dev/null >out 2>&1;then exit 1;fi
grep -q 'interactive rental terminal' out
[[ ! -e runs ]]
unset HOURLY_USD
printf '%s' '{"provider":"Example","hourly":0.5,"compute":0.4,"storage":0.1,"secret":"sample"}' | ./lab capture
[[ $(./lab rate) == 0.5 ]]
! grep -q 'secret' .cache/rental.json
./lab dashboard >log 2>&1 & pids+=("$!")
./lab playground >play-log 2>&1 & pids+=("$!")
for i in {1..50};do
    curl -fs "http://127.0.0.1:$CH_DASH_PORT/" >page && curl -fs "http://127.0.0.1:$CH_PLAY_PORT/" >play && break
    sleep .03
done
kill -0 "${pids[@]}"
base="http://127.0.0.1:$CH_DASH_PORT"
api="http://127.0.0.1:$CH_PLAY_PORT"
grep -q main.js page
grep -q play.js play
curl -fsS --compressed "$base/board.wasm" |cmp - .cache/app/board.wasm
curl -fsS --compressed "$base/api/state?cohort=" -o snapshot -D headers
grep -q '"runs":\[\]' snapshot
grep -q '"champion":null' snapshot
! grep -q 'secret' snapshot
tag=$(sed -n 's/^ETag: //p' headers|tr -d '\r')
[[ -n $tag && $(curl -sSo /dev/null -w '%{http_code}' "$base/api/state?cohort=" -H "If-None-Match: $tag") == 304 ]]
[[ $(curl -sSo /dev/null -w '%{http_code}' -X DELETE "$base/api/runs/not-a-run") == 403 ]]
curl -fsS "$api/v1/models" -o models
grep -q '"data":\[\]' models
[[ $(curl -sSo /dev/null -w '%{http_code}' -X POST "$api/v1/completions" -d '{}') == 400 ]]
[[ $(curl -sSo /dev/null -w '%{http_code}' -X POST "$api/v1/completions" -H 'Origin: http://example.test' -d '{}') == 403 ]]
echo "Native HTTP, empty history, private rates, origin and noninteractive launch checks passed"
