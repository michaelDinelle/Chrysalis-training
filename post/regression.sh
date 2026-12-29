#!/usr/bin/env bash
# CPU-only checks of the shipped V4.1 and V5 generators and graders.
# Isolate the pure definitions from the training FFI and protected data.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
printf '%s\n' 'Package {name:"lab",toolchain:"0.0.23"}' > "$tmp/package.blood"
{
    cat post/environment.blood
    sed -n '/^fn chat_turn(/p; /^const PAIRS:/p; /^const CAP_N:/p; /^const CAP_DEV:/p' post/points.blood
    sed -n '/^fn letter(/,/^}/p' post/screen.blood
    sed -n '/^fn draw_word(/,/^}/p' post/practice.blood
    sed -n '/^struct RequestPair /,/^@derive/{ /^@derive/!p; }' post/instruction.blood
    sed -n '/^fn cap_goal(/,/^}/p' post/capability.blood
    sed -n '/^test "public regression pairs /,/^}/p' post/post_tests.blood
    sed -n '/^test "public regression cap5 /,/^}/p' post/v5_tests.blood
} > "$tmp/regression.blood"
grep -q '^test "public regression pairs ' "$tmp/regression.blood" || exit 1
grep -q '^test "public regression cap5 ' "$tmp/regression.blood" || exit 1
(cd "$tmp"; blood test --engine native)
