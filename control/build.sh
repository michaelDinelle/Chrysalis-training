#!/usr/bin/env bash
# Build the native services and the integrated browser app in an isolated
# Blood workspace. This target cannot start a trainer, evaluator or server.
set -euo pipefail
cd "$(dirname "$0")/.."
root="$PWD"
export PATH="$root/.cache/build-tools:$root/.cache/blood/bin:$PATH" BLOOD_TOOLCHAIN=local BLOOD_STD_STORE=0
export BLOOD_WASM_LD="${BLOOD_WASM_LD:-$(command -v wasm-ld-18 || command -v wasm-ld)}"
sdk=f3fc22cb0beab5bef698feaf274a7d472deb61af
digest=c60354962c04f70e8a442c07977edf244d5383e2d626469df023f9e4fc55b4f9
build="$root/.cache/stack"
mkdir -p "$build"
exec 9>"$build/build.lock"; flock 9
if [[ ! -s "$build/pkg/ui/web/js/window.js" || ! -s "$build/UNICODE-LICENSE.txt" ]];then
    archive="$root/.cache/blood-sdk.tgz"
    if [[ ! -s "$archive" ]];then
        curl -qfsSL --proto '=https' --proto-redir '=https' --retry 3 \
            "https://codeload.github.com/anomalyco/blood/tar.gz/$sdk" -o "$archive.part"
        mv "$archive.part" "$archive"
    fi
    printf '%s  %s\n' "$digest" "$archive"|sha256sum -c --status
    tar -xzf "$archive" --strip-components=1 --no-same-owner -C "$build" \
        "blood-$sdk"/{std,LICENSE,THIRD-PARTY-NOTICES.md,UNICODE-LICENSE.txt,tools/ui-preview} \
        "blood-$sdk"/pkg/{verify,abi,ui,html,http,tls,schedule,snappy,parquet,regex}
fi
cd "$build"
cat >workspace.blood <<'WORK'
Workspace {
    members: [
        "std","pkg/verify","pkg/abi","pkg/html","pkg/ui","pkg/ui/tokens","pkg/ui/authority",
        "pkg/ui/doc","pkg/ui/handoff","pkg/ui/render_plan","pkg/ui/web","pkg/board",
        "pkg/http","pkg/tls","pkg/tls/io","pkg/schedule","pkg/snappy","pkg/parquet","pkg/regex",
        "pkg/packing","pkg/lab","pkg/worker","pkg/tune"
    ]
}
WORK
for pkg in lab board packing worker tune;do
    mkdir -p "pkg/$pkg"
    rm -f "pkg/$pkg/"*.blood
done
cp "$root/control/"*.blood "$root/post/"*.blood pkg/lab/
cp "$root/post/worker/"*.blood pkg/tune/
for file in "$root/prep/"*.blood;do
    if [[ $file == */columns.blood ]];then cp "$file" pkg/parquet/chrysalis.blood;else cp "$file" pkg/lab/;fi
done
cp "$root/dashboard/"*.blood pkg/board/
# One UI build identifier for the compiled reader and its matching assets.
# It is never an experiment identifier or part of results.tsv.
view=$(cat "$root/dashboard/"*.{blood,css,html,js} "$root/post/points.blood" "$root/control/"*.blood "$root/control/build.sh" | cksum | cut -d' ' -f1)
sed -i "s/UI_BUILD:str=\"development\"/UI_BUILD:str=\"$view\"/" pkg/lab/board.blood
# One wire type is shared by the native reader and WebAssembly consumer.
sed 's/^namespace lab/namespace board/' "$root/post/points.blood" >pkg/board/points.blood
cp "$root/dashboard/worker/"*.blood pkg/worker/
# Embed the unchanged standalone packer as a direct Blood dependency.
sed '/toolchain:/d;s/"prep_\*", //' "$root/prep/packing/package.blood" >pkg/packing/package.blood
sed '/^@export/d;s/^priv extern service Zlib/pub extern service Zlib/' "$root/prep/packing/pack.blood" >pkg/packing/pack.blood
mkdir -p pkg/{worker,lab,tune}/lib
cp "$root/lib/libchcuda.so" pkg/worker/lib/
cp "$root/lib/v1/libchcuda.so" pkg/tune/lib/
g++ -std=c++17 -fPIC -O3 -I"$root/native" -x c++ -c "$root/post/worker/suite.cc" -o pkg/tune/lib/suite.o
g++ -std=c++17 -fPIC -O3 -c "$root/post/worker/project.cc" -o pkg/tune/lib/project.o
ar rcs pkg/tune/lib/libchsuite.a pkg/tune/lib/suite.o pkg/tune/lib/project.o
cp -L /lib/x86_64-linux-gnu/libzstd.so.1 pkg/lab/lib/libzstd.so

# Supply the SDK's frame ABI intact, dispatching through our ui.App model.
sed -e 's/namespace preview/namespace board/' -e 's/\.step_with(/.step(/;s/\.edit_with(/.edit(/;s/, draw, on)/)/' \
    tools/ui-preview/frame.blood >pkg/board/frame.blood
blood_cmd(){ blood --db db "$@"; }
if [[ ! -f .loaded-tune ]];then blood_cmd load .;touch .loaded-tune;fi
if [[ ${1:-} == test ]];then
    export CH_TEST_INPUTS="${CH_TEST_INPUTS:-$root}"
    if [[ -s "$root/.cache/nanochat-d6/src/scripts/clocked.py" ]];then export CH_TEST_ARCHIVES="$root";fi
    if [[ -s "$CH_TEST_INPUTS/data/eval.bin" ]];then
        g++ -std=c++17 -O2 -I"$root/native" -x c++ "$root/post/worker/suite_test.cc" \
            "$root/native/eval.cu" -x none pkg/tune/lib/suite.o -o suite-test
        CH_EVAL="$CH_TEST_INPUTS/data/eval.bin" ./suite-test
        echo "CVE3 holdout reuse, rejection and live recovery passed"
    fi
    blood_cmd test pkg/lab/ pkg/board/ pkg/packing/ --engine native --timeout 90
    exit
fi
mkdir -p out/dashboard browser
blood_cmd build lab.main -o lab
blood_cmd build worker.main --release --opt 3 --lto full -o out/infer
blood_cmd build tune.main -o out/tune
blood_cmd build board --cdylib --target wasm32-unknown-unknown --opt z --lto full -o out/board.wasm
cp pkg/ui/web/js/{abi,render,trap}.js browser/
# Keep the first-party host. Expose only our application exports and its
# Canvas2D stroke bridge, sharing one memory and window across all plots.
sed -e '/get dead() { return dead }/i\    e, handle,' -e 's/WebAssembly.instantiate(bytes/WebAssembly.instantiateStreaming(bytes/' \
    pkg/ui/web/js/window.js >browser/window.js
printf '\nexport { createStrokePainter }\n' >>browser/render.js
cp "$root/dashboard/"*.js browser/
cat LICENSE UNICODE-LICENSE.txt THIRD-PARTY-NOTICES.md >out/Blood-LICENSE.txt
cp "$root/dashboard/logo.svg" out/dashboard/
cp "$root/dashboard/styles.css" out/dashboard/
sed "s/__VIEW__/$view/g" "$root/dashboard/index.html" >out/dashboard/index.html
esbuild browser/main.js --bundle --minify --format=esm --target=es2022 --charset=utf8 --outfile=out/dashboard/main.js
# Static compression is outside the serving and training paths.
for f in out/board.wasm out/dashboard/*.{html,js,css,svg};do
    if [[ -f $f ]];then brotli -q 11 -f -k "$f";fi
done
mkdir -p "$root/.cache/app/dashboard"
for f in out/{infer,tune,board.wasm,board.wasm.br,Blood-LICENSE.txt} out/dashboard/*;do
    dest="$root/.cache/app/${f#out/}"
    cp -p "$f" "$dest.tmp" && mv -f "$dest.tmp" "$dest"
done
cp -p lab "$root/lab.tmp"
mv -f "$root/lab.tmp" "$root/lab"
