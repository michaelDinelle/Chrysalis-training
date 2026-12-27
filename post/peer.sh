#!/usr/bin/env bash
# Explicit, optional CPU inference for the published F16 peer. No answer keys
# go to the model. Grading waits for Chrysalis's frozen comparison.
set -euo pipefail
cd "$(dirname "$0")"/..
[[ $# == 0 && -t 0 && -t 1 && -x ./lab && -s .cache/post/exam.jsonl ]] || exit 2
root=$PWD
mkdir -p .cache/post/peer
cd .cache/post/peer
umask 077
exec 8<>blind.lock
flock -n 8
if [[ -e answers.jsonl || -e answers.part ]];then
    echo "Reference predictions already present. Inspect this attempt before rerunning." >&2
    exit 1
fi
download(){
    if [[ ! -s "$2" ]];then
        curl -qfsSL --proto '=https' --proto-redir '=https' --retry 3 --max-time 600 "$1" -o "$2.part"
        mv "$2.part" "$2"
    fi
    printf '%s  %s\n' "$3" "$2" |sha256sum -c -
}
download 'https://huggingface.co/plasmova/Superintelligence-1-GGUF/resolve/4d083ae48965e014b7b140615ef62cb32f1201ad/Superintelligence-1-F16.gguf' model.gguf \
    4bba4a78d2a5f2b76885d59e2ec03f0112ff4e4163e7ab0b3fe292a4584a41b1
download 'https://codeload.github.com/CyberTofue/llama.cpp/tar.gz/05b0251a47c0bfb660ed71246c789eb80cdaadfa' src.tar.gz \
    1dd15c76981857b429ceadc948d6921386fd8709eaade2432ab125654d75ed8a
mkdir -p src
tar -xzf src.tar.gz -C src --no-same-owner --strip-components=1
cmake -S src -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_CUDA=OFF \
    -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_MTMD=OFF -DLLAMA_OPENSSL=OFF
nice -n 17 cmake --build build -j 4 --target llama
g++ -std=c++17 -O3 -march=native -Isrc/include -Isrc/ggml/include -Isrc/vendor \
    -Lbuild/bin -Wl,-rpath,'$ORIGIN/build/bin' "$root/post/peer.cpp" -lllama -o runner
(cd "$root" && ./lab peer-questions) >requests.jsonl
[[ $(wc -l <requests.jsonl) = 19514 ]]
OMP_NUM_THREADS=5 OMP_WAIT_POLICY=PASSIVE nice -n 16 ./runner model.gguf requests.jsonl answers.part 5
[[ $(wc -l <answers.part) = 19514 ]]
mv -n answers.part answers.jsonl
