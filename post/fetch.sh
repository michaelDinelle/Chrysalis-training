#!/usr/bin/env bash
# Public, revision-pinned inputs. No credentials or executable dataset scripts.
set -euo pipefail
cd "$(dirname "$0")"/..
mkdir -p .cache/post/raw logs
exec 7<>logs/generation.lock;flock -nx 7
exec 8<>logs/trial.lock;flock -nx 8
: > logs/trial.lock
# Download into the prepared-data workspace only when no stage is live.
cd .cache/post
get() {
    curl -qfsSL --proto '=https' --proto-redir '=https' --retry 3 --connect-timeout 20 --max-time 900 "$1" -o "$2"
}
if ! test -x duckdb; then
    get https://github.com/duckdb/duckdb/releases/download/v2.0.1/duckdb-cli-linux-amd64.tar.gz sql.tgz
fi
echo 'b676268be4d39e4e41a904442c9796c9914e645cc085c7505f048f2c992b5eca  sql.tgz' | sha256sum -c -
tar --no-same-owner -xzf sql.tgz duckdb
fetch() {
    if ! test -s "raw/$1"; then
        get "https://huggingface.co/datasets/$2" "raw/$1.partial"
        mv "raw/$1.partial" "raw/$1"
    fi
}
# Keep the comparison questions separate. Used here only to prevent overlap.
fetch gsm-test.parquet openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet
fetch math-test.jsonl HuggingFaceH4/MATH-500/resolve/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl
fetch easy-test.parquet allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-Easy/test-00000-of-00001.parquet
fetch challenge-test.parquet allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge/test-00000-of-00001.parquet
fetch hella-test.parquet Rowan/hellaswag/resolve/218ec52e09a7e7462a5400043bb9a69a41d06b76/data/validation-00000-of-00001.parquet
fetch piqa-test.parquet baber/piqa/resolve/142f6d7367fd9877f0fb3b5734ea6a545f54cdd1/piqa_validation.parquet
fetch sciq-test.parquet allenai/sciq/resolve/2c94ad3e1aafab77146f384e23536f97a4849815/data/test-00000-of-00001.parquet
fetch wino-test.parquet allenai/winogrande/resolve/01e74176c63542e6b0bcb004dcdea22d94fb67b5/winogrande_xl/validation-00000-of-00001.parquet

# Training splits only. Development items are reserved before any tuning.
fetch gsm.parquet openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main/train-00000-of-00001.parquet
fetch math.parquet DigitalLearningGmbH/MATH-lighteval/resolve/0530c78699ea5e8eb5530600900e1f328b48acad/data/train-00000-of-00001.parquet
fetch orca.parquet microsoft/orca-math-word-problems-200k/resolve/29255d1770cc4eac66e5e7fa378cba542c026350/data/train-00000-of-00001.parquet
fetch chat.parquet HuggingFaceTB/smoltalk/resolve/5feaf2fd3ffca7c237fc38d1861bc30365d48ffa/data/everyday-conversations/train-00000-of-00001.parquet
fetch instructions.parquet HuggingFaceTB/smoltalk/resolve/5feaf2fd3ffca7c237fc38d1861bc30365d48ffa/data/smol-constraints/train-00000-of-00001.parquet
fetch metamath.json meta-math/MetaMathQA/resolve/aa4f34d3d2d3231299b5b03d9b3e5a20da45aa18/MetaMathQA-395K.json
fetch qasc.parquet allenai/qasc/resolve/a34ba204eb9a33b919c10cc08f4f1c8dae5ec070/data/train-00000-of-00001.parquet
fetch openmath.parquet nvidia/OpenMathInstruct-2/resolve/469216e3f46f4dacf476b382e192485ea51a143e/data/train_1M-00000-of-00003.parquet
fetch openmath-1.parquet nvidia/OpenMathInstruct-2/resolve/469216e3f46f4dacf476b382e192485ea51a143e/data/train_1M-00001-of-00003.parquet
fetch openmath-2.parquet nvidia/OpenMathInstruct-2/resolve/469216e3f46f4dacf476b382e192485ea51a143e/data/train_1M-00002-of-00003.parquet
fetch squad.parquet rajpurkar/squad/resolve/7b6d24c440a36b6815f21b70d25016731768db1f/plain_text/train-00000-of-00001.parquet
fetch challenge.parquet allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge/train-00000-of-00001.parquet
fetch easy.parquet allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-Easy/train-00000-of-00001.parquet
fetch cs.parquet tau/commonsense_qa/resolve/94630fe30dad47192a8546eb75f094926d47e155/data/train-00000-of-00001.parquet

fetch wiki-dev.parquet Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1/validation-00000-of-00001.parquet

# Dedicated development questions. These rows never train a model.
fetch sciq-dev.parquet allenai/sciq/resolve/2c94ad3e1aafab77146f384e23536f97a4849815/data/validation-00000-of-00001.parquet
fetch easy-dev.parquet allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-Easy/validation-00000-of-00001.parquet
fetch challenge-dev.parquet allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge/validation-00000-of-00001.parquet
fetch piqa-dev.parquet baber/piqa/resolve/142f6d7367fd9877f0fb3b5734ea6a545f54cdd1/piqa_train.parquet
fetch hella-dev.parquet Rowan/hellaswag/resolve/218ec52e09a7e7462a5400043bb9a69a41d06b76/data/train-00000-of-00001.parquet
fetch wino-dev.parquet allenai/winogrande/resolve/01e74176c63542e6b0bcb004dcdea22d94fb67b5/winogrande_xl/train-00000-of-00001.parquet

cd ../..
(cd .cache/post && ./duckdb -init /dev/null -batch -bail :memory: <../../post/data.sql)
./lab prepare-post
bash post/production.sh verify-post
