"""Data prep, run on the GPU box: train the tokenizer, then tokenize each source into uint16 shards.

  python prep/data.py tokenizer --sample-gb 3        # -> $CHRYSALIS_DATA/tokenizer.json (+ bytes/token per source)
  python prep/data.py tokenize dclm --tokens 2e9     # -> $CHRYSALIS_DATA/tokens/dclm/{val,train}_NNN.bin

Shards are raw uint16 token ids; every document starts with <|bos|>, which is how the loader finds boundaries.
Sources are commercial-safe only (research/07). Nemotron-CC v2.1 sources need HF access (gated, manual approval).
Every document is decontaminated against the 22 CORE tasks first (dirty()), so benchmark gains can't be leaked answers.
"""
import argparse
import io
import json
import os
import random
import re
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow.parquet as pq
import zstandard
from huggingface_hub import HfApi, hf_hub_download

DATA = os.environ.get("CHRYSALIS_DATA", "/root/data")
VOCAB = 65536  # ids fit in uint16
SPECIALS = ["<|bos|>", "<|eos|>", "<|pad|>"] + [f"<|reserved_{i}|>" for i in range(13)]
# Llama-3-style pre-tokenizer split, except digits are split one at a time (as Qwen/DeepSeek do) for arithmetic.
SPLIT = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
SHARD = 2**27  # tokens per shard file (256 MiB)


def finephrase_text(row):
    """FinePhrase keeps the source doc in `text`; the synthetic rephrase is in rollout_results."""
    for r in row["rollout_results"] or []:
        text = r.get("text") or ""
        if r.get("finish_reason") == "stop" and len(text) > 200:  # drops failed rollouts ("No answer")
            return text
    return None


# Essential-Web v1.0 document types that are rarely worth learning from (labels from its eai_taxonomy).
EW_SKIP_TYPES = {1, 5, 6, 11, 17, 19, 20, 21, 22, 24}  # about-org, comments, listings, legal, product, spam, data, support, truncated, reviews


def ew_hq(row):
    """Our own high-quality tier from Essential-Web's per-document labels: clean extraction, some reasoning, not
    technically flawed, informative document type. Keeps ~15% of documents (measured on CC-MAIN-2024-38)."""
    t = row["eai_taxonomy"] or {}

    def c(k):  # a missing label counts as failing the filter
        code = ((t.get(k) or {}).get("primary") or {}).get("code")
        return int(code) if code is not None else -99

    ok = (c("extraction_artifacts") == 0 and c("missing_content") == 0 and c("reasoning_depth") in (2, 3, 4)
          and c("technical_correctness") not in (1, 2) and c("document_type_v2") not in EW_SKIP_TYPES)
    return row["text"] if ok else None


# name: (repo, file prefix, file suffix, columns to read, row -> text)
SOURCES = {
    "dclm": ("mlfoundations/dclm-baseline-1.0", "global-shard_", ".jsonl.zst", None, lambda r: r["text"]),
    "finephrase": ("HuggingFaceFW/finephrase", "", ".parquet", ["rollout_results"], finephrase_text),
    "finepdfs": ("HuggingFaceFW/finepdfs-edu", "data/eng_Latn/train/", ".parquet", ["text"], lambda r: r["text"]),
    "math": ("openbmb/UltraData-Math", "data/UltraData-Math-L3/", ".parquet", ["content"], lambda r: r["content"]),
    "code": ("openbmb/UltraData-Code", "data/UltraData-Code-L3/", ".parquet", ["full_content"], lambda r: r["full_content"]),
    "ew_hq": ("EssentialAI/essential-web-v1.0", "data/crawl=", ".parquet", ["text", "eai_taxonomy"], ew_hq),
    "ufw_qa": ("openbmb/Ultra-FineWeb-L3", "data/ultrafineweb_en_l3/qa/", ".parquet", ["content"], lambda r: r["content"]),
    "ufw_style": ("openbmb/Ultra-FineWeb-L3", "data/ultrafineweb_en_l3/multi_style/", ".parquet", ["content"],
                  lambda r: r["content"]),
    "nemo_spec": ("nvidia/Nemotron-Pretraining-Specialized-v1.2", "Nemotron-Pretraining-", ".parquet", ["text"],
                  lambda r: r["text"]),  # CC-BY, ungated
    # research/10: knowledge and reading data by format, and reasoning data (Apache or MIT generators only)
    "finephrase_faq": ("HuggingFaceFW/finephrase", "faq/", ".parquet", ["rollout_results"], finephrase_text),
    "finephrase_table": ("HuggingFaceFW/finephrase", "table/", ".parquet", ["rollout_results"], finephrase_text),
    "finephrase_tutorial": ("HuggingFaceFW/finephrase", "tutorial/", ".parquet", ["rollout_results"], finephrase_text),
    "nemo_fact": ("nvidia/Nemotron-Pretraining-Specialized-v1.2", "Nemotron-Pretraining-Fact-Seeking/", ".parquet",
                  ["text"], lambda r: r["text"]),  # multiple-choice fact QA, CC-BY-4.0
    "nemo_mc": ("nvidia/Nemotron-Pretraining-Specialized-v1.2", "Nemotron-Pretraining-Multiple-Choice/", ".parquet",
                ["text"], lambda r: r["text"]),
    "reason_math_qwen": ("IFM/Math-Reasoning", "math-thinking-qwen/", ".parquet", ["text"], lambda r: r["text"]),  # Apache-2.0
    "reason_math_oss": ("IFM/Math-Reasoning", "math-thinking-oss/", ".parquet", ["text"], lambda r: r["text"]),
    "reason_code": ("nvidia/OpenCodeReasoning", "split_0/", ".parquet", ["input", "output"],  # CC-BY-4.0, DeepSeek-R1
                    lambda r: r["input"] + "\n\n" + r["output"]),
    # Nemotron-CC v2.1 (gated; NVIDIA Data Agreement: training OK, models ours, the data itself and our shards must
    # never be redistributed, so they stay on the training box). Needs `hf auth login` on the box.
    "nemo_hq": ("nvidia/Nemotron-CC-v2.1", "High-Quality/", ".parquet", ["text"], lambda r: r["text"]),
    "nemo_syn": ("nvidia/Nemotron-CC-v2.1", "High-Quality-Synthetic/", ".parquet", ["text"], lambda r: r["text"]),
    "nemo_dqa": ("nvidia/Nemotron-CC-v2.1", "High-Quality-DQA/", ".parquet", ["text"], lambda r: r["text"]),
}


BUNDLE_URL = "https://karpathy-public.s3.us-west-2.amazonaws.com/eval_bundle.zip"  # as in eval/core.py
WORD, N = re.compile(r"[a-z0-9]+"), 13  # decontamination: 13-grams of lowercased alphanumeric words


def ngrams(text):
    """64-bit hashes of every 13-word window of text (none if it has fewer than 13 words)."""
    words = WORD.findall(text.lower())
    n = len(words) - N + 1
    if n <= 0:
        return np.empty(0, np.uint64)
    w = np.fromiter((zlib.crc32(x.encode()) for x in words), np.uint64, len(words))
    h = np.zeros(n, np.uint64)
    for j in range(N):  # polynomial hash; uint64 arithmetic wraps
        h = h * np.uint64(1_000_003) + w[j:j + n]
    return h


def strings(x):
    """Every string inside a JSON value."""
    if isinstance(x, str):
        yield x
    elif isinstance(x, (list, dict)):
        for v in x.values() if isinstance(x, dict) else x:
            yield from strings(v)


def eval_ngrams(max_rows=50):
    """Sorted hashes of the 13-grams in every row of the 22 CORE tasks, all fields. A 13-gram found in more than
    max_rows rows is prompt boilerplate (coqa's, dyck's and cs_algorithms' instructions), not content, and is left out
    so it can't flag innocent documents. SQuAD and CoQA repeat a passage across at most ~20 questions."""
    import yaml

    bundle = f"{DATA}/eval_bundle"
    if not os.path.exists(bundle):
        urllib.request.urlretrieve(BUNDLE_URL, f"{DATA}/eval_bundle.zip")
        with zipfile.ZipFile(f"{DATA}/eval_bundle.zip") as z:
            z.extractall(DATA)
    per_row = []
    for uri in sorted({t["dataset_uri"] for t in yaml.safe_load(open(f"{bundle}/core.yaml"))["icl_tasks"]}):
        for line in open(f"{bundle}/eval_data/{uri}"):
            per_row.append(np.unique(np.concatenate([ngrams(t) for t in strings(json.loads(line))] or [np.empty(0, np.uint64)])))
    h, rows = np.unique(np.concatenate(per_row), return_counts=True)
    return h[rows <= max_rows]


EVAL = None


def dirty(text):
    """True if text shares any 13-word sequence with a CORE task."""
    global EVAL
    if EVAL is None:
        EVAL = eval_ngrams()
    h = ngrams(text)
    i = np.searchsorted(EVAL, h).clip(max=len(EVAL) - 1)
    return bool((EVAL[i] == h).any())


def files_of(name):
    """(val_file, train_files): a fixed shuffle so every run holds out the same file."""
    repo, prefix, suffix, _, _ = SOURCES[name]
    files = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset")
                   if f.startswith(prefix) and f.endswith(suffix))
    random.Random(0).shuffle(files)
    return files[0], files[1:]


def fetch(name, f):
    return hf_hub_download(SOURCES[name][0], f, repo_type="dataset", local_dir=f"{DATA}/raw/{name}")


def texts(name, files):
    """Yield document texts, downloading the next file while the current one is read, deleting each after."""
    _, _, suffix, columns, extract = SOURCES[name]
    with ThreadPoolExecutor(1) as pool:
        nxt = pool.submit(fetch, name, files[0])
        path = None
        try:
            for i in range(len(files)):
                path = nxt.result()
                if i + 1 < len(files):
                    nxt = pool.submit(fetch, name, files[i + 1])
                if suffix == ".parquet":
                    rows = (r for b in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=columns) for r in b.to_pylist())
                else:
                    fh = open(path, "rb")
                    rows = map(json.loads, io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8"))
                for r in rows:
                    t = extract(r)
                    if t:
                        yield t
                os.remove(path)
        finally:  # the consumer usually stops mid-file: delete the current and the prefetched file too
            for p in (path, nxt.result() if not nxt.cancelled() else None):
                if p and os.path.exists(p):
                    os.remove(p)


def train_tokenizer(sample_gb):
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, processors, trainers

    mix = {"dclm": 0.4, "finephrase": 0.2, "finepdfs": 0.15, "math": 0.1, "code": 0.15}  # by bytes

    def sample():
        for name, share in mix.items():
            budget = share * sample_gb * 1e9
            for t in texts(name, files_of(name)[1]):
                yield t
                budget -= len(t)
                if budget <= 0:
                    break

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(SPLIT), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=VOCAB, min_frequency=2, special_tokens=SPECIALS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(sample(), trainer=trainer)
    assert tok.get_vocab_size() == VOCAB, tok.get_vocab_size()
    tok.post_processor = processors.TemplateProcessing(single="<|bos|> $A", special_tokens=[("<|bos|>", 0)])
    tok.save(f"{DATA}/tokenizer.json")

    # Compression on held-out text, per source: higher bytes/token = cheaper training per byte of data.
    for name in SOURCES:
        sample_texts, n = [], 0
        for t in texts(name, [files_of(name)[0]]):
            sample_texts.append(t)
            n += len(t.encode())
            if n > 5e6:
                break
        ntok = sum(len(e.ids) for e in tok.encode_batch(sample_texts, add_special_tokens=False))
        print(f"{name:<11} {n / ntok:.2f} bytes/token", flush=True)
        # round trip must be lossless
        assert tok.decode(tok.encode(sample_texts[0]).ids) == sample_texts[0], name


def tokenize(name, max_tokens, val_tokens=20_000_000, out=None):
    """out: the pool's folder under tokens/ (default: the source's name), e.g. a bigger pool built beside the live one."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(f"{DATA}/tokenizer.json")
    out = f"{DATA}/tokens/{out or name}"
    os.makedirs(out, exist_ok=True)
    val_file, train_files = files_of(name)
    counts = {}
    for split, files, limit in (("val", [val_file], val_tokens), ("train", train_files, max_tokens)):
        buf, n_buf, shard, total, removed = [], 0, 0, 0, 0

        def flush():
            nonlocal buf, n_buf, shard
            np.concatenate(buf).astype(np.uint16).tofile(f"{out}/{split}_{shard:03d}.bin")
            buf, n_buf, shard = [], 0, shard + 1

        def add(batch):
            nonlocal n_buf, total
            ids = np.concatenate([np.asarray(e.ids, dtype=np.uint16) for e in tok.encode_batch_fast(batch)])  # <|bos|> doc
            buf.append(ids)
            n_buf += len(ids)
            total += len(ids)
            if n_buf >= SHARD:
                flush()

        batch = []
        for t in texts(name, files):
            if dirty(t):
                removed += 1
                continue
            batch.append(t)
            if len(batch) < 1024:
                continue
            add(batch)
            batch = []
            if total >= limit:
                break
        else:  # the source ran out: keep its last partial batch
            if batch:
                add(batch)
        if buf:
            flush()
        counts[split], counts[f"{split}_decontaminated_docs"] = total, removed
        print(f"{name} {split}: {total / 1e9:.3f}B tokens in {shard} shard(s), {removed} documents removed as CORE overlap",
              flush=True)
    with open(f"{out}/meta.json", "w") as f:
        json.dump(counts, f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tokenizer")
    t.add_argument("--sample-gb", type=float, default=3)
    k = sub.add_parser("tokenize")
    k.add_argument("source", choices=list(SOURCES))
    k.add_argument("--tokens", type=float, required=True)
    k.add_argument("--out", help="pool folder under tokens/ (default: the source's name)")
    a = ap.parse_args()
    if a.cmd == "tokenizer":
        train_tokenizer(a.sample_gb)
    else:
        tokenize(a.source, int(a.tokens), out=a.out)
