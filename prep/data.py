"""Data prep, run on the GPU box: fetch each source's documents, train the tokenizer, then tokenize into uint16 shards.

  python prep/data.py fetch climbmix --gb 7          # -> $CHRYSALIS_DATA/raw/climbmix/{val,train}_NNN.jsonl.zst
  python prep/data.py tokenizer --sample-gb 3        # -> $CHRYSALIS_DATA/tokenizer.json (+ bytes/token per source)
  python prep/data.py tokenize dclm --tokens 2e9     # -> $CHRYSALIS_DATA/tokens/dclm/{val,train}_NNN.bin
  /root/vllm-venv/bin/python prep/data.py tpt --tokens 3.4e8  # -> $CHRYSALIS_DATA/docs/tpt/ (math documents + thoughts)

Shards are raw uint16 token ids; every document starts with <|bos|>, which is how the loader finds boundaries.
Licenses: every data restriction was lifted on 2026-10-04 except decontamination. Nemotron-CC v2.1 needs HF access.
Every document is decontaminated against the eval suite first (dirty(): CORE's 22 tasks, MMLU, GSM8K, MATH, HumanEval),
so benchmark gains can't be leaked answers.
"""
import argparse
import ast
import io
import itertools
import json
import os
import random
import re
import time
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


def qa(question, answer):
    """A question and its answer as plain text: no chat tokens (Olmo 3: chat special tokens in midtraining data took
    GSM8K from 49 to 0)."""
    return f"Question: {question.strip()}\nAnswer: {answer.strip()}" if question and answer else None


def nemo_post(row):
    """Nemotron post-training rows: the user's question and the assistant's final answer, without its <think> trace
    (short worked answers; long traces truncate in 4K rows and train weaker than diverse short ones, 2510.03264)."""
    msgs = row["messages"]
    msgs = ast.literal_eval(msgs) if isinstance(msgs, str) else msgs
    user = next((m["content"] for m in msgs if m["role"] == "user"), None)
    reply = next((m["content"] for m in msgs if m["role"] == "assistant"), "")
    return qa(user, reply.split("</think>")[-1])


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
    "nemo_gen": ("nvidia/Nemotron-Pretraining-Specialized-v1.2", "Nemotron-Pretraining-Generative/", ".parquet",
                 ["text"], lambda r: r["text"]),  # task-seeded open QA (seeded from benchmarks' train splits)
    # Chrysalis 6 (research/10x/2026-10-05): the web base, the fourth structured FinePhrase format, and diverse short
    # worked Q&A (math, STEM, code)
    "climbmix": ("karpathy/climbmix-400b-shuffle", "shard_", ".parquet", ["text"], lambda r: r["text"]),
    "finephrase_math": ("HuggingFaceFW/finephrase", "math/", ".parquet", ["rollout_results"], finephrase_text),
    "reason_omi2": ("nvidia/OpenMathInstruct-2", "data/", ".parquet", ["problem", "generated_solution"],
                    lambda r: qa(r["problem"], r["generated_solution"])),
    "reason_web": ("TIGER-Lab/WebInstructSub", "data/", ".parquet", ["question", "answer"],
                   lambda r: qa(r["question"], r["answer"])),
    "reason_stem": ("nvidia/Nemotron-Post-Training-Dataset-v1", "data/stem-", ".parquet", ["messages"], nemo_post),
    "reason_nmath": ("nvidia/Nemotron-Post-Training-Dataset-v1", "data/math-", ".parquet", ["messages"], nemo_post),
    "reason_ncode": ("nvidia/Nemotron-Post-Training-Dataset-v1", "data/code-", ".parquet", ["messages"], nemo_post),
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
SUITE = ["world_knowledge/mmlu.jsonl", "symbolic_problem_solving/gsm8k.jsonl", "symbolic_problem_solving/math.jsonl",
         "programming/human_eval.jsonl"]  # eval/core.py's suite beyond CORE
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
    """Sorted hashes of the 13-grams in every row of the 22 CORE tasks and the SUITE files, all fields. A 13-gram found
    in more than max_rows rows is prompt boilerplate (coqa's, dyck's and cs_algorithms' instructions), not content, and
    is left out so it can't flag innocent documents. SQuAD and CoQA repeat a passage across at most ~20 questions."""
    import yaml

    bundle = f"{DATA}/eval_bundle"
    if not os.path.exists(bundle):
        urllib.request.urlretrieve(BUNDLE_URL, f"{DATA}/eval_bundle.zip")
        with zipfile.ZipFile(f"{DATA}/eval_bundle.zip") as z:
            z.extractall(DATA)
    per_row = []
    for uri in sorted({t["dataset_uri"] for t in yaml.safe_load(open(f"{bundle}/core.yaml"))["icl_tasks"]} | set(SUITE)):
        for line in open(f"{bundle}/eval_data/{uri}"):
            per_row.append(np.unique(np.concatenate([ngrams(t) for t in strings(json.loads(line))] or [np.empty(0, np.uint64)])))
    h, rows = np.unique(np.concatenate(per_row), return_counts=True)
    return h[rows <= max_rows]


EVAL = None


def dirty(text):
    """True if text shares any 13-word sequence with a CORE or SUITE task."""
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


URLS = {"dclm", "finepdfs", "finephrase", "finephrase_faq", "finephrase_table", "finephrase_tutorial", "finephrase_math"}


def texts(name, files, urls=False):
    """Yield document texts, downloading the next file while the current one is read, deleting each after. urls:
    (text, url) pairs instead, the url "" for sources without one (metadata conditioning prefixes the domain)."""
    _, _, suffix, columns, extract = SOURCES[name]
    if urls and columns and name in URLS:
        columns = [*columns, "url"]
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
                        yield (t, r.get("url") or "") if urls else t
                os.remove(path)
        finally:  # the consumer usually stops mid-file: delete the current and the prefetched file too
            for p in (path, nxt.result() if not nxt.cancelled() else None):
                if p and os.path.exists(p):
                    os.remove(p)


def save_docs(name, gb, val_gb=0.1, out=None, part=(0, 1)):
    """A source's decontaminated documents with their urls, as zstd JSON lines {"t": text, "u": url}:
    $DATA/docs/<out or name>/{val,train}_NNN.jsonl.zst, ~1 GB of text per shard. Budgets are bytes of text, since the
    tokenizer trains on these; selection and the teacher passes read them too (read_docs). part (i, n): this process
    takes every n-th file from the i-th (its shards are named train_p<i>_NNN), so n processes split a big source;
    part 0 keeps the held-out split."""
    i, n = part
    out = f"{DATA}/docs/{out or name}"
    os.makedirs(out, exist_ok=True)
    val_file, train_files = files_of(name)
    one_file = not train_files  # a single-file source: its first documents are held out, the rest are train
    tag = f"_p{i}" if n > 1 else ""
    counts = {}
    splits = (("val", [val_file], val_gb * 1e9),) if i == 0 else ()
    for split, files, limit in splits + (("train", [val_file] if one_file else train_files[i::n], gb * 1e9),):
        f, shard, size, total, docs, removed = None, 0, 0, 0, 0, 0
        skip = counts.get("val", {}).get("seen", 0) if one_file and split == "train" else 0
        for t, u in texts(name, files, urls=True):
            if skip:
                skip -= 1
                continue
            if dirty(t):
                removed += 1
                continue
            if f is None or size >= 1e9:
                if f is not None:
                    f.close()
                f = zstandard.ZstdCompressor(level=3).stream_writer(open(f"{out}/{split}{tag}_{shard:03d}.jsonl.zst", "wb"))
                shard, size = shard + 1, 0
            f.write(json.dumps({"t": t, "u": u}, ensure_ascii=False).encode() + b"\n")
            n = len(t.encode())
            size, total, docs = size + n, total + n, docs + 1
            if total >= limit:
                break
        if f is not None:
            f.close()
        counts[split] = dict(bytes=total, docs=docs, decontaminated_docs=removed, shards=shard, seen=docs + removed)
        print(f"{name}{tag} {split}: {total / 1e9:.2f} GB, {docs} documents in {shard} shard(s), {removed} removed as "
              f"eval overlap", flush=True)
    with open(f"{out}/meta{tag}.json", "w") as fh:
        json.dump(counts, fh)


def doc_files(name, split="train"):
    """A source's saved document files (save_docs), in read_docs order."""
    import glob

    return sorted(glob.glob(f"{DATA}/docs/{name}/{split}_*.jsonl.zst"))


def read_file(path):
    """Yield (text, url) from one saved document file, in order."""
    with open(path, "rb") as fh:
        for line in io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8"):
            d = json.loads(line)
            yield d["t"], d["u"]


def read_docs(name, split="train"):
    """Yield (text, url) from a source's saved documents (save_docs), in order."""
    for path in doc_files(name, split):
        yield from read_file(path)


# Thinking-augmented math (TPT, arXiv 2509.20186): each document followed by an expert's thought about it, written by
# DeepSeek-R1-Distill-Qwen-1.5B (MIT), a better TPT generator than its 7B sibling (Table 4: higher on 6 of 8
# benchmarks). The paper's prompt and sampling. In place of its 2k-token documents and 8k-token thoughts, a prompt and
# its thought fit TPT_LEN generator tokens, so a document and its thought share one 4,096-token row (our tokenizer takes
# ~0.96x the tokens): the thought trains in its document's context.
TPT_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
TPT_ASK = ("Simulate an expert's in-depth thought process as they analyze the above context, focusing on complex and "
           "informative aspects. Skip trivial details. Use Feynman technique whenever possible to ensure a deep "
           "understanding.")
TPT_LEN = 4096


def thoughts(llm, docs):
    """Each document's thought as (text, tokens generated), from llm (a vllm.LLM of TPT_MODEL). text is None for a
    thought that ran out of room before </think>, and for a prompt over half of TPT_LEN, which isn't sent (0 tokens)."""
    from vllm import SamplingParams

    tok = llm.get_tokenizer()
    prompts = tok([tok.apply_chat_template([{"role": "user", "content": f"{d}\n## End of the context\n\n{TPT_ASK}"}],
                                           tokenize=False, add_generation_prompt=True) for d in docs],
                  add_special_tokens=False)["input_ids"]  # the template ends in "<｜Assistant｜><think>\n"
    send = [i for i, p in enumerate(prompts) if len(p) <= TPT_LEN // 2]
    outs = llm.generate([{"prompt_token_ids": prompts[i]} for i in send],
                        [SamplingParams(temperature=0.6, top_p=0.9, max_tokens=TPT_LEN - len(prompts[i]),
                                        stop=["</think>"]) for i in send], use_tqdm=False)
    res = [(None, 0)] * len(docs)
    for i, o in zip(send, outs):
        c = o.outputs[0]
        res[i] = (c.text.strip() if c.stop_reason == "</think>" else None, len(c.token_ids))
    return res


def tpt(tokens, gpu_memory, val_tokens=1e6):
    """The tpt source: the math and finephrase_math documents MiniPLM keeps (prep/selection.py; for val, every held-out
    one), alternately, each followed by a blank line and its thought, in save_docs' format ({"t", "u": the document's
    url}), until `tokens` thought tokens (val_tokens for val). Thoughts that ran out of room are dropped, and every text
    is decontaminated. Shards of a fixed number of documents, so a rerun resumes after the last one finished
    (meta.json). Runs in /root/vllm-venv (vLLM pins its own torch); vLLM takes gpu_memory of the GPU's memory."""
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # the engine in this process: a kill can't orphan its GPU memory
    from vllm import LLM

    import selection  # prep/selection.py

    kept = {s: selection.keep(s) for s in ("math", "finephrase_math")}
    for s, k in kept.items():
        assert k is not None, f"{s}: MiniPLM's scores aren't complete (prep/teacher.py score, prep/selection.py ref)"
        kept[s] = set(k.tolist())

    def pool(s, split):
        return read_docs(s, split) if split == "val" else (d for i, d in enumerate(read_docs(s)) if i in kept[s])

    out = f"{DATA}/docs/tpt"
    os.makedirs(out, exist_ok=True)
    counts = json.load(open(f"{out}/meta.json")) if os.path.exists(f"{out}/meta.json") else {}
    llm = LLM(TPT_MODEL, gpu_memory_utilization=gpu_memory, max_model_len=TPT_LEN, seed=0)
    for split, size, limit in (("val", 512, val_tokens), ("train", 4096, tokens)):
        c = counts.setdefault(split, dict(bytes=0, docs=0, decontaminated_docs=0, unfinished=0, thought_tokens=0,
                                          generated_tokens=0, shards=0, seen=0))
        docs = itertools.chain.from_iterable(zip(*(pool(s, split) for s in kept)))
        for chunk in itertools.batched(itertools.islice(docs, c["seen"], None), size):
            if c["thought_tokens"] >= limit:
                break
            t0, n0, g0 = time.time(), c["thought_tokens"], c["generated_tokens"]
            res = thoughts(llm, [d for d, _ in chunk])
            path = f"{out}/{split}_{c['shards']:03d}.jsonl.zst"
            with zstandard.ZstdCompressor(level=3).stream_writer(open(path + ".tmp", "wb")) as f:
                for (d, u), (t, n) in zip(chunk, res):
                    c["generated_tokens"] += n
                    c["unfinished"] += t is None and n > 0
                    if not t:
                        continue
                    t = f"{d.rstrip()}\n\n{t}"
                    if dirty(t):
                        c["decontaminated_docs"] += 1
                        continue
                    f.write(json.dumps({"t": t, "u": u}, ensure_ascii=False).encode() + b"\n")
                    c["bytes"] += len(t.encode())
                    c["docs"] += 1
                    c["thought_tokens"] += n
            os.replace(path + ".tmp", path)
            c["shards"] += 1
            c["seen"] += len(chunk)
            with open(f"{out}/meta.tmp", "w") as fh:
                json.dump(counts, fh)
            os.replace(f"{out}/meta.tmp", f"{out}/meta.json")
            secs = time.time() - t0
            rate = max(c["thought_tokens"] - n0, 1) / secs  # kept thought tokens per second
            print(f"{time.strftime('%H:%M:%S')} tpt {path.split('/')[-1]}: {c['docs']:,} documents, "
                  f"{c['thought_tokens'] / 1e6:,.1f}M of {limit / 1e6:,.0f}M thought tokens; {rate:,.0f} kept and "
                  f"{(c['generated_tokens'] - g0) / secs:,.0f} generated tokens/s, "
                  f"{max(limit - c['thought_tokens'], 0) / rate / 3600:.1f} h to go", flush=True)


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
    d = sub.add_parser("docs")
    d.add_argument("source", choices=list(SOURCES))
    d.add_argument("--gb", type=float, required=True, help="GB of text to keep (train split)")
    d.add_argument("--out", help="folder under docs/ (default: the source's name)")
    d.add_argument("--part", default="0/1", help="i/n: every n-th file from the i-th, so n processes split a source")
    t = sub.add_parser("tokenizer")
    t.add_argument("--sample-gb", type=float, default=3)
    k = sub.add_parser("tokenize")
    k.add_argument("source", choices=list(SOURCES))
    k.add_argument("--tokens", type=float, required=True)
    k.add_argument("--out", help="pool folder under tokens/ (default: the source's name)")
    p = sub.add_parser("tpt")
    p.add_argument("--tokens", type=float, required=True, help="thought tokens to generate (train split)")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85, help="vLLM's share of the GPU's memory")
    a = ap.parse_args()
    if a.cmd == "docs":
        save_docs(a.source, a.gb, out=a.out, part=tuple(int(x) for x in a.part.split("/")))
    elif a.cmd == "tokenizer":
        train_tokenizer(a.sample_gb)
    elif a.cmd == "tpt":
        tpt(a.tokens, a.gpu_memory_utilization)
    else:
        tokenize(a.source, int(a.tokens), out=a.out)
