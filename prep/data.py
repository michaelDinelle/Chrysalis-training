"""Source extraction and fixed evaluation overlap filter from 24d3f5d4."""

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
EW_SKIP_TYPES = {
    1,
    5,
    6,
    11,
    17,
    19,
    20,
    21,
    22,
    24,
}  # about-org, comments, listings, legal, product, spam, data, support, truncated, reviews


def ew_hq(row):
    """Our own high-quality tier from Essential-Web's per-document labels: clean extraction, some reasoning, not
    technically flawed, informative document type. Keeps ~15% of documents (measured on CC-MAIN-2024-38)."""
    t = row["eai_taxonomy"] or {}

    def c(k):  # a missing label counts as failing the filter
        code = ((t.get(k) or {}).get("primary") or {}).get("code")
        return int(code) if code is not None else -99

    ok = (
        c("extraction_artifacts") == 0
        and c("missing_content") == 0
        and c("reasoning_depth") in (2, 3, 4)
        and c("technical_correctness") not in (1, 2)
        and c("document_type_v2") not in EW_SKIP_TYPES
    )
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
    "finepdfs": (
        "HuggingFaceFW/finepdfs-edu",
        "data/eng_Latn/train/",
        ".parquet",
        ["text"],
        lambda r: r["text"],
    ),
    "math": (
        "openbmb/UltraData-Math",
        "data/UltraData-Math-L3/",
        ".parquet",
        ["content"],
        lambda r: r["content"],
    ),
    "code": (
        "openbmb/UltraData-Code",
        "data/UltraData-Code-L3/",
        ".parquet",
        ["full_content"],
        lambda r: r["full_content"],
    ),
    "ew_hq": ("EssentialAI/essential-web-v1.0", "data/crawl=", ".parquet", ["text", "eai_taxonomy"], ew_hq),
    "ufw_qa": (
        "openbmb/Ultra-FineWeb-L3",
        "data/ultrafineweb_en_l3/qa/",
        ".parquet",
        ["content"],
        lambda r: r["content"],
    ),
    "ufw_style": (
        "openbmb/Ultra-FineWeb-L3",
        "data/ultrafineweb_en_l3/multi_style/",
        ".parquet",
        ["content"],
        lambda r: r["content"],
    ),
    "nemo_spec": (
        "nvidia/Nemotron-Pretraining-Specialized-v1.2",
        "Nemotron-Pretraining-",
        ".parquet",
        ["text"],
        lambda r: r["text"],
    ),  # CC-BY, ungated
    # research/10: knowledge and reading data by format, and reasoning data (Apache or MIT generators only)
    "finephrase_faq": ("HuggingFaceFW/finephrase", "faq/", ".parquet", ["rollout_results"], finephrase_text),
    "finephrase_table": (
        "HuggingFaceFW/finephrase",
        "table/",
        ".parquet",
        ["rollout_results"],
        finephrase_text,
    ),
    "finephrase_tutorial": (
        "HuggingFaceFW/finephrase",
        "tutorial/",
        ".parquet",
        ["rollout_results"],
        finephrase_text,
    ),
    "nemo_fact": (
        "nvidia/Nemotron-Pretraining-Specialized-v1.2",
        "Nemotron-Pretraining-Fact-Seeking/",
        ".parquet",
        ["text"],
        lambda r: r["text"],
    ),  # multiple-choice fact QA, CC-BY-4.0
    "nemo_mc": (
        "nvidia/Nemotron-Pretraining-Specialized-v1.2",
        "Nemotron-Pretraining-Multiple-Choice/",
        ".parquet",
        ["text"],
        lambda r: r["text"],
    ),
    "nemo_gen": (
        "nvidia/Nemotron-Pretraining-Specialized-v1.2",
        "Nemotron-Pretraining-Generative/",
        ".parquet",
        ["text"],
        lambda r: r["text"],
    ),  # task-seeded open QA (seeded from benchmarks' train splits)
    # Chrysalis 6 (research/10x/2026-10-05): the web base, the fourth structured FinePhrase format, and diverse short
    # worked Q&A (math, STEM, code)
    "climbmix": ("karpathy/climbmix-400b-shuffle", "shard_", ".parquet", ["text"], lambda r: r["text"]),
    "finephrase_math": (
        "HuggingFaceFW/finephrase",
        "math/",
        ".parquet",
        ["rollout_results"],
        finephrase_text,
    ),
    "reason_omi2": (
        "nvidia/OpenMathInstruct-2",
        "data/",
        ".parquet",
        ["problem", "generated_solution"],
        lambda r: qa(r["problem"], r["generated_solution"]),
    ),
    "reason_web": (
        "TIGER-Lab/WebInstructSub",
        "data/",
        ".parquet",
        ["question", "answer"],
        lambda r: qa(r["question"], r["answer"]),
    ),
    "reason_stem": (
        "nvidia/Nemotron-Post-Training-Dataset-v1",
        "data/stem-",
        ".parquet",
        ["messages"],
        nemo_post,
    ),
    "reason_nmath": (
        "nvidia/Nemotron-Post-Training-Dataset-v1",
        "data/math-",
        ".parquet",
        ["messages"],
        nemo_post,
    ),
    "reason_ncode": (
        "nvidia/Nemotron-Post-Training-Dataset-v1",
        "data/code-",
        ".parquet",
        ["messages"],
        nemo_post,
    ),
    "reason_math_qwen": (
        "IFM/Math-Reasoning",
        "math-thinking-qwen/",
        ".parquet",
        ["text"],
        lambda r: r["text"],
    ),  # Apache-2.0
    "reason_math_oss": (
        "IFM/Math-Reasoning",
        "math-thinking-oss/",
        ".parquet",
        ["text"],
        lambda r: r["text"],
    ),
    "reason_code": (
        "nvidia/OpenCodeReasoning",
        "split_0/",
        ".parquet",
        ["input", "output"],  # CC-BY-4.0, DeepSeek-R1
        lambda r: r["input"] + "\n\n" + r["output"],
    ),
    # Nemotron-CC v2.1 (gated; NVIDIA Data Agreement: training OK, models ours, the data itself and our shards must
    # never be redistributed, so they stay on the training box). Needs `hf auth login` on the box.
    "nemo_hq": ("nvidia/Nemotron-CC-v2.1", "High-Quality/", ".parquet", ["text"], lambda r: r["text"]),
    "nemo_syn": (
        "nvidia/Nemotron-CC-v2.1",
        "High-Quality-Synthetic/",
        ".parquet",
        ["text"],
        lambda r: r["text"],
    ),
    "nemo_dqa": ("nvidia/Nemotron-CC-v2.1", "High-Quality-DQA/", ".parquet", ["text"], lambda r: r["text"]),
}


BUNDLE_URL = "https://karpathy-public.s3.us-west-2.amazonaws.com/eval_bundle.zip"  # as in eval/core.py
SUITE = [
    "world_knowledge/mmlu.jsonl",
    "symbolic_problem_solving/gsm8k.jsonl",
    "symbolic_problem_solving/math.jsonl",
    "programming/human_eval.jsonl",
]  # eval/core.py's suite beyond CORE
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
        h = h * np.uint64(1_000_003) + w[j : j + n]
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
    for uri in sorted(
        {t["dataset_uri"] for t in yaml.safe_load(open(f"{bundle}/core.yaml"))["icl_tasks"]} | set(SUITE)
    ):
        for line in open(f"{bundle}/eval_data/{uri}"):
            per_row.append(
                np.unique(
                    np.concatenate([ngrams(t) for t in strings(json.loads(line))] or [np.empty(0, np.uint64)])
                )
            )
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
