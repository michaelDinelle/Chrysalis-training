"""Seed-0 source selections and evaluation overlap filter for the frozen 20-pool corpus."""
import ast
import hashlib
import json
import re
import tempfile
import urllib.request
import zipfile
import zlib
from pathlib import Path


def finephrase_text(row):
    """FinePhrase keeps the source doc in `text`; the synthetic rephrase is in rollout_results."""
    for r in row["rollout_results"] or []:
        text = r.get("text") or ""
        if r.get("finish_reason") == "stop" and len(text) > 200:  # drops failed rollouts ("No answer")
            return text
    return None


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


# Immutable Hugging Face revisions. Paths below are exactly the consumed
# prefix of each sorted, seed-0 shuffled listing. First path is validation.
REVISIONS = {
    "HuggingFaceFW/finepdfs-edu": "9cfabe2127faca99b3d5c4dc6d1fcb397399ebde",
    "HuggingFaceFW/finephrase": "78cf4a5ed0099214979c094c963e699c19163838",
    "IFM/Math-Reasoning": "e249295774c3a66943e1483dbf53e0c811bc41dd",
    "TIGER-Lab/WebInstructSub": "559b33b6bcd34da3da047bb235532941026955a4",
    "karpathy/climbmix-400b-shuffle": "915333b4f8b8684f39aeaafea600fea6f43fb703",
    "mlfoundations/dclm-baseline-1.0": "a3b142c183aebe5af344955ae20836eb34dcf69b",
    "nvidia/Nemotron-Post-Training-Dataset-v1": "74e23eb6f830fef4a9e96a92f6f6262214cbb9a8",
    "nvidia/Nemotron-Pretraining-Specialized-v1.2": "26596ceb5e32355d31efb6703c6b960eeab0c275",
    "nvidia/OpenMathInstruct-2": "469216e3f46f4dacf476b382e192485ea51a143e",
    "openbmb/Ultra-FineWeb-L3": "bc3b1ba986fcaef6871b9790a413b16267c2de0f",
    "openbmb/UltraData-Code": "8ce985cfd4522832c8b986e05968c87fffa0c66a",
    "openbmb/UltraData-Math": "fe10db8efd35597fd7fcff8ff576b5ec4ea5ff87"
}

# Repository, columns (None reads JSON), document extractor, ordered shards.
SOURCES = {
    "climbmix": ("karpathy/climbmix-400b-shuffle", ['text'], lambda r: r["text"], (
        "shard_00194.parquet",
        "shard_04384.parquet",
        "shard_00182.parquet",
    )),
    "code": ("openbmb/UltraData-Code", ['full_content'], lambda r: r["full_content"], (
        "data/UltraData-Code-L3/java/UltraData-Code-L3-java-part-00092-of-00137.parquet",
        "data/UltraData-Code-L3/java/UltraData-Code-L3-java-part-00041-of-00137.parquet",
    )),
    "code_py": ("openbmb/UltraData-Code", ['full_content'], lambda r: r["full_content"], (
        "data/UltraData-Code-L3/py/UltraData-Code-L3-py-part-00061-of-00147.parquet",
        "data/UltraData-Code-L3/py/UltraData-Code-L3-py-part-00124-of-00147.parquet",
    )),
    "dclm": ("mlfoundations/dclm-baseline-1.0", None, lambda r: r["text"], (
        "global-shard_06_of_10/local-shard_6_of_10/shard_00000000_processed.jsonl.zst",
        "global-shard_04_of_10/local-shard_2_of_10/shard_00000251_processed.jsonl.zst",
    )),
    "finepdfs": ("HuggingFaceFW/finepdfs-edu", ['text', 'url'], lambda r: r["text"], (
        "data/eng_Latn/train/000_00023.parquet",
        "data/eng_Latn/train/000_00008.parquet",
    )),
    "finephrase_faq": ("HuggingFaceFW/finephrase", ['rollout_results', 'url'], finephrase_text, (
        "faq/000_00011_11.parquet",
        "faq/000_00010_2.parquet",
    )),
    "finephrase_math": ("HuggingFaceFW/finephrase", ['rollout_results', 'url'], finephrase_text, (
        "math/001_00013_13.parquet",
        "math/001_00057_29.parquet",
        "math/000_00020_2.parquet",
    )),
    "finephrase_table": ("HuggingFaceFW/finephrase", ['rollout_results', 'url'], finephrase_text, (
        "table/001_00066_14.parquet",
        "table/001_00066_4.parquet",
        "table/001_00039_10.parquet",
        "table/000_00081_1.parquet",
    )),
    "finephrase_tutorial": ("HuggingFaceFW/finephrase", ['rollout_results', 'url'], finephrase_text, (
        "tutorial/001_00069_17.parquet",
        "tutorial/000_00097_10.parquet",
    )),
    "math": ("openbmb/UltraData-Math", ['content'], lambda r: r["content"], (
        "data/UltraData-Math-L3/QA-Synthetic/UltraData-Math-L3-QA-Synthetic-part-0031-of-50.parquet",
        "data/UltraData-Math-L3/Textbook-Exercise-Synthetic/UltraData-Math-L3-Textbook-Exercise-Synthetic-part-0031-of-50.parquet",
    )),
    "nemo_fact": ("nvidia/Nemotron-Pretraining-Specialized-v1.2", ['text'], lambda r: r["text"], (
        "Nemotron-Pretraining-Fact-Seeking/part_000060.parquet",
        "Nemotron-Pretraining-Fact-Seeking/part_000024.parquet",
    )),
    "nemo_gen": ("nvidia/Nemotron-Pretraining-Specialized-v1.2", ['text'], lambda r: r["text"], (
        "Nemotron-Pretraining-Generative/part_000000.parquet",
    )),
    "nemo_mc": ("nvidia/Nemotron-Pretraining-Specialized-v1.2", ['text'], lambda r: r["text"], (
        "Nemotron-Pretraining-Multiple-Choice/part_000010.parquet",
        "Nemotron-Pretraining-Multiple-Choice/part_000014.parquet",
    )),
    "reason_ncode": ("nvidia/Nemotron-Post-Training-Dataset-v1", ['messages'], nemo_post, (
        "data/code-00177-of-00183.parquet",
        "data/code-00165-of-00183.parquet",
    )),
    "reason_nmath": ("nvidia/Nemotron-Post-Training-Dataset-v1", ['messages'], nemo_post, (
        "data/math-00095-of-00159.parquet",
        "data/math-00012-of-00159.parquet",
    )),
    "reason_omi2": ("nvidia/OpenMathInstruct-2", ['problem', 'generated_solution'], lambda r: qa(r["problem"], r["generated_solution"]), (
        "data/train-00029-of-00032.parquet",
        "data/train-00012-of-00032.parquet",
    )),
    "reason_stem": ("nvidia/Nemotron-Post-Training-Dataset-v1", ['messages'], nemo_post, (
        "data/stem-00630-of-00660.parquet",
        "data/stem-00421-of-00660.parquet",
    )),
    "reason_web": ("TIGER-Lab/WebInstructSub", ['question', 'answer'], lambda r: qa(r["question"], r["answer"]), (
        "data/train-00001-of-00013.parquet",
        "data/train-00010-of-00013.parquet",
    )),
    "tpt": ("IFM/Math-Reasoning", ['text'], lambda r: r["text"], (
        "math-thinking-qwen/math_qwen_no_think_dataset_filtered.chunk0-c5b2085db4-00026.parquet",
        "math-thinking-qwen/math_qwen_no_think_dataset_filtered.chunk0-c5b2085db4-00114.parquet",
    )),
    "ufw_qa": ("openbmb/Ultra-FineWeb-L3", ['content'], lambda r: r["content"], (
        "data/ultrafineweb_en_l3/qa/part-00490-37dc9f21-f87f-4f43-8dd2-134424f1537a-c000.snappy.parquet",
        "data/ultrafineweb_en_l3/qa/part-00468-37dc9f21-f87f-4f43-8dd2-134424f1537a-c000.snappy.parquet",
    )),
}


BUNDLE_URL = "https://karpathy-public.s3.us-west-2.amazonaws.com/eval_bundle.zip"
SUITE = [
    "world_knowledge/mmlu.jsonl",
    "symbolic_problem_solving/gsm8k.jsonl",
    "symbolic_problem_solving/math.jsonl",
    "programming/human_eval.jsonl",
]
WORD, N = re.compile(r"[a-z0-9]+"), 13  # decontamination: 13-grams of lowercased alphanumeric words


def ngrams(text):
    """64-bit hashes of every 13-word window of text (none if it has fewer than 13 words)."""
    import numpy as np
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
    import numpy as np
    import yaml

    bundle = Path("data/eval_bundle")
    if not bundle.exists():
        bundle.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=bundle.parent) as scratch:
            archive = Path(scratch) / "bundle.zip"
            urllib.request.urlretrieve(BUNDLE_URL, archive)
            with archive.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != "90a7c19e28ee7a52b4f6e1f87658deb9fde7f63deba2379045bdb1fe9ea5d200":
                    raise ValueError("Unexpected evaluation archive")
            with zipfile.ZipFile(archive) as z:
                z.extractall(scratch)
            (Path(scratch) / "eval_bundle").rename(bundle)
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


def dirty(text, overlap):
    """True if text shares any 13-word sequence with a CORE or SUITE task."""
    import numpy as np
    h = ngrams(text)
    i = np.searchsorted(overlap, h).clip(max=len(overlap) - 1)
    return bool((overlap[i] == h).any())


def nonempty(path):
    if path.is_symlink() or not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing, linked or empty file: {path}")


def inputs(root, train=None):
    train = train or root / "data/train"
    for name in ("tokenizer.json", "mome_rows.npy", "scaffold.npz"):
        nonempty(root / "tokenizer" / name)
    bundle = root / "data/eval_bundle"
    for name in ("core.yaml", "eval_meta_data.csv"):
        nonempty(bundle / name)
    tasks = [line.split(":", 1)[1].strip() for line in (bundle / "core.yaml").read_text().splitlines()
             if line.strip().startswith("dataset_uri:")]
    if len(tasks) != 22:
        raise ValueError("Expected 22 CORE tasks")
    for task in tasks + SUITE:
        nonempty(bundle / "eval_data" / task)
    if train.is_symlink() or not train.is_dir() or {p.name for p in train.iterdir()} != set(SOURCES):
        raise ValueError("Expected 20 source pools")
    for folder in train.iterdir():
        if folder.is_symlink() or not folder.is_dir():
            raise ValueError(f"Unexpected pool: {folder}")
        nonempty(folder / "val.bin")
        for path in folder.iterdir():
            nonempty(path)
            width = 2049 * 2 * (8 if path.name == "bag.bin" else 1)
            if path.stat().st_size % width or path.name == "val.bin" and path.stat().st_size != 32 * width:
                raise ValueError(f"Incorrect row size: {path}")
    if len(list(train.glob("*/*.bin"))) != 92:
        raise ValueError("Expected 92 prepared files")
