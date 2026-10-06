"""Benchmark-targeted ranking (BETR, arXiv 2507.12466), evaluation-blind, of a web pool's documents; run on the GPU box
after prep/data.py docs (research/10x/2026-10-05/16-unknowns.md §1).

  python prep/betr.py label dclm      # GPU: -> $CHRYSALIS_DATA/scores/betr/dclm_{train,test}.txt
  python prep/betr.py fit dclm        # CPU: -> $CHRYSALIS_DATA/scores/betr/dclm.bin
  python prep/betr.py score dclm      # CPU, a process per docs file: -> $CHRYSALIS_DATA/scores/betr/dclm.npy

label: embeds up to CAP examples of each TARGETS benchmark and every n-th document of the source with
Qwen/Qwen3-Embedding-0.6B (each text's first MAX_CHARS characters, all as documents: the paper turns an example into
"a single document" of its question, answer and any extra text). Each example ranks the sampled documents by cosine
similarity, and a document's score is its best rank over all examples (the paper's max aggregation), ties broken by
that similarity. The top 10% are positives, written with as many negatives drawn from the other 90%.
fit: a fastText classifier on those labels with the paper's settings (App. A: whitespace words and bigrams, dim 128,
window 10, minCount 5, 5 epochs) but lr 0.5 (fit says why), and its accuracy on the held-out tenth.
score: every document of the source, in read_docs order, as float64 [UTF-8 bytes, the classifier's P(positive) of its
first MAX_CHARS characters (as in training)]. prep/selection.keep trains on DCLM's best documents by it until they hold
15% of its bytes (the paper keeps a share of tokens; the best 15% of documents hold only 11.8%: they run shorter).

Evaluation-blind (§3.6): no target is in our evaluation suite (CORE's 22 tasks, MMLU, GSM8K, MATH, HumanEval) or is a
variant of one, and examples sharing a 13-gram with it are left out (data.dirty). The targets are the paper's Noncore
benchmarks outside our suite that have train or dev splits under permissive licenses (AQuA, PubMedQA, Social IQa and
nine BIG-bench tasks), plus other permissive benchmarks' train sets in the areas our suite measures: knowledge
(TriviaQA, Natural Questions, MedMCQA), science (QASC, ROPES), reading (DROP, CosmosQA) and code (MBPP). Left out: the
paper's AGIEval, BBQ, GPQA, LogiQA, Enterprise PII and simple-arithmetic sets (test splits only, gated or unclear
licenses), SVAMP (built on ASDiv, CC BY-NC) and MathQA (AQuA's problems again).
"""
import argparse
import itertools
import multiprocessing
import os
import random
import sys
import time

import fasttext
import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402  (prep/data.py)
import teacher  # noqa: E402  (prep/teacher.py)

MAX_CHARS = 4096  # what is embedded and classified of each document (62% of DCLM's documents are shorter)
CAP = 500  # examples per benchmark: equal shares, so the large train sets don't crowd out the rest (§3.6)
OUT = f"{data.DATA}/scores/betr"
POS = "__label__1"


def ex(question, answer, *context):
    """A benchmark example as one text: any passage, facts or options, then the question and its answer."""
    q = data.qa(question, answer)
    return q and "\n".join([c.strip() for c in context] + [q])


# the paper's BIG-bench tasks less CORE's six
BIGBENCH = ["conceptual_combinations", "conlang_translation", "elementary_math_qa", "logical_deduction",
            "misconceptions", "novel_concepts", "strange_stories", "strategyqa", "understanding_fables"]
# name: (repo, its train and dev files, row -> text)
TARGETS = {
    "triviaqa": ("mandarjoshi/trivia_qa", ["rc.nocontext/train-00000-of-00001.parquet",  # Apache-2.0 (code and data)
                 "rc.nocontext/validation-00000-of-00001.parquet"], lambda r: ex(r["question"], r["answer"]["value"])),
    "nq_open": ("google-research-datasets/nq_open", ["nq_open/train-00000-of-00001.parquet",  # CC BY-SA 3.0
                "nq_open/validation-00000-of-00001.parquet"], lambda r: ex(r["question"], r["answer"][0])),
    "medmcqa": ("openlifescienceai/medmcqa", ["data/train-00000-of-00001.parquet",  # Apache-2.0
                "data/validation-00000-of-00001.parquet"],
                lambda r: ex(r["question"], r["op" + "abcd"[r["cop"]]] + "\n" + (r["exp"] or ""))),
    "qasc": ("allenai/qasc", ["data/train-00000-of-00001.parquet",  # CC BY 4.0
             "data/validation-00000-of-00001.parquet"],
             lambda r: ex(r["question"], r["choices"]["text"][r["choices"]["label"].index(r["answerKey"])], r["fact1"],
                          r["fact2"])),
    "pubmedqa": ("qiaojin/PubMedQA", ["pqa_artificial/train-00000-of-00001.parquet"],  # MIT; its generated train set
                 lambda r: ex(r["question"], r["long_answer"], " ".join(r["context"]["contexts"]))),
    "siqa": ("allenai/social_i_qa", ["default/train/0000.parquet", "default/validation/0000.parquet"],  # CC BY 4.0
             lambda r: ex(r["question"], r["answer" + "ABC"[int(r["label"]) - 1]], r["context"])),
    "cosmosqa": ("allenai/cosmos_qa", ["default/train/0000.parquet", "default/validation/0000.parquet"],  # CC BY 4.0
                 lambda r: ex(r["question"], r[f"answer{r['label']}"], r["context"])),
    "drop": ("ucinlp/drop", ["data/train-00000-of-00001.parquet",  # CC BY-SA 4.0
             "data/validation-00000-of-00001.parquet"],
             lambda r: ex(r["question"], r["answers_spans"]["spans"][0], r["passage"])),
    "ropes": ("allenai/ropes", ["plain_text/train-00000-of-00001.parquet",  # CC BY 4.0
              "plain_text/validation-00000-of-00001.parquet"],
              lambda r: ex(r["question"], r["answers"]["text"][0], r["background"], r["situation"])),
    "aqua": ("deepmind/aqua_rat", ["raw/train-00000-of-00001.parquet",  # Apache-2.0
             "raw/validation-00000-of-00001.parquet"],
             lambda r: ex(r["question"], r["rationale"], " ".join(r["options"]))),
    "mbpp": ("google-research-datasets/mbpp", ["full/train-00000-of-00001.parquet",  # CC BY 4.0
             "full/validation-00000-of-00001.parquet", "full/prompt-00000-of-00001.parquet"],
             lambda r: "\n".join([r["text"], r["code"], *r["test_list"]])),
    **{f"bigbench_{t}": ("tasksource/bigbench", [f"{t}/train-00000-of-00001.parquet",  # Apache-2.0
                         f"{t}/validation-00000-of-00001.parquet"], lambda r: f"{r['inputs']} {r['targets'][0]}")
       for t in BIGBENCH},
}
CONVERTED = {"allenai/social_i_qa", "allenai/cosmos_qa"}  # script datasets: read from Hugging Face's parquet conversion


def targets(seed=0):
    """Up to CAP examples of each TARGETS benchmark, as texts: a fixed sample of its train and dev splits, less any
    example that shares a 13-gram with the evaluation suite."""
    texts = []
    for name, (repo, files, fn) in TARGETS.items():
        rev = "refs/convert/parquet" if repo in CONVERTED else None
        rows = [r for f in files
                for r in pq.read_table(hf_hub_download(repo, f, repo_type="dataset", revision=rev)).to_pylist()]
        random.Random(seed).shuffle(rows)
        got = [t for t in map(fn, rows[: 2 * CAP]) if t and not data.dirty(t)][:CAP]
        texts += got
        print(f"{name}: {len(got)} of {len(rows):,} examples", flush=True)
    return texts


def embed(model, texts, chunk=8192):
    """Qwen3-Embedding's embeddings of texts' first MAX_CHARS characters, as documents (no instruction): float32
    [n, d] on the CPU, so the shared GPU only ever holds the model and one pack."""
    out, t0 = [], time.time()
    for a in range(0, len(texts), chunk):
        out.append(teacher.embed_texts(model, texts[a:a + chunk], MAX_CHARS).float().cpu())
        done = a + len(out[-1])
        print(f"{done:,} of {len(texts):,} embedded, {done / (time.time() - t0):,.0f}/s", flush=True)
    return torch.cat(out)


def best_rank(t, d, k=1024):
    """BETR's max aggregation: each target (row of t) ranks the documents (rows of d; rows L2-normalized) by cosine
    similarity, and a document's key is its best rank over the targets plus (1 - that similarity) / 4, so ties go to the
    closer match: lower is better. Only each target's top k are ranked; a document in none of them gets inf."""
    k = min(k, len(d))
    best = torch.full((len(d),), float("inf"), dtype=d.dtype, device=d.device)
    ranks = torch.arange(1, k + 1, device=d.device)
    for a in range(0, len(t), 256):
        sim, idx = (t[a:a + 256] @ d.T).topk(k, dim=1)
        best.scatter_reduce_(0, idx.flatten(), (ranks + (1 - sim) / 4).flatten(), "amin")
    return best


def words(text):
    """What the classifier reads of a document: its first MAX_CHARS characters, on one line (fastText splits words on
    spaces)."""
    return " ".join(text[:MAX_CHARS].split())


def label(source, every):
    """BETR's labels for every `every`-th document of the source, balanced (module docstring), as fastText lines: nine
    tenths in {OUT}/{source}_train.txt, a tenth in {OUT}/{source}_test.txt."""
    examples = targets()
    docs = [t[:MAX_CHARS] for t, _ in itertools.islice(data.read_docs(source), 0, None, every)]
    model = teacher.Qwen3("Qwen/Qwen3-Embedding-0.6B")
    key = best_rank(embed(model, examples), embed(model, docs))  # on the CPU: ~5e12 flops, a minute
    del model
    order, n = key.argsort().numpy(), len(docs) // 10
    assert key[order[n - 1]] < float("inf"), "a positive outside every target's top k: raise best_rank's k"
    print(f"{len(examples):,} examples, {len(docs):,} documents: the top 10% have best rank <= "
          f"{int(key[order[n - 1]])}", flush=True)
    rng = np.random.default_rng(0)
    pos, neg = order[:n], rng.choice(order[n:], n, replace=False)
    lines = [f"__label__{y} {words(docs[i])}\n" for y, ids in ((1, pos), (0, neg)) for i in ids]
    rng.shuffle(lines)
    os.makedirs(OUT, exist_ok=True)
    open(f"{OUT}/{source}_test.txt", "w").writelines(lines[: len(lines) // 10])
    open(f"{OUT}/{source}_train.txt", "w").writelines(lines[len(lines) // 10:])


def fit(source):
    """The classifier on label's lines, with its accuracy on the held-out tenth: {OUT}/{source}.bin. The paper's lr
    0.03 was tuned on 2M labeled documents; on DCLM's 54k it underfits (validation accuracy 57%, train 58%), and 0.5
    reaches the plateau (69%; 0.1 to 1.0 with 5 to 50 epochs: 67 to 69%)."""
    clf = fasttext.train_supervised(f"{OUT}/{source}_train.txt", lr=0.5, dim=128, ws=10, minCount=5, epoch=5,
                                    wordNgrams=2, thread=os.cpu_count() // 2, verbose=0)
    n, acc, _ = clf.test(f"{OUT}/{source}_test.txt")
    clf.save_model(f"{OUT}/{source}.bin")
    print(f"classifier: accuracy {acc:.1%} on {n:,} held-out documents (half positive) -> {OUT}/{source}.bin",
          flush=True)


CLF = None  # the classifier, loaded before the score processes fork (they share its memory)


def score_file(path):
    """[UTF-8 bytes, the classifier's P(positive)] of one docs file's documents, in order, with its 5 highest and 5
    lowest documents as (P, first line)."""
    rows, first = [], []
    for batch in itertools.batched(data.read_file(path), 4096):
        labels, probs = CLF.predict([words(t) for t, _ in batch], k=2)
        rows += [(len(t.encode()), dict(zip(lb, pr)).get(POS, 0.0))  # no labels: no words
                 for (t, _), lb, pr in zip(batch, labels, probs)]
        first += [t.strip().split("\n", 1)[0][:100] for t, _ in batch]
    s = np.array(rows, np.float64)
    o = np.argsort(s[:, 1], kind="stable")
    return s, [(s[i, 1], first[i]) for i in [*o[:5], *o[-5:]]]


def score(source):
    """Every document's score (module docstring), then the pool's 5 highest and 5 lowest documents."""
    global CLF
    CLF = fasttext.load_model(f"{OUT}/{source}.bin")
    files, parts, t0 = data.doc_files(source), [], time.time()
    with multiprocessing.get_context("fork").Pool(min(len(files), os.cpu_count() // 2)) as pool:
        for p in pool.imap(score_file, files):
            parts.append(p)
            print(f"{len(parts)} of {len(files)} files, {sum(len(s) for s, _ in parts):,} documents, "
                  f"{time.time() - t0:.0f} s", flush=True)
    s = np.concatenate([s for s, _ in parts])
    np.save(f"{OUT}/{source}.npy", s)
    ends = sorted(e for _, x in parts for e in x)
    print(f"{source}: {len(s):,} documents, mean P(positive) {s[:, 1].mean():.3f} -> {OUT}/{source}.npy", flush=True)
    for title, rows in (("highest", ends[::-1][:5]), ("lowest", ends[:5])):
        print(f"{title}:\n" + "\n".join(f"  {p:.4f}  {line}" for p, line in rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    lb = sub.add_parser("label")
    lb.add_argument("source")
    lb.add_argument("--every", type=int, default=13, help="label every n-th document (13: ~300k of DCLM's 3.9M)")
    for cmd in ("fit", "score"):
        sub.add_parser(cmd).add_argument("source")
    a = ap.parse_args()
    if a.cmd == "label":
        label(a.source, a.every)
    else:
        (fit if a.cmd == "fit" else score)(a.source)
