"""Memory Grafting's frozen tables (arXiv 2605.20948), run on the GPU box after prep/data.py docs:

  python prep/graft.py count     # -> $CHRYSALIS_DATA/graft/ngrams.npz, then the hit rate on held-out documents
  python prep/graft.py states    # -> $CHRYSALIS_DATA/graft/states.npy and pca.npz

count (CPU, in parallel): every 8th training document of every source, tokenized with Chrysalis 6's tokenizer, and the
exact count of every 2-, 3- and 4-gram in it that holds no special token. The top 1M of each order are the table's
rows: 2-grams by count, then 3-grams, then 4-grams. Saved per order n: k<n>, the n-grams [K, n] by row, and c<n>, their
counts; h<n>, their 64-bit hashes (chrysalis/data.ngram_hashes), sorted, and r<n>, each hash's row: what
chrysalis/data.graft_rows looks up in the loader. Counting is exact: each n-gram is packed into a 64-bit key, 16 bits
per token, and a hash of the key splits them into 128 groups; one pass over the sample per order and group counts that
group's keys with np.unique, so a worker holds 1/128 of the sample's n-grams at a time.
states (GPU, in batches): Qwen/Qwen3-4B-Base's residual stream after ~10% and ~60% of its layers (4 and 22 of 36) at
the last token of each n-gram's text, read with Qwen's tokenizer after <|endoftext|> (prep/teacher.py last_states).
A PCA per layer, fit on 65,536 random rows, takes them to 512 dims, kept in bf16: states.npy [rows, 2, 512] as bf16
bits (uint16), which chrysalis/data.load_graft memory-maps. pca.npz holds each layer's mean and basis [2560, 512].
"""
import argparse
import functools
import glob
import io
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import zstandard
from huggingface_hub import hf_hub_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "prep"))
import data  # noqa: E402  (prep/data.py)
from chrysalis.tok import SPECIALS, load  # noqa: E402

TOKENIZER = os.path.join(ROOT, "tokenizer/chrysalis6")
ORDERS = (2, 3, 4)
GROUP_BITS, CHUNK = 7, 1 << 16  # counting: 2**7 key groups, one pass each; positions per step (cache-sized)
MIX = np.uint64(0x9E3779B97F4A7C15)  # Fibonacci hashing: a key's top bits after this multiply pick its group
TOK = SAMPLE = None  # the parent's tokenizer and token sample, which the workers inherit (fork)


def _shard(path, every):
    """Every every-th document of one shard of saved documents (prep/data.py save_docs), tokenized: one uint16 array,
    <|bos|> before each document."""
    with open(path, "rb") as fh:
        lines = io.BufferedReader(zstandard.ZstdDecompressor().stream_reader(fh))
        texts = [json.loads(line)["t"] for i, line in enumerate(lines) if i % every == 0]
    return np.concatenate([np.zeros(0, np.uint16)] + [TOK.encode_np(texts[i:i + 4096])[0]
                                                      for i in range(0, len(texts), 4096)])


def sample(every, workers):
    """Every every-th training document of every source, tokenized: (one token array per shard, the shards' sources)."""
    paths = sorted(glob.glob(f"{data.DATA}/docs/*/train_*.jsonl.zst"))
    with mp.get_context("fork").Pool(workers) as pool:
        return list(pool.imap(functools.partial(_shard, every=every), paths)), [p.split("/")[-2] for p in paths]


def ngrams(x, n, a, b):
    """The n-grams of token stream x ending at positions [a, b) (a >= n - 1) that hold no special token, each packed
    into a uint64 key, 16 bits per token, the first token highest."""
    key, ok = np.zeros(b - a, np.uint64), np.ones(b - a, bool)
    for j in range(n - 1, -1, -1):  # x[t - j]: the n-gram ending at t, first token first
        w = x[a - j: b - j]
        key = key << np.uint64(16) | w
        ok &= w >= len(SPECIALS)
    return key[ok]


def _group(task):
    """Exact counts of the order-n keys in group g over the whole sample: the `keep` most frequent (keys, counts),
    and how many distinct keys the group holds."""
    n, g, keep = task
    parts = []
    for x in SAMPLE:
        for a in range(n - 1, len(x), CHUNK):
            k = ngrams(x, n, a, min(a + CHUNK, len(x)))
            parts.append(k[(k * MIX) >> np.uint64(64 - GROUP_BITS) == g])
    keys, counts = np.unique(np.concatenate(parts), return_counts=True)
    top = np.lexsort((keys, -counts))[:keep]
    return keys[top], counts[top], len(keys)


def top_ngrams(sample, top, workers):
    """The `top` most frequent n-grams of each order in sample (token arrays of whole documents), exactly counted:
    {n: (n-grams [K, n] uint16, counts)}, most frequent first, ties by key."""
    global SAMPLE
    SAMPLE = sample  # the workers inherit it (fork): shared, never copied
    keep = 4 * (top >> GROUP_BITS) + 1  # a group holds ~1/128 of the top: 4x that, checked below
    tasks = [(n, g, keep) for n in ORDERS for g in range(1 << GROUP_BITS)]
    with mp.get_context("fork").Pool(workers) as pool:
        res = pool.map(_group, tasks)
    out = {}
    for n in ORDERS:
        got = [r for t, r in zip(tasks, res) if t[0] == n]
        keys, counts = np.concatenate([k for k, _, _ in got]), np.concatenate([c for _, c, _ in got])
        best = np.lexsort((keys, -counts))[:top]
        cut = counts[best[-1]]
        assert all(len(c) == m or c[-1] <= cut for _, c, m in got), "a group dropped n-grams above the cutoff"
        out[n] = (np.stack([(keys[best] >> np.uint64(16 * (n - 1 - i))).astype(np.uint16) for i in range(n)], 1),
                  counts[best])
    return out


def save(folder, grams):
    """ngrams.npz from top_ngrams' output (the module docstring has its layout)."""
    from chrysalis.data import ngram_hashes  # here: importing it initializes CUDA (FLA), which the forks must not see

    out, row = {}, 0
    for n in ORDERS:
        t, c = grams[n]
        h = ngram_hashes(t.reshape(-1).astype(np.int64), np.tile(np.arange(n), len(t)), n)[n - 1::n]
        o = np.argsort(h)
        assert (np.diff(h[o]) > 0).all(), f"two {n}-grams share a hash"
        out |= {f"k{n}": t, f"c{n}": c, f"h{n}": h[o], f"r{n}": (row + o).astype(np.int32)}
        row += len(t)
    os.makedirs(folder, exist_ok=True)
    np.savez(f"{folder}/ngrams.npz", **out)


def hit_rate(folder, weights, mb=2):
    """The share of positions in each source's held-out documents (their first mb MB of text, <|bos|> excluded) that
    match a table n-gram as the loader looks them up, by the longest order matched, and the mean over sources weighted
    by `weights`."""
    from chrysalis.data import graft_rows

    z = np.load(f"{folder}/ngrams.npz")
    hashes, rows = {n: z[f"h{n}"] for n in ORDERS}, {n: z[f"r{n}"] for n in ORDERS}
    ends = np.cumsum([len(z[f"k{n}"]) for n in ORDERS])  # each order's rows end here
    print("held-out hit rate     any  4-gram  3-gram  2-gram  positions", flush=True)
    mean = np.zeros(4)
    for source, w in weights.items():
        texts, size = [], 0
        for t, _ in data.read_docs(source, "val"):
            texts.append(t)
            size += len(t.encode())
            if size >= mb * 1e6:
                break
        x, lens = TOK.encode_np(texts)
        pos = np.arange(len(x)) - np.repeat(np.cumsum(lens) - lens, lens)
        hit = graft_rows(x.astype(np.int64), pos, hashes, rows)[pos > 0]
        by = np.bincount(np.searchsorted(ends, hit[hit >= 0], side="right"), minlength=3)[::-1] / len(hit)
        share = np.concatenate([[by.sum()], by])
        mean += w * share / sum(weights.values())
        print(f"{source:<20} {share[0]:6.1%} {share[1]:7.1%} {share[2]:7.1%} {share[3]:7.1%}  {len(hit):,}", flush=True)
    print(f"{'mean (sample share)':<20} {mean[0]:6.1%} {mean[1]:7.1%} {mean[2]:7.1%} {mean[3]:7.1%}", flush=True)


def count(folder, every, top, workers):
    """The count command: sample, count, save, then the hit rate on held-out documents."""
    global TOK
    os.environ["TOKENIZERS_PARALLELISM"] = "false"  # one thread per worker
    TOK = load(TOKENIZER)
    t0 = time.time()
    shards, sources = sample(every, workers)
    tokens = {}
    for s, x in zip(sources, shards):
        tokens[s] = tokens.get(s, 0) + len(x)
    print(f"{time.strftime('%H:%M:%S')} sample: every {every}th training document of {len(tokens)} sources, "
          f"{sum(tokens.values()) / 1e9:.2f}B tokens in {time.time() - t0:.0f} s", flush=True)
    grams = top_ngrams(shards, top, workers)
    for n in ORDERS:
        c = grams[n][1]
        print(f"{time.strftime('%H:%M:%S')} {n}-grams: top {len(c):,}, seen {c[0]:,} down to {c[-1]:,} times", flush=True)
    save(folder, grams)
    hit_rate(folder, tokens)


def states(folder, donor="Qwen/Qwen3-4B-Base", dim=512, fit=65536, batch=1024):
    """The states command (the module docstring has the layout). Light on GPU memory, which other jobs share (~6 GB):
    only the donor's layers up to the deeper one are loaded, a pack holds `batch` texts, and the PCA is fit on the CPU."""
    import torch

    import teacher  # prep/teacher.py

    z = np.load(f"{folder}/ngrams.npz")
    tok = load(TOKENIZER)
    texts = [tok.decode(t) for n in ORDERS for t in z[f"k{n}"]]  # by row
    depth = json.load(open(hf_hub_download(donor, "config.json")))["num_hidden_layers"]
    layers = [round(f * depth) - 1 for f in (0.1, 0.6)]  # 0-based: the stream after 4 and 22 of Qwen3-4B's 36 layers
    model = teacher.Qwen3(donor, depth=layers[-1] + 1)
    run = lambda rows: teacher.last_states(model, [texts[i] for i in rows], layers).float()  # noqa: E731

    pick = np.sort(np.random.default_rng(0).choice(len(texts), min(fit, len(texts)), replace=False))
    h = torch.cat([run(pick[a:a + batch]).cpu() for a in range(0, len(pick), batch)])  # [fit, layers, d]
    mean, basis = h.mean(0), []
    for i, layer in enumerate(layers):
        c = h[:, i] - mean[i]
        e, v = torch.linalg.eigh((c.T @ c).double())  # ascending
        basis.append(v[:, -dim:].flip(1).float())
        norm = h[:, i].norm(dim=-1)
        print(f"donor layer {layer} (0-based): {dim} dims keep {(e[-dim:].sum() / e.sum()).item():.1%} of the variance; "
              f"{(norm > 4 * norm.median()).float().mean().item():.1%} of the rows have over 4x the median norm",
              flush=True)
    basis = torch.stack(basis)  # [layers, d, dim]
    np.savez(f"{folder}/pca.npz", mean=mean.numpy(), basis=basis.numpy(), layers=np.array(layers))
    mean, basis = mean.cuda(), basis.cuda()

    out = np.lib.format.open_memmap(f"{folder}/states.npy", "w+", np.uint16, (len(texts), len(layers), dim))
    t0 = time.time()
    for a in range(0, len(texts), batch):
        p = torch.einsum("nld,ldk->nlk", run(range(a, min(a + batch, len(texts)))) - mean, basis)
        out[a:a + batch] = p.bfloat16().view(torch.int16).cpu().numpy().view(np.uint16)
        done = min(a + batch, len(texts))
        if a // batch % 256 == 255 or done == len(texts):
            rate = done / (time.time() - t0)
            print(f"{time.strftime('%H:%M:%S')} states: {done:,} / {len(texts):,} rows, {rate:,.0f} rows/s, "
                  f"{(len(texts) - done) / rate / 60:.0f} min left", flush=True)
    out.flush()
    print(f"states.npy: {out.shape} bf16, {out.nbytes / 1e9:.2f} GB; peak GPU memory "
          f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("count")
    c.add_argument("--every", type=int, default=8, help="sample every n-th training document of every source")
    c.add_argument("--top", type=int, default=1_000_000, help="n-grams kept per order")
    c.add_argument("--workers", type=int, default=8)
    s = sub.add_parser("states")
    for p in (c, s):
        p.add_argument("--out", default=f"{data.DATA}/graft")
    a = ap.parse_args()
    if a.cmd == "count":
        count(a.out, a.every, a.top, a.workers)
    else:
        states(a.out)
