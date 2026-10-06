"""MoME's token groups for Chrysalis 6's tokenizer (arXiv 2609.15126 §3.4, c_grp = 2), built once on the GPU box:

  python prep/mome_rows.py      # -> tokenizer/chrysalis6/mome_rows.npy: each token's memory row, uint16 [65536]

Every row holds two tokens that are near in a reference embedding. Greedy, in descending token frequency (counted over
~100M characters of $CHRYSALIS_DATA/docs, each source's first documents, sources in proportion to their size): each
unpaired token takes its nearest unpaired neighbour by cosine, and the rows are numbered in that order. The paper's
released map reads as built this way (its builder and metric aren't published; research/10x/2026-10-05/impl-specs-a.md
§1). The reference is Qwen3-0.6B-Base's contextual state at each token (reference()): the paper's came from a baseline
run's own embedding, and Chrysalis 4's belongs to the old tokenizer. Qwen's input embedding averaged over a token's
pieces put a token next to every rarer token it begins (' to' with ' toad': 14% of the pairs, 42% of the first 100
rows). train.py puts the map into a new model; checkpoints carry it from there (chrysalis/model.MoME).
"""
import glob
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "prep"))
import data  # noqa: E402  (prep/data.py)
from chrysalis.tok import load  # noqa: E402

TOKENIZER = os.path.join(ROOT, "tokenizer/chrysalis6")


def counts(tok, chars=1e8):
    """Each token's count over ~`chars` characters of the documents, <|bos|> included."""
    size = {s: sum(map(os.path.getsize, glob.glob(f"{data.DATA}/docs/{s}/train_*")))
            for s in os.listdir(f"{data.DATA}/docs")}
    freq = np.zeros(tok.get_vocab_size(), np.int64)
    for s, n in sorted(size.items()):
        texts, left = [], chars * n / sum(size.values())
        for t, _ in data.read_docs(s):
            texts.append(t)
            left -= len(t)
            if left <= 0:
                break
        freq += np.bincount(tok.encode_np(texts)[0], minlength=len(freq))
    return freq


def reference(tok, repo="Qwen/Qwen3-0.6B-Base"):
    """Every token's reference vector: Qwen's residual stream after its middle layer (14 of 28) at the token's last
    piece, the token read after <|endoftext|> (prep/teacher.py at_last, as last_states reads a text). The token's own
    bytes: both tokenizers are byte-level BPE over GPT-2's byte alphabet, so Qwen's BPE runs on our token strings as
    they are, and a token holding part of a character (393 decode to U+FFFD) keeps its bytes. Each channel standardized
    over the vocabulary: one channel holds ~98% of the raw states' squared norm (Qwen's massive activations), which would
    otherwise weigh on every cosine. float32 [V, 1024], on the GPU."""
    import teacher  # prep/teacher.py

    layer = json.load(open(hf_hub_download(repo, "config.json")))["num_hidden_layers"] // 2 - 1
    model = teacher.Qwen3(repo, depth=layer + 1)
    bpe = model.tok.model
    spell = [[model.eot] + [t.id for t in bpe.tokenize(tok.id_to_token(i))] for i in range(tok.get_vocab_size())]
    h = teacher.at_last(model, spell, [layer])[:, 0].float()
    return (h - h.mean(0)) / h.std(0)


def pair(ref, freq):
    """Greedy pairing of the V (even) rows of ref [V, D]: in descending freq (ties: the lower id first), each unpaired
    token takes its nearest unpaired neighbour by cosine (ties: the lower id). Each token's row, int64 [V], the rows
    numbered in that order."""
    e = F.normalize(ref.float(), dim=1)
    free = torch.ones(len(e), dtype=torch.bool, device=e.device)
    row, r = np.full(len(e), -1), 0
    for t in np.argsort(-freq, kind="stable").tolist():
        if row[t] >= 0:
            continue
        free[t] = False
        u = int((e @ e[t]).masked_fill_(~free, -float("inf")).argmax())
        free[u] = False
        row[[t, u]] = r
        r += 1
    return row


if __name__ == "__main__":
    tok = load(TOKENIZER)
    freq = counts(tok)
    row = pair(reference(tok), freq)
    assert (np.bincount(row) == 2).all()
    np.save(os.path.join(TOKENIZER, "mome_rows.npy"), row.astype(np.uint16))
    print(f"{len(row) // 2} rows of 2 tokens from {freq.sum():,} counted tokens ({(freq == 0).sum()} never seen); "
          f"the first rows:", flush=True)
    for r in range(16):
        print(r, [tok.decode([t], skip_special_tokens=False) for t in np.flatnonzero(row == r)])
