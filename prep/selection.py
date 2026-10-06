"""Chrysalis 6's document selection and packing, run on the GPU box after prep/data.py docs (research/10x/2026-10-05).

  python prep/selection.py ref climbmix --ckpt checkpoints/chrysalis-4/step_0007238   # -> $DATA/scores/chrysalis4/climbmix.npy
  python prep/selection.py pack --steps 7238 ...                                     # -> $DATA/c6/<source>/<phase>.bin

ref: MiniPLM's reference model (arXiv 2410.17215): Chrysalis 4's log-likelihood of each document's first 1,024
characters, the same text prep/teacher.py scores with the teacher. A document's MiniPLM score is
(log p_teacher - log p_reference) / bytes: high where the teacher knows something the small model hasn't learned.
Saved per document, in read_docs order: [bytes, predicted tokens, sum of log-probabilities], float64.

pack: keeps each source's better half by that score (DCLM: its benchmark-ranked share, scores/betr/dclm.npy), tokenizes
it with Chrysalis 6's tokenizer, and packs it best-fit into the rows chrysalis/data.Packed reads: per phase (bags, token
rows, the decay's rows with metadata, then without) as many rows as the run's mix draws from the source, with spare,
every document read once; the first rows of the run easy to hard (zlib compressibility, arXiv 2506.11300), the rest
shuffled. Also each source's held-out documents as tokens/<source>/val_000.bin for train.py's validation, and with
--dyck, c6/dyck/dyck.bin: procedural pre-pretraining's k-Shuffle Dyck rows, read before the run's step 0.
"""
import argparse
import bisect
import json
import os
import random
import sys
import time
import zlib
from urllib.parse import urlparse

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "prep"))
import data  # noqa: E402  (prep/data.py)
from chrysalis.generate import load  # noqa: E402
from chrysalis.model import Seq  # noqa: E402

MAX_CHARS = 1024  # both models score each document's first 1,024 characters (prep/teacher.py --max-chars 1024)


@torch.no_grad()
def doc_logprobs(model, docs, rows=4096, size=32768):
    """Per document (token ids, <|bos|> first): (sum of log p(x_t | x_<t) over t >= 1, t - 1 tokens), one pack. The pack
    is padded to exactly `size` tokens with one more segment (<|pad|>s, ignored): a fixed shape, so the Triton kernels
    (FLA's, K6, K7) compile and tune once instead of once per pack size."""
    pad = size - sum(len(d) for d in docs)
    assert pad >= 0, "a pack longer than its size"
    n_docs, docs = len(docs), docs + ([[2] * pad] if pad else [])
    lens = torch.tensor([len(d) for d in docs])
    cu = torch.cat([torch.zeros(1, dtype=torch.long), lens.cumsum(0)])
    idx = torch.cat([torch.as_tensor(d) for d in docs]).cuda()
    pos = torch.cat([torch.arange(n) for n in lens.tolist()]).cuda()
    seq = Seq(cu.int().cuda(), cu.cuda(), pos, size, cu_cpu=cu)  # max_len fixed too: no recompiles
    nxt, lp = torch.cat([idx[1:], idx.new_zeros(1)]), torch.empty(len(idx), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):  # generate.load keeps the Linear weights in bf16
        h = model.trunk(idx, seq)
        for a in range(0, len(idx), rows):  # logits a few thousand rows at a time: never the whole [N, vocab]
            lp[a:a + rows] = model.logits(h[a:a + rows]).log_softmax(-1).gather(1, nxt[a:a + rows, None])[:, 0]
    keep = torch.cat([pos[1:] != 0, pos.new_zeros(1, dtype=torch.bool)])  # position t predicts t + 1 in its document
    seg = torch.repeat_interleave(torch.arange(len(docs), device="cuda"), lens.cuda())
    sums = torch.zeros(len(docs), device="cuda", dtype=torch.float64).index_add_(0, seg[keep], lp[keep].double())
    return sums.cpu()[:n_docs], (lens - 1).double()[:n_docs]


def ref(source, ckpt, pack_tokens=32768, part=(0, 1)):
    """Chrysalis 4's scores for one source's documents (every n-th from the i-th with part (i, n))."""
    model, _ = load(ckpt, torch.device("cuda"))
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.path.join(ROOT, "tokenizer/tokenizer.json"))  # Chrysalis 4's own tokenizer
    out = f"{data.DATA}/scores/chrysalis4"
    os.makedirs(out, exist_ok=True)
    i, n = part
    rows, batch, total, t0 = [], [], 0, time.time()

    def flush():
        nonlocal batch, total
        enc = tok.encode_batch_fast([t for t, _ in batch])  # <|bos|> first (the template)
        ids, nbytes, s = [e.ids for e in enc], [len(t.encode()) for t, _ in batch], 0
        while s < len(ids):  # packs of ~pack_tokens tokens
            e, size = s, 0
            while e < len(ids) and (size + len(ids[e]) <= pack_tokens or e == s):
                size, e = size + len(ids[e]), e + 1
            sums, npred = doc_logprobs(model, ids[s:e])
            rows.extend(zip(nbytes[s:e], npred.tolist(), sums.tolist()))
            total, s = total + size, e
        batch = []
        print(f"{source}: {len(rows)} documents, {total / (time.time() - t0):.0f} tokens/s", flush=True)

    for k, (text, _) in enumerate(data.read_docs(source)):
        if k % n == i:
            batch.append((text[:MAX_CHARS], None))
            if len(batch) == 8192:
                flush()
    if batch:
        flush()
    np.save(f"{out}/{source}{f'_p{i}' if n > 1 else ''}.npy", np.array(rows, dtype=np.float64))


def scores(folder, source):
    """A source's per-document scores (all parts, in read_docs order), or None if none exist."""
    import glob

    files = sorted(glob.glob(f"{data.DATA}/scores/{folder}/{source}.npy") +
                   glob.glob(f"{data.DATA}/scores/{folder}/{source}_p*.npy"))
    if not files:
        return None
    if len(files) == 1:
        return np.load(files[0])
    parts = [np.load(f) for f in files]  # part i holds documents i, i + n, ...: interleave them back
    out = np.empty((sum(len(p) for p in parts), parts[0].shape[1]))
    for i, p in enumerate(parts):
        out[i::len(parts)] = p
    return out


def keep(source, share=0.5, betr_share=0.15):
    """The documents of a source to train on (sorted indices into read_docs order): DCLM's best by its
    benchmark-targeted rank (prep/betr.py) until they hold betr_share of its bytes, else the top share by MiniPLM's
    score, else all (with a note) if a score is missing."""
    if source == "dclm":
        s = scores("betr", source)  # [bytes, score]
        if s is not None:
            o = np.argsort(-s[:, 1], kind="stable")
            return np.sort(o[: np.searchsorted(s[o, 0].cumsum(), betr_share * s[:, 0].sum()) + 1])
    t, r = scores("Qwen3-0.6B-Base", source), scores("chrysalis4", source)
    if t is not None and r is not None and len(t) == len(r):
        assert np.allclose(t[:, 0], r[:, 0]), f"{source}: the two passes scored different text"
        score = (t[:, 2] - r[:, 2]) / np.maximum(t[:, 0], 1)  # log p_T - log p_ref per byte
        return np.sort(np.argsort(-score, kind="stable")[: int(share * len(score))])
    print(f"NOTE {source}: no complete MiniPLM scores, keeping every document", flush=True)
    return None


def best_fit(lengths, width):
    """Best-fit decreasing: item lengths (each <= width) into bins of `width`, each item into the fullest bin it fits.
    Returns a list of bins, each a list of item indices. Bins are grouped by free space (at most width + 1 kinds), so a
    placement is a bisect over those kinds."""
    free, by_free, bins = [], {}, []  # free: sorted distinct free spaces that have bins; by_free: space -> bin ids
    for i in np.argsort(-np.asarray(lengths), kind="stable"):
        n = int(lengths[i])
        j = bisect.bisect_left(free, n)
        if j < len(free):
            space = free[j]
            b = by_free[space].pop()
            if not by_free[space]:
                del by_free[space]
                free.pop(j)
        else:
            space, b = width, len(bins)
            bins.append([])
        bins[b].append(i)
        left = space - n
        if left > 0:
            if left not in by_free:
                bisect.insort(free, left)
                by_free[left] = []
            by_free[left].append(b)
    return bins


def pieces(tok, texts, urls, source, width, meta):
    """Each document as token-id arrays of at most width: [<|bos|>, (metadata), document], split if longer, each piece
    behind the same header: chrysalis/data.py starts a document at every <|bos|>, so a piece best_fit places after
    another document never attends to it. The metadata is the source and the url's domain between <|reserved_0|> and
    <|reserved_1|> (MeCo, arXiv 2501.01956)."""
    flat, lens = tok.encode_np(texts)  # <|bos|> before each document; lengths include it
    if meta:
        tags, tag_lens = tok.encode_np([f"{source} {urlparse(u).netloc if u else ''}".strip() for u in urls])
        tag_at = np.concatenate([[0], np.cumsum(tag_lens)])
    out, at = [], 0
    for k, n in enumerate(lens):
        ids = flat[at: at + n]
        at += n
        head = ids[:1]
        if meta:  # 3, 4: <|reserved_0|>, <|reserved_1|>; the tag without its own <|bos|>
            head = np.concatenate([head, [3], tags[tag_at[k] + 1: tag_at[k + 1]], [4]]).astype(np.uint16)
        body, step = ids[1:], width - len(head)
        out.extend(np.concatenate([head, body[s: s + step]]) for s in range(0, max(1, len(body)), step))
    return out


# Procedural pre-pretraining's tokens: the 24 ids no text holds, <|reserved_2|> to <|reserved_12|> (0-4 are <|bos|>,
# <|eos|>, <|pad|> and the metadata brackets) and the 13 bytes UTF-8 never uses (0xC0, 0xC1, 0xF5-0xFF). Too few for a
# token per bracket (the papers have 128), so a bracket is two tokens, as each of Yamaguchi et al.'s integers is: open
# or close with its type's high octal digit (16 ids), then the type's low digit (8 ids).
DYCK_IDS = np.array([*range(5, 16), 140, 141, *range(193, 204)])


def shuffle_dyck(rng, n):
    """A balanced 64-Shuffle Dyck word of n brackets (n even): t opens a bracket of type t, 64 + t closes one; each type
    balances on its own and types interleave freely. Hu et al.'s generator (arXiv 2502.19249, Fig. 10) at Yamaguchi et
    al.'s settings (2609.39827, Table 5: k 64, depth 1-8, p_open 0.5): open a uniform type with probability 0.5, else
    close one of the open types, drawn uniformly; open when none is, close at depth 8. Where the papers truncate the
    word, it closes once the brackets left only just cover the open ones (Jiang et al., 2601.21725), so it balances."""
    count, opened, out, depth = [0] * 64, [], [], 0
    for left in range(n, 0, -1):
        if depth == 0 or (depth < 8 and left > depth and rng.random() < 0.5):
            t = rng.randrange(64)
            count[t] += 1
            if count[t] == 1:
                opened.append(t)
            depth += 1
        else:
            t = rng.choice(opened)
            count[t] -= 1
            if count[t] == 0:
                opened.remove(t)
            depth -= 1
            t += 64
        out.append(t)
    return out


def dyck_rows(n, width, seed=0):
    """n rows of `width` tokens for train.py's Dyck phase: a balanced word of (width - 1) / 2 brackets, two tokens each
    (DYCK_IDS), then <|pad|>, whose target is dropped. No <|bos|>: each row is one segment."""
    rng, out = random.Random(seed), np.full((n, width), 2, dtype=np.uint16)
    for r in range(n):
        b = np.array(shuffle_dyck(rng, (width - 1) // 2))
        out[r, :-1] = DYCK_IDS[np.stack([b // 8, 16 + b % 8], 1).ravel()]
    return out


def pack(plan, tokenizer, spare=1.25, buckets=4, seed=0):
    """Every source's rows for the run in `plan` (see __main__). Row files: $DATA/c6/<source>/<phase>.bin, uint16
    [rows, width]: bag rows (seq + 1) * bag wide, the rest seq + 1; <|pad|> (2) fills a row's tail."""
    from chrysalis.tok import load

    tok = load(tokenizer)
    seq, accum, rows_per_batch, steps = plan["seq_len"], plan["accum"], plan["rows"], plan["steps"]
    if plan["dyck"]:  # exactly the rows train.py's Dyck phase reads: one source, in order
        os.makedirs(f"{data.DATA}/c6/dyck", exist_ok=True)
        need = int(plan["dyck"] * steps) * accum * rows_per_batch
        dyck_rows(need, seq + 1, seed).tofile(f"{data.DATA}/c6/dyck/dyck.bin")
    tst, decay = int(plan["tst_frac"] * steps), int(steps * (1 - plan["decay_frac"]))
    meta_until = max(decay, int(plan["meta_until"] * steps))
    phases = [("bag", 0, tst, plan["bag_mix"] or plan["mix"]), ("tok", tst, decay, plan["mix"]),
              ("decay_meta", decay, meta_until, plan["decay_mix"]), ("decay", meta_until, steps, plan["decay_mix"])]
    rng = np.random.default_rng(seed)
    for name in sorted({n for _, _, _, w in phases for n in w}):
        out = f"{data.DATA}/c6/{name}"
        os.makedirs(out, exist_ok=True)
        chosen = keep(name)
        chosen = None if chosen is None else set(chosen.tolist())
        docs = [d for k, d in enumerate(data.read_docs(name)) if chosen is None or k in chosen]
        order, at, report = rng.permutation(len(docs)), 0, {"docs": len(docs)}

        def draw(width, meta, tokens):  # the next documents in order, as pieces, until they hold `tokens`
            nonlocal order, at
            ps, got = [], 0
            while got < tokens:
                if at >= len(order):  # the pool ran out: a second pass, in another order (at most 2 for MoEs)
                    order = np.concatenate([order, rng.permutation(len(docs))])
                    report["repeated"] = True
                chunk = order[at: at + 4096]
                at += len(chunk)
                new = pieces(tok, [docs[i][0] for i in chunk], [docs[i][1] for i in chunk], name, width, meta)
                ps.extend(new)
                got += sum(len(p) for p in new)
            return ps

        for ph, a, b, w in phases:
            if name not in w or b <= a:
                continue
            width = (seq + 1) * (plan["bag"] if ph == "bag" else 1)
            need = int((b - a) * accum * rows_per_batch * w[name] / sum(w.values()) * spare) + 1
            rows = []
            while len(rows) < need:  # best-fit leaves rows ~99% full: a short top-up pass at most
                ps = draw(width, ph != "decay", (need - len(rows)) * width)
                if ph == "bag":  # the run's first rows (its first 20% of steps) easy to hard by compressibility
                    ease = np.array([len(zlib.compress(p.tobytes())) / max(1, 2 * len(p)) for p in ps])
                    groups = np.array_split(np.argsort(ease, kind="stable"), buckets)
                else:
                    groups = [np.arange(len(ps))]
                for g in groups:
                    bins = best_fit([len(ps[i]) for i in g], width)
                    if ph != "bag":
                        rng.shuffle(bins)
                    for bn in bins:
                        r = np.full(width, 2, dtype=np.uint16)  # <|pad|>
                        cat = np.concatenate([ps[g[i]] for i in bn])
                        r[: len(cat)] = cat
                        rows.append(r)
            np.stack(rows[:need]).tofile(f"{out}/{ph}.bin")
            report[ph] = dict(rows=need, width=width)
            print(f"{name} {ph}: {need} rows of {width}", flush=True)
        vt, vl = tok.encode_np([t for t, _ in data.read_docs(name, "val")])
        os.makedirs(f"{data.DATA}/tokens/{name}", exist_ok=True)
        vt.astype(np.uint16).tofile(f"{data.DATA}/tokens/{name}/val_000.bin")
        report["val_tokens"] = int(len(vt))
        json.dump(report, open(f"{out}/meta.json", "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("ref")
    r.add_argument("source")
    r.add_argument("--ckpt", required=True)
    r.add_argument("--part", default="0/1")
    p = sub.add_parser("pack")
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--seq-len", type=int, default=4096)
    p.add_argument("--accum", type=int, default=16)
    p.add_argument("--rows", type=int, default=4, help="rows per micro-batch")
    p.add_argument("--bag", type=int, default=8)
    p.add_argument("--tst-frac", type=float, default=0.2)
    p.add_argument("--decay-frac", type=float, default=0.45)
    p.add_argument("--meta-until", type=float, default=0.85)
    p.add_argument("--dyck", type=float, default=0.0, help="share of the steps on k-Shuffle Dyck first (train.py)")
    p.add_argument("--mix", required=True)
    p.add_argument("--bag-mix", default="", help="the bag phase's mix, when not --mix (TPT's thoughts feed token rows only)")
    p.add_argument("--decay-mix", required=True)
    p.add_argument("--tokenizer", default=os.path.join(ROOT, "tokenizer/chrysalis6"))
    a = ap.parse_args()
    if a.cmd == "ref":
        ref(a.source, a.ckpt, part=tuple(int(x) for x in a.part.split("/")))
    else:
        parse = lambda m: {k: float(v) for k, v in (kv.split("=") for kv in m.split(",") if kv)}  # noqa: E731
        pack(dict(steps=a.steps, seq_len=a.seq_len, accum=a.accum, rows=a.rows, bag=a.bag, tst_frac=a.tst_frac,
                  decay_frac=a.decay_frac, meta_until=a.meta_until, dyck=a.dyck, mix=parse(a.mix),
                  bag_mix=parse(a.bag_mix), decay_mix=parse(a.decay_mix)),
             a.tokenizer)
