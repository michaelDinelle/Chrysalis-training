"""Loader over prep/data.py shards: weighted sources, rows of seq_len tokens packed into one flat stream.

Segments = documents (split at <|bos|>) clipped to rows; they become `Seq` boundaries so no token attends across a
document. Deterministic from the seed; `state()` / `load_state()` go in checkpoints.
"""
import collections
import functools
import glob
import json

import numpy as np
import torch

from .model import Seq

BOS = 0


def padded(cu):
    """Segment boundaries cu with empty segments appended up to a power of two, at least 64: a run's batches then come in
    a few segment counts, not one each, and so do the input shapes of train.py's CUDA graphs (a recording per shape).
    An empty segment is no work for varlen attention or FLA's kernels, and holds no chunk (chunk_indices)."""
    s = len(cu) - 1
    return np.append(cu, np.full(max(64, 1 << (s - 1).bit_length()) - s, cu[-1]))


def chunk_indices(cu, chunk=64):
    """FLA's prepare_chunk_indices on the host: (segment, chunk within it) for every 64-token chunk, int64 [C, 2]."""
    counts = (np.diff(cu) + chunk - 1) // chunk
    seg = np.repeat(np.arange(len(counts)), counts)
    return np.stack([seg, np.arange(len(seg)) - np.repeat(np.cumsum(counts) - counts, counts)], 1).astype(np.int64)


def _fla_chunk_cache():
    """The identity-keyed result cache of FLA's prepare_chunk_indices (fla.utils.tensor_cache), or None."""
    try:
        from fla.ops.utils.index import prepare_chunk_indices
    except ImportError:
        return None
    return next((c.cell_contents for c in prepare_chunk_indices.__closure__ or ()
                 if isinstance(c.cell_contents, collections.deque)), None)


FLA_CHUNKS = _fla_chunk_cache()


class Loader:
    def __init__(self, root, weights, seq_len, rows, split="train", seed=0, device="cuda", switch=None, bags=None):
        """weights: sampling weights by source. switch: (batch index, weights) to change the mix from that batch on
        (the decay-phase curriculum). bags: (batch index, s) for token superposition until that batch: each position
        is a bag of s tokens, so a row reads s times as many. Both are tied to the batch count, not wall-clock, so
        prefetching and resume stay exact."""
        self.switch, self.bags = switch, bags
        self.names = list(dict.fromkeys([*weights, *(switch[1] if switch else {})]))
        self.p = self._probs(weights)
        self.p_after = self._probs(switch[1]) if switch else None
        self.count = 0  # batches drawn
        self.shards = {n: [np.memmap(f, dtype=np.uint16, mode="r") for f in sorted(glob.glob(f"{root}/tokens/{n}/{split}_*.bin"))]
                       for n in self.names}
        for n, s in self.shards.items():
            assert s, f"no {split} shards for {n} under {root}/tokens/{n}"
        self.seq_len, self.rows, self.device = seq_len, rows, device
        self.rng = np.random.default_rng(seed)

    def _probs(self, weights):
        p = np.array([weights.get(n, 0.0) for n in self.names], dtype=np.float64)
        return p / p.sum()

    def sample_rows(self):
        bag = self.bags[1] if self.bags and self.count < self.bags[0] else 1
        width = (self.seq_len + 1) * bag
        out = np.empty((self.rows, width), dtype=np.int64)
        p = self.p_after if self.switch and self.count >= self.switch[0] else self.p
        self.count += 1
        for r, src in enumerate(self.rng.choice(len(self.names), size=self.rows, p=p)):
            shards = self.shards[self.names[src]]
            sizes = np.array([len(s) for s in shards], dtype=np.float64)
            s = shards[self.rng.choice(len(shards), p=sizes / sizes.sum())]
            i = self.rng.integers(0, len(s) - width)
            out[r] = s[i: i + width]
        return out

    def cpu_batch(self, rows=None):
        """Everything a step needs, as pinned CPU tensors (safe to build on a background thread)."""
        rows = self.sample_rows() if rows is None else rows
        bag = rows.shape[1] // (self.seq_len + 1)
        if bag > 1:
            x, y, new_doc = self.bagged(rows, bag)
        else:
            x, y = rows[:, :-1].reshape(-1), rows[:, 1:].reshape(-1)
            new_doc = x == BOS
        n = x.shape[0]
        starts = np.union1d(np.arange(0, n, self.seq_len), np.flatnonzero(new_doc))
        pos = np.arange(n) - np.repeat(starts, np.diff(np.append(starts, n)))
        cu = padded(np.append(starts, n))
        pin = lambda a: torch.from_numpy(np.ascontiguousarray(a)).pin_memory()
        return dict(x=pin(x), y=pin(y), cu32=pin(cu.astype(np.int32)), cu64=pin(cu), pos=pin(pos), chunks=pin(chunk_indices(cu)))

    def bagged(self, rows, s):
        """Token superposition (research/10): rows of (seq_len + 1) * s tokens as seq_len positions, each a bag of s
        tokens that predicts the next bag. Bags stay inside documents: a bag holding a <|bos|> keeps only the tokens from
        its last <|bos|> on (it starts a document), and a bag's targets stop at the next document's <|bos|>. -1 marks a
        dropped slot. Returns (inputs [N, s], targets [N, s], positions that start a document [N])."""
        b = rows.reshape(rows.shape[0], self.seq_len + 1, s)
        bos = b == BOS
        has = bos.any(2)
        col = np.arange(s)
        last = np.where(has, s - 1 - np.argmax(bos[..., ::-1], 2), 0)
        first = np.where(has, np.argmax(bos, 2), s)
        x = np.where(col >= last[..., None], b, -1)[:, :-1].reshape(-1, s)
        y = np.where(col < first[..., None], b, -1)[:, 1:].reshape(-1, s)
        return x, y, has[:, :-1].reshape(-1)

    def to_device(self, b):
        dev = self.device
        g = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
        seq = Seq(cu32=g["cu32"], cu64=g["cu64"], pos=g["pos"], cu_cpu=b["cu64"],
                  max_len=self.seq_len)  # a fixed upper bound: a per-batch value would recompile torch.compile graphs
        if FLA_CHUNKS is not None:  # FLA finds this batch's chunk indices in its cache instead of building them with a
            FLA_CHUNKS.append(((seq.cu64, 64), {"cu_seqlens_cpu": seq.cu_cpu}, g["chunks"]))  # blocking copy (a sync)
        for t in (seq.cu32, seq.cu64, seq.cu_cpu):  # the segment count changes every batch
            torch._dynamo.mark_dynamic(t, 0)
        return g["x"], g["y"], seq

    def batch(self, rows=None):
        """(inputs [N], targets [N], Seq) with N = rows * seq_len."""
        return self.to_device(self.cpu_batch(rows))

    def fixed_batches(self, count):
        """Deterministic evaluation batches: consecutive rows from the start of the first shard."""
        s = self.shards[self.names[0]][0]
        span = self.rows * (self.seq_len + 1)
        return [self.batch(np.asarray(s[i * span:(i + 1) * span], dtype=np.int64).reshape(self.rows, -1))
                for i in range(count)]

    def state(self):
        return json.dumps(dict(rng=self.rng.bit_generator.state, count=self.count))

    def load_state(self, s):
        s = json.loads(s)
        self.rng.bit_generator.state, self.count = s["rng"], s["count"]


PAD, META_OPEN, META_CLOSE = 2, 3, 4  # <|pad|>, <|reserved_0|>, <|reserved_1|>: metadata goes between the last two


class Packed(Loader):
    """Chrysalis 6's loader over prep/selection.py's packed rows (research/10x/2026-10-05): each source's documents packed
    best-fit into rows, in a fixed order per phase, every row read once. A row is drawn from a source by the phase's mix
    weights, as Loader draws its windows, and that source's next row is taken. Rows hold:
      [<|bos|>, <|reserved_0|>, metadata..., <|reserved_1|>, document...]: the metadata (source, url domain) is context
      only, so the targets that predict it are dropped; prefixless rows simply start a document; <|pad|> fills a row's
      tail and is never a target; a document longer than a row continues in its own rows.
    phases: [(first batch index, phase name, weights)] in order, e.g. bags, then token rows, then the decay's rows with
      metadata, then without (MeCo's cooldown); a phase named "bag" holds rows of (seq_len + 1) * bag tokens. Batches are
      numbered from the first phase's start: procedural pre-pretraining's "dyck" phase starts below 0, before the run's
      step 0. A phase with one source draws nothing from the RNG, so the batches after it are the same as without it.
    window(batch) -> int: the context-ramp cap on segment length (SkyLadder), or None: a document is split into
      windows of at most that many positions, each its own segment.
    kd: the number of teacher slots in the token phases' target files (<phase>.kd.bin: per position its teacher's
      sampled next tokens and counts, uint16 ids then uint8 counts), or 0.
    graft: (sorted n-gram hashes, their table rows) for Memory Grafting, or None: each position's longest matching 2-4
      gram that ends there, within its document."""

    def __init__(self, root, phases, seq_len, rows, seed=0, device="cuda", bag=8, window=None, kd=0, graft=None,
                 sampled=None, prefix=None, vocab=65536, copy=None):
        """sampled(batch index) -> candidate count, 0 for the full softmax: the sampled-softmax head's candidates
        (kernels.linear_ce.sampled_candidates) are built here, from every label the batch carries (its targets, the
        teacher's samples, prefix[targets] with prefix the byte-prefix token table, a numpy array), and copy, CPLM's
        <copy> id, whose column K1 reads in every batch."""
        self.phases, self.window, self.kd, self.graft = phases, window, kd, graft
        self.sampled, self.prefix, self.vocab, self.copy = sampled, prefix, vocab, copy
        self.names = list(dict.fromkeys(n for _, _, w in phases for n in w))
        self.seq_len, self.rows, self.device, self.bag = seq_len, rows, device, bag
        self.count, self.cursor = phases[0][0], {}
        self.rng = np.random.default_rng(seed)
        self.files, self.kd_files = {}, {}
        for _, ph, w in phases:
            width = (seq_len + 1) * (bag if ph == "bag" else 1)
            for n in w:
                f = f"{root}/c6/{n}/{ph}.bin"
                self.files[n, ph] = np.memmap(f, dtype=np.uint16, mode="r").reshape(-1, width)
                if kd and ph not in ("bag", "dyck"):
                    self.kd_files[n, ph] = np.memmap(f"{root}/c6/{n}/{ph}.kd.bin", dtype=np.uint8, mode="r").reshape(
                        -1, width, 3 * kd)

    def phase(self, b):
        return next((ph, w) for start, ph, w in reversed(self.phases) if b >= start)

    def sample_rows(self):
        ph, w = self.phase(self.count)
        self.count += 1
        names = list(w)
        p = np.array([w[n] for n in names], dtype=np.float64)
        rows, kd = [], []
        for src in self.rng.choice(len(names), size=self.rows, p=p / p.sum()) if len(names) > 1 else [0] * self.rows:
            n = names[src]
            i = self.cursor.get((n, ph), 0)
            self.cursor[n, ph] = i + 1
            rows.append(np.asarray(self.files[n, ph][i], dtype=np.int64))  # IndexError: the pool ran out (prep sizes it)
            if (n, ph) in self.kd_files:
                kd.append(np.asarray(self.kd_files[n, ph][i]))
        return np.stack(rows), (np.stack(kd) if kd else None), ph

    def cpu_batch(self, rows=None):
        rows, kd, ph = self.sample_rows()
        bag = self.bag if ph == "bag" else 1
        # metadata (<|reserved_0|> through <|reserved_1|>) and padding are inputs only: never a target
        meta = (np.cumsum(rows == META_OPEN, 1) - np.cumsum(rows == META_CLOSE, 1) > 0) | (rows == META_CLOSE)
        targets = np.where(meta | (rows == PAD), -1, rows)
        if bag > 1:
            x, _, new_doc = self.bagged(rows, bag)
            y = self.bagged(targets, bag)[1]  # the same bags (bagged reads <|bos|>, which is never masked)
        else:
            x, y = rows[:, :-1].reshape(-1), targets[:, 1:].reshape(-1)
            new_doc = x == BOS
        n = x.shape[0]
        starts = np.union1d(np.arange(0, n, self.seq_len), np.flatnonzero(new_doc))
        w = self.window(self.count - 1) if self.window else None
        if w and w < self.seq_len:  # context ramp: segments of at most w positions
            ends = np.append(starts[1:], n)
            starts = np.unique(np.concatenate([np.arange(s, e, w) for s, e in zip(starts, ends)]))
        pos = np.arange(n) - np.repeat(starts, np.diff(np.append(starts, n)))
        cu = padded(np.append(starts, n))
        pin = lambda a: torch.from_numpy(np.ascontiguousarray(a)).pin_memory()  # noqa: E731
        out = dict(x=pin(x), y=pin(y), cu32=pin(cu.astype(np.int32)), cu64=pin(cu), pos=pin(pos),
                   chunks=pin(chunk_indices(cu)))
        if kd is not None:  # [N, slots] teacher ids and counts for each position's next token
            kd = kd[:, :-1].reshape(n, -1)
            out["kd_ids"] = pin(np.ascontiguousarray(kd[:, :2 * self.kd]).view(np.uint16).astype(np.int64))
            # none where no target is predicted (metadata, padding): KD drops those rows, and LIFT would feed them forward
            out["kd_cnt"] = pin(kd[:, 2 * self.kd:].astype(np.float32) * (y >= 0)[:, None])
        count = self.sampled(self.count - 1) if self.sampled else 0
        if count:
            from kernels.linear_ce import sampled_candidates

            labels = [y.ravel()]
            if "kd_ids" in out:
                labels.append(out["kd_ids"].numpy().ravel())
            if self.prefix is not None:
                labels.append(np.where(y >= 0, self.prefix[np.clip(y, 0, None)], -1).ravel())
            if self.copy is not None:
                labels.append(np.array([self.copy]))
            out["candidates"] = sampled_candidates(torch.from_numpy(np.concatenate(labels)), self.vocab, count,
                                                   self.count - 1).pin_memory()
        if self.graft is not None and bag == 1:  # the matched rows' donor states, gathered here on the loader thread
            hashes, table_rows, table = self.graft
            hit = graft_rows(x, pos, hashes, table_rows)
            states = np.where((hit >= 0)[:, None, None], table[hit.clip(min=0)], 0)  # [N, layers, dim], bf16 bits
            out["graft"] = torch.from_numpy(states).view(torch.bfloat16).pin_memory()
            out["graft_hit"] = pin(hit >= 0)  # the mask, not zero rows: a PCA-centred state of zero is a mean state
        return out

    def to_device(self, b):
        x, y, seq = super().to_device(b)
        extra = {k: b[k].to(self.device, non_blocking=True) for k in ("kd_ids", "kd_cnt", "graft", "graft_hit", "candidates")
                 if k in b}
        return x, y, seq, extra

    def state(self):
        return json.dumps(dict(rng=self.rng.bit_generator.state, count=self.count,
                               cursor=[[n, ph, i] for (n, ph), i in self.cursor.items()]))

    def load_state(self, s):
        s = json.loads(s)
        self.rng.bit_generator.state, self.count = s["rng"], s["count"]
        self.cursor = {(n, ph): i for n, ph, i in s["cursor"]}


@functools.lru_cache(maxsize=None)
def load_graft(folder):
    """Memory Grafting's tables from prep/graft.py: (per n-gram order, its sorted hashes; per order, each hash's table
    row; the donor states [rows, layers, dim] as bf16 bits, memory-mapped from host RAM). Once per folder in a process:
    the loader and the model's own lookups (Model.graft_lookup) share them."""
    z = np.load(f"{folder}/ngrams.npz")
    table = np.load(f"{folder}/states.npy", mmap_mode="r")
    return {n: z[f"h{n}"] for n in (2, 3, 4)}, {n: z[f"r{n}"] for n in (2, 3, 4)}, table


def _byte_decoder():
    """GPT-2's ByteLevel map back from its printable characters to bytes."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def prefix_tokens(path, specials=16):
    """For every token id, the id of the token spelling its longest proper byte prefix (modded-nanogpt record #88's
    second target), or -1 (single bytes, special tokens). LongTensor [vocab]."""
    from chrysalis.tok import load

    tok, dec = load(path), _byte_decoder()
    vocab = tok.get_vocab_size()
    spell = [None] * specials + [bytes(dec[ch] for ch in tok.id_to_token(i)) for i in range(specials, vocab)]
    index = {b: i for i, b in enumerate(spell) if b is not None}
    out = torch.full((vocab,), -1, dtype=torch.long)
    for i in range(specials, vocab):
        b = spell[i]
        for k in range(len(b) - 1, 0, -1):
            if b[:k] in index:
                out[i] = index[b[:k]]
                break
    return out


def ngram_hashes(x, pos, n):
    """A 64-bit hash of the n-gram ending at each position (x[t-n+1..t]), or 0 where it would cross the document start
    (pos < n - 1). prep/graft.py keys its tables with this function, so its hashes find these."""
    h = np.zeros(len(x), dtype=np.uint64)
    for j in range(n):
        h = h * np.uint64(1_000_003) + np.roll(x, j).astype(np.uint64) + np.uint64(1)
    h[pos < n - 1] = 0
    return h


def graft_rows(x, pos, hashes, rows):
    """Memory Grafting's lookup (arXiv 2605.20948): each position's longest 4-, 3- or 2-gram ending there that is in the
    table (hashes: per order, sorted; rows: per order, the table row of each hash), else -1. int32 [N]."""
    return suffix_rows([np.where(pos >= j, np.roll(x, j), -1) for j in range(4)], hashes, rows)


def suffix_rows(ago, hashes, rows):
    """graft_rows for tokens given with their history, as evaluation packs and decoding have it (Model.graft_lookup):
    ago[j], each position's token j back along its document (ago[0] its own), -1 where the document has none. The
    n-gram hashes are ngram_hashes'."""
    out = np.full(len(ago[0]), -1, dtype=np.int32)
    for n in (4, 3, 2):  # longest first: a shorter match never overwrites a longer one
        h = np.zeros(len(out), dtype=np.uint64)
        for j in range(n):
            h = h * np.uint64(1_000_003) + ago[j].astype(np.uint64) + np.uint64(1)
        h[np.min(ago[:n], 0) < 0] = 0
        i = np.searchsorted(hashes[n], h).clip(max=len(hashes[n]) - 1)
        hit = (hashes[n][i] == h) & (h != 0) & (out < 0)
        out[hit] = rows[n][i[hit]]
    return out


class Prefetcher:
    """Builds batches on a background thread, `depth` ahead, so the GPU never waits on the loader.

    Each queued batch carries the loader's RNG state *after* it was drawn; state() reports it for the last batch
    handed out, so a checkpoint resumes exactly at the next unconsumed batch however many were prefetched.
    """

    def __init__(self, loader, depth=3):
        import queue
        import threading

        self.loader, self.q = loader, queue.Queue(maxsize=depth)
        self._state = loader.state()
        self._stop = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while not self._stop:
            b = self.loader.cpu_batch()
            self.q.put((b, self.loader.state()))

    def batch(self):
        b, self._state = self.q.get()
        return self.loader.to_device(b)

    def state(self):
        return self._state

    def close(self):
        self._stop = True
        try:
            while True:
                self.q.get_nowait()
        except Exception:
            pass
