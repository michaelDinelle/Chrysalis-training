"""Loader over prep/data.py shards: weighted sources, rows of seq_len tokens packed into one flat stream.

Segments = documents (split at <|bos|>) clipped to rows; they become `Seq` boundaries so no token attends across a
document. Deterministic from the seed; `state()` / `load_state()` go in checkpoints.
"""
import collections
import glob
import json

import numpy as np
import torch

from .model import Seq

BOS = 0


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
        cu = np.append(starts, n)
        pos = np.arange(n) - np.repeat(starts, np.diff(cu))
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
