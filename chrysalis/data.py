"""Loader over prep/data.py shards: weighted sources, rows of seq_len tokens packed into one flat stream.

Segments = documents (split at <|bos|>) clipped to rows; they become `Seq` boundaries so no token attends across a
document. Deterministic from the seed; `state()` / `load_state()` go in checkpoints.
"""
import glob
import json

import numpy as np
import torch

from .model import Seq

BOS = 0


class Loader:
    def __init__(self, root, weights, seq_len, rows, split="train", seed=0, device="cuda"):
        self.names = list(weights)
        p = np.array([weights[n] for n in self.names], dtype=np.float64)
        self.p = p / p.sum()
        self.shards = {n: [np.memmap(f, dtype=np.uint16, mode="r") for f in sorted(glob.glob(f"{root}/tokens/{n}/{split}_*.bin"))]
                       for n in self.names}
        for n, s in self.shards.items():
            assert s, f"no {split} shards for {n} under {root}/tokens/{n}"
        self.seq_len, self.rows, self.device = seq_len, rows, device
        self.rng = np.random.default_rng(seed)

    def sample_rows(self):
        out = np.empty((self.rows, self.seq_len + 1), dtype=np.int64)
        for r, src in enumerate(self.rng.choice(len(self.names), size=self.rows, p=self.p)):
            shards = self.shards[self.names[src]]
            sizes = np.array([len(s) for s in shards], dtype=np.float64)
            s = shards[self.rng.choice(len(shards), p=sizes / sizes.sum())]
            i = self.rng.integers(0, len(s) - self.seq_len - 1)
            out[r] = s[i: i + self.seq_len + 1]
        return out

    def batch(self, rows=None):
        """(inputs [N], targets [N], Seq) with N = rows * seq_len."""
        rows = self.sample_rows() if rows is None else rows
        x, y = rows[:, :-1].reshape(-1), rows[:, 1:].reshape(-1)
        n = x.size
        starts = np.union1d(np.arange(0, n, self.seq_len), np.flatnonzero(x == BOS))
        cu = np.append(starts, n)
        pos = np.arange(n) - np.repeat(starts, np.diff(cu))
        dev = self.device
        seq = Seq(cu32=torch.from_numpy(cu.astype(np.int32)).to(dev, non_blocking=True),
                  cu64=torch.from_numpy(cu).to(dev, non_blocking=True),
                  pos=torch.from_numpy(pos).to(dev, non_blocking=True),
                  max_len=self.seq_len)  # a fixed upper bound: a per-batch value would recompile torch.compile graphs
        torch._dynamo.mark_dynamic(seq.cu32, 0)  # the segment count changes every batch
        torch._dynamo.mark_dynamic(seq.cu64, 0)
        return torch.from_numpy(x).to(dev, non_blocking=True), torch.from_numpy(y).to(dev, non_blocking=True), seq

    def fixed_batches(self, count):
        """Deterministic evaluation batches: consecutive rows from the start of the first shard."""
        s = self.shards[self.names[0]][0]
        span = self.rows * (self.seq_len + 1)
        return [self.batch(np.asarray(s[i * span:(i + 1) * span], dtype=np.int64).reshape(self.rows, -1))
                for i in range(count)]

    def state(self):
        return json.dumps(self.rng.bit_generator.state)

    def load_state(self, s):
        self.rng.bit_generator.state = json.loads(s)
