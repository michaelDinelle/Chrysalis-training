import collections
import queue
import threading

import numpy as np
import torch

from .model import Seq

BOS, PAD, META_OPEN, META_CLOSE = 0, 2, 3, 4


def padded(cu):
    s = len(cu) - 1
    return np.append(cu, np.full(max(64, 1 << (s - 1).bit_length()) - s, cu[-1]))


def chunk_indices(cu, chunk=64):
    counts = (np.diff(cu) + chunk - 1) // chunk
    seg = np.repeat(np.arange(len(counts)), counts)
    return np.stack([seg, np.arange(len(seg)) - np.repeat(np.cumsum(counts) - counts, counts)], 1).astype(np.int64)


def _fla_chunk_cache():
    try:
        from fla.ops.utils.index import prepare_chunk_indices
    except ImportError:
        return None
    return next((c.cell_contents for c in prepare_chunk_indices.__closure__ or ()
                 if isinstance(c.cell_contents, collections.deque)), None)


FLA_CHUNKS = _fla_chunk_cache()


class Rows:
    def __init__(self, root, phases, seq_len, rows, seed=0, bag=8, window=None, sampled=None, prefix=None,
                 vocab=65536, copy=None):
        self.phases, self.window = phases, window
        self.sampled, self.prefix, self.vocab, self.copy = sampled, prefix, vocab, copy
        self.names = list(dict.fromkeys(n for _, _, w in phases for n in w))
        self.seq_len, self.rows, self.bag = seq_len, rows, bag
        self.count, self.cursor = phases[0][0], {}
        self.rng = np.random.default_rng(seed)
        self.files = {}
        for _, ph, w in phases:
            width = (seq_len + 1) * (bag if ph == "bag" else 1)
            for n in w:
                self.files[n, ph] = np.memmap(f"{root}/{n}/{ph}.bin", dtype=np.uint16, mode="r").reshape(-1, width)

    def phase(self, b):
        return next((ph, w) for start, ph, w in reversed(self.phases) if b >= start)

    def sample_rows(self):
        ph, w = self.phase(self.count)
        self.count += 1
        names = list(w)
        p = np.array([w[n] for n in names], dtype=np.float64)
        rows = []
        for src in self.rng.choice(len(names), size=self.rows, p=p / p.sum()) if len(names) > 1 else [0] * self.rows:
            n = names[src]
            i = self.cursor.get((n, ph), 0) % len(self.files[n, ph])
            self.cursor[n, ph] = i + 1
            rows.append(np.asarray(self.files[n, ph][i], dtype=np.int64))
        return np.stack(rows), ph

    def bagged(self, rows, s):
        b = rows.reshape(rows.shape[0], self.seq_len + 1, s)
        bos = b == BOS
        has = bos.any(2)
        col = np.arange(s)
        last = np.where(has, s - 1 - np.argmax(bos[..., ::-1], 2), 0)
        first = np.where(has, np.argmax(bos, 2), s)
        x = np.where(col >= last[..., None], b, -1)[:, :-1].reshape(-1, s)
        y = np.where(col < first[..., None], b, -1)[:, 1:].reshape(-1, s)
        return x, y, has[:, :-1].reshape(-1)

    def cpu_batch(self):
        rows, ph = self.sample_rows()
        bag = self.bag if ph == "bag" else 1
        meta = (np.cumsum(rows == META_OPEN, 1) - np.cumsum(rows == META_CLOSE, 1) > 0) | (rows == META_CLOSE)
        targets = np.where(meta | (rows == PAD), -1, rows)
        if bag > 1:
            x, _, new_doc = self.bagged(rows, bag)
            y = self.bagged(targets, bag)[1]
        else:
            x, y = rows[:, :-1].reshape(-1), targets[:, 1:].reshape(-1)
            new_doc = x == BOS
        starts = np.union1d(np.arange(0, x.shape[0], self.seq_len), np.flatnonzero(new_doc))
        w = self.window(self.count - 1) if self.window else None
        if w and w < self.seq_len:
            ends = np.append(starts[1:], x.shape[0])
            starts = np.unique(np.concatenate([np.arange(s, e, w) for s, e in zip(starts, ends)]))
        return self.finish(x, y, starts, self.count - 1, self.seq_len)

    def finish(self, x, y, starts, b, max_len):
        n = x.shape[0]
        starts = np.union1d([0], starts)
        pos = np.arange(n) - np.repeat(starts, np.diff(np.append(starts, n)))
        cu = padded(np.append(starts, n))
        pin = lambda a: torch.from_numpy(np.ascontiguousarray(a)).pin_memory()
        out = dict(x=pin(x), y=pin(y), cu32=pin(cu.astype(np.int32)), cu64=pin(cu), pos=pin(pos),
                   chunks=pin(chunk_indices(cu)), max_len=max_len)
        count = self.sampled(b) if self.sampled else 0
        if count:
            from chrysalis.kernels.linear_ce import sampled_candidates

            labels = [y.ravel()]
            if self.prefix is not None:
                labels.append(np.where(y >= 0, self.prefix[np.clip(y, 0, None)], -1).ravel())
            if self.copy is not None:
                labels.append(np.array([self.copy]))
            out["candidates"] = sampled_candidates(torch.from_numpy(np.concatenate(labels)), self.vocab, count,
                                                   b).pin_memory()
        return out

    def to_device(self, b):
        g = {k: v.to("cuda", non_blocking=True) for k, v in b.items() if torch.is_tensor(v)}
        seq = Seq(cu32=g["cu32"], cu64=g["cu64"], pos=g["pos"], cu_cpu=b["cu64"], max_len=b["max_len"])
        if FLA_CHUNKS is not None:
            FLA_CHUNKS.append(((seq.cu64, 64), {"cu_seqlens_cpu": seq.cu_cpu}, g["chunks"]))
        for t in (seq.cu32, seq.cu64, seq.cu_cpu):
            torch._dynamo.mark_dynamic(t, 0)
        return g["x"], g["y"], seq, {k: g[k] for k in ("candidates",) if k in g}

    def batch(self):
        return self.to_device(self.cpu_batch())


def _byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def prefix_tokens(path, specials=16):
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


class Prefetcher:
    """Queue exactly one update at a time so prefetched rows cannot cross a timed phase."""
    def __init__(self, loader, depth=3):
        self.loader, self.q = loader, queue.Queue(maxsize=depth)
        self.requests = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def begin(self, count, phase, mix, window, candidates):
        self.requests.put((count, phase, mix, window, candidates))

    def _run(self):
        try:
            while True:
                count, phase, mix, window, candidates = self.requests.get()
                self.loader.phases = [(0, phase, mix)]
                self.loader.window = window if callable(window) else lambda _: window
                self.loader.sampled = lambda _: candidates
                for _ in range(count):
                    self.q.put(self.loader.cpu_batch())
        except Exception as exc:
            self.q.put(exc)

    def batch(self):
        batch = self.q.get()
        if isinstance(batch, Exception):
            raise batch
        return self.loader.to_device(batch)
