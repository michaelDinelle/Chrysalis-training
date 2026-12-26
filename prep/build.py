"""Stream, filter and pack the training and validation pools."""
import bisect
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib, io, json, time, zlib
from multiprocessing import get_context
from tempfile import TemporaryDirectory
from pathlib import Path
from urllib.parse import quote, urlparse

import numpy as np

from chrysalis.recipe import MIXES, phase
from chrysalis.tok import load
from prep import sources

tok = load("./tokenizer")


def plan():
    """Size each fixed pool from the original 760-update schedule with 4% headroom."""
    rng = np.random.default_rng(0)
    need = Counter()
    for step in range(760):
        ph = phase(step / 760)
        w = MIXES[ph]
        p = np.array(list(w.values()), float)
        for _ in range(8):
            for i in rng.choice(len(p), 16, p=p / p.sum()):
                need[list(w)[i], ph] += 1
    return {
        n: {"val": 32, **{k: int(np.ceil(v * 1.04)) for (s, k), v in need.items() if s == n}}
        for n in sorted({n for n, _ in need})
    }


def best_fit(lengths, width):
    """Pack long documents first, filling the tightest bin that still fits."""
    free, by_free, bins = [], {}, []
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
    """Repeat BOS and optional source metadata on each piece of a long document."""
    flat, lens = tok.encode_np(texts)
    if meta:
        tags, tag_lens = tok.encode_np([f"{source} {urlparse(u).netloc if u else ''}".strip() for u in urls])
        tag_at = np.concatenate([[0], np.cumsum(tag_lens)])
    out, at = [], 0
    for k, n in enumerate(lens):
        ids = flat[at : at + n]
        at += n
        head = ids[:1]
        if meta:  # 3, 4: <|reserved_0|>, <|reserved_1|>; the tag without its own <|bos|>
            head = np.concatenate([head, [3], tags[tag_at[k] + 1 : tag_at[k + 1]], [4]]).astype(np.uint16)
        body, step = ids[1:], width - len(head)
        out.extend(np.concatenate([head, body[s : s + step]]) for s in range(0, max(1, len(body)), step))
    return out


class Range(io.RawIOBase):
    def __init__(self, u):
        import requests

        self.u = u
        self.pos = 0
        self.s = requests.Session()
        self.start = -1
        self.buf = b""
        self.size = 0
        self.get(0, 0)

    def get(self, a, b):
        for trial in range(8):
            try:
                with self.s.get(
                    self.u + f"?download=true&part={a}-{b}",
                    headers={"Range": f"bytes={a}-{b}"},
                    timeout=75,
                    stream=True,
                ) as r:
                    if r.status_code != 206 or not r.headers["Content-Range"].startswith(f"bytes {a}-"):
                        raise ValueError((r.status_code, r.headers.get("Content-Range")))
                    self.size = int(r.headers["Content-Range"].split("/")[-1])
                    raw = r.content
                    assert len(raw) == b - a + 1
                    self.start = a
                    self.buf = raw
                    return
            except Exception as e:
                print("retry", trial, self.u.split("/")[-1], str(e)[:60], flush=True)
                if trial == 7:
                    raise
                time.sleep(trial * 2 + 1)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, p, w=0):
        self.pos = [0, self.pos, self.size][w] + p
        return self.pos

    def read(self, n=-1):
        p = self.pos
        n = min(n if n >= 0 else self.size, self.size - p)
        if n <= 0:
            return b""
        if not self.start <= p or p + n > self.start + len(self.buf):
            self.get(p, min(self.size, p + max(n, 16 << 20)) - 1)
        self.pos += n
        return self.buf[p - self.start : self.pos - self.start]


def stream(name, val):
    import pyarrow.parquet as pq
    import zstandard

    r, columns, extract, files = sources.SOURCES[name]
    rev = sources.REVISIONS[r]
    for f in files[:1] if val or len(files) == 1 else files[1:]:
        print(name, "reading", f, flush=True)
        fh = Range(f"https://huggingface.co/datasets/{r}/resolve/{rev}/{quote(f)}")
        if f.endswith(".parquet"):
            pf = pq.ParquetFile(fh)
            rows = (row for b in pf.iter_batches(batch_size=256, columns=columns) for row in b.to_pylist())
        else:
            rows = map(
                json.loads, io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf8")
            )
        for row in rows:
            t = extract(row)
            if t and 40 < len(t) < 200000:
                yield t, row.get("url") or ""


def build(name, sizes, scratch):
    overlap = np.load(scratch / "overlap.npy", mmap_mode="r")
    folder = scratch / "train" / name
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    seen = set()
    for split in ["val", "train"]:
        docs = stream(name, split == "val")
        for ph, num in sizes.items():
            if (ph == "val") != (split == "val"):
                continue
            width = 2049 * (8 if ph == "bag" else 1)
            ps = []
            got = 0
            while got < num * width:
                chunk = []
                sz = 0
                while sz < 1200000 and len(chunk) < 1024:
                    t, u = next(docs)
                    h = hashlib.sha256(t.encode()).digest()
                    if h in seen:
                        continue
                    seen.add(h)
                    if sources.dirty(t, overlap):
                        continue
                    chunk.append((t, u))
                    sz += len(t)
                    if got + sz // 5 >= num * width:
                        break
                vals = pieces(tok, *zip(*chunk), name, width, ph not in ("val", "decay"))
                ps.extend(vals)
                got += sum(map(len, vals))
            groups = (
                np.array_split(
                    np.argsort([len(zlib.compress(p.tobytes(), 1)) / len(p) for p in ps], kind="stable"), 4
                )
                if ph == "bag"
                else [np.arange(len(ps))]
            )
            rows = []
            for g in groups:
                bins = best_fit([len(ps[i]) for i in g], width)
                if ph != "bag":
                    rng.shuffle(bins)
                for bn in bins:
                    cat = np.concatenate([ps[g[i]] for i in bn])
                    rr = np.full(width, 2, np.uint16)
                    rr[: len(cat)] = cat
                    rows.append(rr)
            if ph == "bag" and len(rows) > num:
                rows = [rows[i] for i in np.linspace(0, len(rows) - 1, num, dtype=int)]
            arr = np.stack(rows[:num])
            assert arr.shape == (num, width)
            path = folder / (ph + ".bin")
            arr.tofile(path)
            print(name, ph, num, float((arr == 2).mean()), flush=True)


if __name__ == "__main__":
    root = Path.cwd()
    target = root / "data/train"
    if target.exists():
        raise FileExistsError(target)
    assert tok.encode_np(["test"])[0][0] == 0
    with TemporaryDirectory(dir=root / "data") as tmp:
        scratch = Path(tmp)
        np.save(scratch / "overlap.npy", sources.eval_ngrams())
        sizes = plan()
        if sizes.keys() != sources.SOURCES.keys():
            raise ValueError("Training mix and input sources disagree")
        # Each pool has its own seed and files. Start larger pools first.
        order = sorted(sizes, key=lambda name: sum(sizes[name].values()), reverse=True)
        with ProcessPoolExecutor(max_workers=6, mp_context=get_context("spawn")) as pool:
            jobs = [pool.submit(build, name, sizes[name], scratch) for name in order]
            for job in jobs:
                job.result()
        sources.inputs(root, scratch / "train")
        (scratch / "train").rename(target)
