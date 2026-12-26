import os, sys, io, json, time, random, zlib, bisect, hashlib, traceback, requests, zstandard
from urllib.parse import urlparse, quote
from pathlib import Path
from prep import data
import numpy as np, pyarrow.parquet as pq

sys.path.insert(0, ".")
from chrysalis.tok import load
from prep.selection import pieces, best_fit

data.EVAL = np.load("eval.npy", mmap_mode="r")
tok = load("./tokenizer")


def encode(ts):
    a, b = tok._flat(tok.hf.encode_batch_fast(ts, add_special_tokens=True))
    return a.astype(np.uint16), b


tok.encode_np = encode
assert encode(["test"])[0][0] == 0
catalog = json.load(open("catalog.json"))
plan = json.load(open("plan.json"))


class Range(io.RawIOBase):
    def __init__(self, u):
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


def stream(name, record, val):
    key = {"code_py": "code", "tpt": "reason_math_qwen"}.get(name, name)
    r, rev, files = catalog[key]
    if key == "code":
        files = [f for f in files if ("/py/" in f) == (name == "code_py")]
    _, _, suffix, columns, extract = data.SOURCES[key]
    if columns and key in data.URLS:
        columns = columns + ["url"]
    for f in files[:1] if val or len(files) == 1 else files[1:]:
        record.append(f)
        print(name, "reading", f, flush=True)
        fh = Range(f"https://huggingface.co/datasets/{r}/resolve/{rev}/{quote(f)}")
        if suffix == ".parquet":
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


def build(name):
    folder = Path("packed") / name
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "meta.json").exists():
        return
    rng = np.random.default_rng(0)
    seen = set()
    meta = {"train": [], "val": [], "dirty": 0}
    for split in ["val", "train"]:
        docs = stream(name, meta[split], split == "val")
        for ph, num in plan[name].items():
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
                    if data.dirty(t):
                        meta["dirty"] += 1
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
            meta[ph + ".bin"] = [num, width, hashlib.sha256(arr).hexdigest(), float((arr == 2).mean())]
            print(name, ph, num, meta[ph + ".bin"][-1], flush=True)
    (folder / "meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        try:
            build(name)
        except Exception:
            traceback.print_exc()
