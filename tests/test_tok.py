"""Chrysalis 6 tokenizer checks (chrysalis/tok.py). GPU box: python tests/test_tok.py
Trains an 8,192-token Scaffold-BPE on ~30 MB of five sources' held-out documents and tests it on the documents that
follow them, plus edge cases."""
import functools
import glob
import io
import json
import os
import sys
import tempfile
import time
from collections import Counter

import numpy as np
import zstandard
from tokenizers import Tokenizer, pre_tokenizers

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from chrysalis import tok  # noqa: E402

DOCS = os.path.join(os.environ.get("CHRYSALIS_DATA", "/root/data"), "docs")
SOURCES = ["climbmix", "code", "math", "finephrase_math", "reason_web"]
VOCAB = 8192
EDGE = ["", " ", "\n", "0", "000", "1,234,567.89", "x = 12345678901234567890 * 3.14159265358979;\r\n", "7" * 100_001,
        "def f(x):\n    return {'a': [1, 2, 3]}\n\n\n\tpass\r\n", "):\n", "};\r\n\r\n",
        "$\\frac{1}{2} + \\sum_{i=1}^{n} i^2 = 10^{100}$, 2^{64} = 18446744073709551616",
        "naïve café, 日本語のテキスト, 😀👍🏽, Ελληνικά, עברית, العربية, ﷽, é, ​, Ⅻ ½ ²³",
        "a\r\nb\n\n\n\tc\r\r\n   \n  "]


def held_out(source, train_mb=6, test_mb=1):
    """(train, test): the first train_mb MB of text in the source's held-out file, then the next test_mb MB."""
    path = sorted(glob.glob(f"{DOCS}/{source}/val_*.jsonl.zst"))[0]
    train, test, n = [], [], 0
    with open(path, "rb") as fh:
        for line in io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8"):
            t = json.loads(line)["t"]
            (train if n < train_mb * 1e6 else test).append(t)
            n += len(t.encode())
            if n >= (train_mb + test_mb) * 1e6:
                break
    return train, test


@functools.cache
def setup():
    data = {s: held_out(s) for s in SOURCES}
    train = [t for tr, _ in data.values() for t in tr]
    t0 = time.time()
    scaffold = tok.train(train, vocab=VOCAB, path=tempfile.mkdtemp())
    print(f"    trained on {sum(len(t.encode()) for t in train) / 1e6:.0f} MB in {time.time() - t0:.0f} s")
    return scaffold, tok.bpe(train, VOCAB), train, {s: te for s, (_, te) in data.items()}


def test_digits():
    """Right-aligned groups of up to 3 digits, from digit runs of any length in linear time."""
    split = lambda s: [p for p, _ in tok.PRE.pre_tokenize_str(s)]  # noqa: E731
    cases = {"1234567": ["1", "234", "567"], "12": ["12"], "123": ["123"], "1000000": ["1", "000", "000"],
             "abc12345def": ["abc", "12", "345", "def"], "3.14159": ["3", ".", "14", "159"],
             "x1y22": ["x", "1", "y", "22"], "1,234,567.89": ["1", ",", "234", ",", "567", ".", "89"]}
    for s, want in cases.items():
        assert split(s) == want, (s, split(s))
    for n in (10**6, 10**6 + 1, 10**6 + 2):
        s = ("9876543210" * (n // 10 + 1))[:n]
        t0 = time.time()
        parts = split("a" + s + "b")
        dt = time.time() - t0
        assert parts[0] == "a" and parts[-1] == "b" and "".join(parts[1:-1]) == s
        assert len(parts[1]) == (n % 3 or 3) and {len(p) for p in parts[2:-1]} == {3}
        assert dt < 5, dt
    print(f"ok  digits: 1234567 -> {split('1234567')}, 3.14159 -> {split('3.14159')}; a {n:,}-digit run in {dt:.2f} s")


def test_reference():
    """train() replays Algorithm 1 over HF's merges. A literal Algorithm 1 that recounts pairs and standalone tokens
    on the corpus at every step (HF's tie-breaking: higher count, then lower pair ids) must make the same merges,
    stop at the same one and mark the same scaffold tokens."""
    texts, n = [], 0
    for s in SOURCES:
        for t in held_out(s, 0.02, 0)[0]:
            texts.append(t)
            n += len(t.encode())
    vocab = tok.BASE + 250
    mine = tok.train(texts, vocab=vocab, path=tempfile.mkdtemp())
    spec = json.loads(mine.hf.to_str())
    want_scaffold = {mine.hf.id_to_token(int(h)) for h in np.flatnonzero(mine.new < 0)}

    strs = tok.SPECIALS + sorted(pre_tokenizers.ByteLevel.alphabet())
    words = Counter(p for t in texts for p, _ in tok.PRE.pre_tokenize_str(t))
    index = {c: i for i, c in enumerate(strs)}
    words = [([index[c] for c in w], c) for w, c in words.items()]

    def counts():  # pair counts (overlapping, as HF counts them) and standalone token counts
        pairs, alone = Counter(), Counter()
        for w, c in words:
            for x in w:
                alone[x] += c
            for p in zip(w, w[1:]):
                pairs[p] += c
        return pairs, alone

    def merge(w, p, t):  # left to right; returns the new word and how many merges fired
        out, i = [], 0
        while i < len(w):
            if i + 1 < len(w) and (w[i], w[i + 1]) == p:
                out.append(t)
                i += 2
            else:
                out.append(w[i])
                i += 1
        return out, len(w) - len(out)

    def applied(p):
        return sum(merge(w, p, -1)[1] * c for w, c in words)

    best = lambda pairs: min(pairs, key=lambda p: (-pairs[p], p))  # noqa: E731
    merges, scaffold, size = [], set(), tok.BASE
    while size < vocab:
        pairs, alone = counts()
        p = best(pairs)
        q = max(scaffold, key=lambda t: (alone[t], -t), default=None)
        if q is not None and alone[q] >= applied(p):  # Q's head is a scaffold token: it rejoins
            scaffold.discard(q)
            size += 1
            continue
        strs.append(strs[p[0]] + strs[p[1]])
        words = [(merge(w, p, len(strs) - 1)[0], c) for w, c in words]
        merges.append([strs[p[0]], strs[p[1]]])
        size += 1
        pairs, alone = counts()
        head = max([applied(best(pairs))] + [alone[x] for x in scaffold])
        for x in p:
            if x >= tok.BASE and x not in scaffold and alone[x] < head:
                scaffold.add(x)
                size -= 1
    assert merges == spec["model"]["merges"], next(i for i, (a, b) in enumerate(zip(merges, spec["model"]["merges"]))
                                                   if a != b)
    assert {strs[x] for x in scaffold} == want_scaffold, ({strs[x] for x in scaffold} ^ want_scaffold)
    print(f"ok  replay = literal Algorithm 1 on {n / 1e3:.0f} KB: same {len(merges)} merges, same {len(scaffold)} "
          f"scaffold tokens at {vocab} normal tokens")


def test_round_trip():
    T, _, _, test = setup()
    texts = [t for ts in test.values() for t in ts] + EDGE
    for t in texts:
        assert T.decode(T.encode(t, add_special_tokens=False).ids) == t, t[:200]
        assert T.decode(T.encode(t).ids) == t  # <|bos|> is skipped
    for t, e in zip(texts, T.encode_batch(texts)):
        assert T.decode(e.ids, skip_special_tokens=False) == "<|bos|>" + t
    print(f"ok  lossless round trip: {len(texts)} held-out documents (web, code, math, Q&A) and edge cases "
          f"(a 100,001-digit run, CJK, emoji, RTL, combining marks, \\r\\n)")


def test_no_scaffold_out():
    """HF's output over E holds scaffold tokens; ours never does: every id < vocab, and the output equals each HF
    token demolished by the paper's recursion (a scaffold token -> its two children, until none is scaffold)."""
    T, _, _, test = setup()
    texts = [t for ts in test.values() for t in ts] + EDGE
    spec = json.loads(T.hf.to_str())
    ids = spec["model"]["vocab"]
    kids = {ids[a + b]: (ids[a], ids[b]) for a, b in spec["model"]["merges"]}

    @functools.cache
    def demolish(h):
        return (int(T.new[h]),) if T.new[h] >= 0 else demolish(kids[h][0]) + demolish(kids[h][1])

    hits = total = 0
    for e, mine in zip(T.hf.encode_batch(texts), T.encode_batch(texts)):
        hits += sum(T.new[h] < 0 for h in e.ids)
        total += len(e.ids)
        assert mine.ids == [i for h in e.ids for i in demolish(h)]
        assert max(mine.ids) < VOCAB and min(mine.ids) >= 0
    assert hits > 0
    print(f"ok  no scaffold token out: {hits:,} of {total:,} HF tokens were scaffold, all demolished; ids < {VOCAB}")


def test_offsets():
    """HF's offsets: identical to HF's for every token HF emits whole (so for all of them where nothing is demolished),
    and a demolished token's pieces tile its span. eval/core.py's use: the first token after <|bos|> that starts at or
    after the context's end splits the ids into context and continuation, never inside a character."""
    T, _, _, test = setup()
    texts = [t for ts in test.values() for t in ts[:200]] + EDGE + ["<|bos|>hi<|eos|>", "a😀b ꙮ 𝔘𝔫𝔦"]
    whole = pieces = clean = 0
    for t in texts:
        e, mine = T.hf.encode(t), T.encode(t)
        assert len(mine.offsets) == len(mine.ids)
        i = 0
        for h, o in zip(e.ids, e.offsets):
            k = int(T.len[h])
            got = mine.offsets[i:i + k]
            if k == 1:
                assert got == [o], (t[:100], h, o, got)
                whole += 1
            else:
                assert got[0][0] == o[0] and got[-1][1] == o[1] and all(a <= b for a, b in zip(got, got[1:])), (o, got)
                pieces += k
            i += k
        clean += mine.offsets == e.offsets
        starts = [a for a, _ in mine.offsets]
        assert starts == sorted(starts)  # so every token after the first one past the context is continuation too
        for cut in {1, len(t) // 3, len(t) // 2, len(t) - 1} if len(t) > 1 else ():
            s = next((j for j, (a, _) in enumerate(mine.offsets) if j > 0 and a >= cut), len(mine.ids))
            assert T.decode(mine.ids[1:s], False) + T.decode(mine.ids[s:], False) == t  # no character split
    assert pieces > 0
    print(f"ok  offsets: {whole:,} whole tokens match HF's exactly ({clean} of {len(texts)} texts identical "
          f"throughout), {pieces:,} demolished pieces tile their tokens; eval/core.py's context split stays whole")


def test_newlines():
    """No token in E (scaffold tokens too) holds a newline next to anything but whitespace."""
    T, _, _, _ = setup()
    vocab = [T.hf.decode([i], skip_special_tokens=False) for i in range(T.hf.get_vocab_size())]
    bad = [s for s in vocab if ("\n" in s or "\r" in s) and not s.isspace()]
    assert not bad, bad[:20]
    pieces = [T.decode([i]) for i in T.encode("    if (x):\n        return y;\r\n}\n", add_special_tokens=False).ids]
    nl = sum(1 for s in vocab if "\n" in s or "\r" in s)
    print(f"ok  no newline glued to punctuation: {nl} tokens hold a newline, all pure whitespace; code -> {pieces}")


def test_api():
    T, plain, _, test = setup()
    texts = test["code"][:300] + EDGE
    for special in (True, False):
        single = [T.encode(t, add_special_tokens=special).ids for t in texts]
        assert [e.ids for e in T.encode_batch(texts, add_special_tokens=special)] == single
        assert [e.ids for e in T.encode_batch_fast(texts, add_special_tokens=special)] == single
    assert T.encode("hi").ids[0] == T.token_to_id("<|bos|>") == 0 and T.encode_batch([]) == []
    ids, lengths = T.encode_np(texts)
    assert ids.dtype == np.uint16 and lengths.tolist() == [len(e.ids) for e in T.encode_batch(texts)]
    assert ids.tolist() == [i for e in T.encode_batch(texts) for i in e.ids]
    assert len(T.encode_np([])[0]) == 0
    assert T.get_vocab_size() == VOCAB and all(T.token_to_id(T.id_to_token(i)) == i for i in range(VOCAB))
    scaffold = [T.hf.id_to_token(int(h)) for h in np.flatnonzero(T.new < 0)]
    assert all(T.token_to_id(s) is None for s in scaffold)
    assert type(tok.load(os.path.join(ROOT, "tokenizer/tokenizer.json"))) is Tokenizer  # an old tokenizer.json
    merges = json.loads(T.hf.to_str())["model"]["merges"]
    assert json.loads(plain.to_str())["model"]["merges"] == merges[:VOCAB - tok.BASE]  # plain BPE's are a prefix
    text = "see <|bos|> and <|eos|>, then <|reserved_0|>x<|reserved_3|> and <|pad|>"
    ids = T.encode(text).ids
    assert ids[0] == 0 and min(ids[1:]) >= len(tok.SPECIALS) and T.decode(ids) == text, ids
    assert (T.encode_np([text, text])[0] < len(tok.SPECIALS)).sum() == 2
    print("ok  batch = single encodes (with and without <|bos|>) = encode_np; token_to_id / id_to_token round trip; "
          "an old tokenizer.json loads as plain HF; special tokens' names in a document are text")


def test_compression():
    T, plain, _, test = setup()
    n_scaffold = T.hf.get_vocab_size() - VOCAB
    print(f"    {n_scaffold} scaffold tokens ({n_scaffold / VOCAB:.1%} of {VOCAB}), e.g. "
          f"{[T.hf.decode([int(h)]) for h in np.flatnonzero(T.new < 0)[-8:]]}")
    print("    bytes/token, held-out   plain BPE   Scaffold-BPE")
    for s, texts in test.items():
        nb = sum(len(t.encode()) for t in texts)
        a = sum(len(e.ids) for e in plain.encode_batch_fast(texts, add_special_tokens=False))
        b = sum(len(e.ids) for e in T.encode_batch(texts, add_special_tokens=False))
        print(f"    {s:<22} {nb / a:9.3f}   {nb / b:12.3f}  ({a / b - 1:+.2%})")
        assert nb / b > 0.97 * nb / a, s
    print("ok  compression against plain BPE at the same vocabulary")


def test_throughput():
    T, plain, train, _ = setup()
    mb = sum(len(t.encode()) for t in train) / 1e6
    batches = [train[i:i + 1024] for i in range(0, len(train), 1024)]
    paths = {"today (plain HF, prep/data.py's lists to uint16)":
             lambda b: np.concatenate([np.asarray(e.ids, dtype=np.uint16) for e in plain.encode_batch_fast(b)]),
             "Scaffold-BPE encode_batch_fast, same lists": lambda b: np.concatenate(
                 [np.asarray(e.ids, dtype=np.uint16) for e in T.encode_batch_fast(b)]),
             "Scaffold-BPE encode_np": lambda b: T.encode_np(b)[0]}
    rate = {}
    for name, f in paths.items():
        t0 = time.time()
        for b in batches:
            f(b)
        rate[name] = mb / (time.time() - t0)
    print(f"ok  batch encode, {mb:.0f} MB in 1,024-document batches to uint16: "
          + ", ".join(f"{k} {v:.0f} MB/s" for k, v in rate.items()))


if __name__ == "__main__":
    test_digits()
    test_reference()
    test_round_trip()
    test_no_scaffold_out()
    test_offsets()
    test_newlines()
    test_api()
    test_compression()
    test_throughput()
