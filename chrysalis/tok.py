"""Chrysalis 6 tokenizer: byte-level BPE, 65,536 tokens, with three changes against prep/data.py's: Scaffold-BPE
(arXiv 2404.17808), digits in right-aligned groups of up to 3, and punctuation that never absorbs a newline. Train on
the GPU box.

  t = train(texts, vocab=65536, path=f"{DATA}/tok6")  # -> tok6/tokenizer.json (all of E) + tok6/scaffold.npz
  t = load(f"{DATA}/tok6")                            # tokenizers.Tokenizer's API; ids 0..vocab-1, never scaffold
  ids, lengths = t.encode_np(texts)                   # data path: one uint16 array, <|bos|> before every document

Scaffold-BPE. BPE keeps intermediate tokens that rarely occur on their own ("zona", inside "Arizona"). The paper's
Algorithm 1 marks a token scaffold when a merge consumes it and its standalone count falls below the frequency of the
queue's head (the next merge); the token is pushed back into the queue and rejoins the vocabulary if it ever heads it.
Training runs until the non-scaffold vocabulary holds `vocab` tokens. Encoding applies every merge, scaffold tokens
included, then demolishes each scaffold token into its children, recursively, until none is left (Algorithm 2).

Exact, with HF tokenizers doing the work. Marking never changes the segmentation, so Scaffold-BPE merges the same pairs
as plain BPE, in the same order, only more of them. train() lets HF train plain BPE past `vocab` and replays Algorithm 1
over its merges. Every count the replay needs follows from one encode of the training sample: each token string has a
single merge tree (the one encoding it alone gives), so a token's final count passes down to its children. What
differs from the paper: (1) the 256 bytes never become scaffold, since nothing could demolish them; (2) the head's
frequency is the next merge's number of applications, which is its pair count except for pairs of identical tokens
in runs (4 spaces hold 3 overlapping pairs and take 2 merges); (3) unspecified ties: a scaffold token tied with the
next pair rejoins first, and among scaffold tokens the lower id wins. tests/test_tok.py checks the replay against a
literal Algorithm 1 that recounts the corpus at every step.
"""
import heapq
import itertools
import json
import os

import numpy as np
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, processors, trainers

SPECIALS = ["<|bos|>", "<|eos|>", "<|pad|>"] + [f"<|reserved_{i}|>" for i in range(13)]
# prep/data.py's SPLIT with two changes. Digits go in right-aligned groups of up to 3, "1234567" -> 1|234|567: a run's
# head (its length mod 3 digits) is matched only at the run's start, after one possessive scan of the run, and every
# later group in O(1), so any run is linear (the lookahead form \d{1,3}(?=(\d{3})*\b) rescans the rest of the run at
# every group: quadratic). Punctuation takes no trailing newlines: they go to the whitespace clauses, so no token glues
# "):" to "\n". One regex: a second Split stage for the digits made the same tokens 25% slower.
SPLIT = (r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+"""
         r"""|(?<!\p{N})\p{N}{1,2}(?=(?:\p{N}{3})*+(?!\p{N}))|\p{N}{3}"""
         r"""| ?[^\s\p{L}\p{N}]+|\s*[\r\n]+|\s+(?!\S)|\s+""")
PRE = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(SPLIT), behavior="isolated"),
                               pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
BASE = len(SPECIALS) + 256  # HF ids below BASE: the special tokens, then the bytes; merged tokens follow in merge order


def bpe(texts, vocab):
    """Plain byte-level BPE with PRE, trained by HF tokenizers; encoding puts <|bos|> in front."""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = PRE
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.TemplateProcessing(single="<|bos|> $A", special_tokens=[("<|bos|>", 0)])
    tok.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=vocab, min_frequency=2, special_tokens=SPECIALS,
                                                         initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                                         show_progress=False))
    return tok


def train(texts, vocab=65536, *, path):
    """Scaffold-BPE with `vocab` non-scaffold tokens, trained on texts (any iterable of str). Saves path/tokenizer.json
    (the expanded vocabulary E, every merge) and path/scaffold.npz (demolition table, id remap); returns load(path)."""
    texts = list(texts)  # read twice: to train, then to count
    hf = bpe(texts, vocab + vocab // 4)  # past `vocab`: scaffold tokens take extra merges (~6% at 8K and 32K)
    spec = json.loads(hf.to_str())
    ids, merges = spec["model"]["vocab"], spec["model"]["merges"]
    m = len(merges)
    left, right = np.array([ids[a] for a, _ in merges]), np.array([ids[b] for _, b in merges])
    assert [ids[a + b] for a, b in merges] == list(range(BASE, BASE + m))  # one merge per token, ids in merge order

    # f[t]: how often token t is ever formed on the sample (a byte: its count). Final counts from one encode, then every
    # token's count passes down to its two children, parents first.
    f = np.zeros(BASE + m, np.int64)
    for i in range(0, len(texts), 4096):
        enc = hf.encode_batch_fast(texts[i:i + 4096], add_special_tokens=False)
        f += np.bincount(np.fromiter(itertools.chain.from_iterable(e.ids for e in enc), np.int64), minlength=BASE + m)
    for k in range(m - 1, -1, -1):
        f[left[k]] += f[BASE + k]
        f[right[k]] += f[BASE + k]

    # Algorithm 1 over HF's merge order. n[t]: t's standalone count after the merges so far.
    f, left, right = f.tolist(), left.tolist(), right.tolist()
    n = f[:BASE] + [0] * m
    scaffold = [False] * (BASE + m)
    heap = []  # scaffold tokens as (-count, id); counts only fall, so a stale entry is refreshed when it surfaces

    def top():  # (count, id) of the most frequent scaffold token; (0, -1) if there is none
        while heap:
            c, t = heap[0]
            if not scaffold[t]:
                heapq.heappop(heap)
            elif -c != n[t]:
                heapq.heapreplace(heap, (-n[t], t))
            else:
                return -c, t
        return 0, -1

    size, k, rejoined = BASE, 0, 0  # non-scaffold tokens, merges done, scaffold tokens that rejoined
    while size < vocab:
        assert k + 1 < m, "the scaffold tokens took more merges than bpe() trained past vocab"
        c, t = top()
        if t >= 0 and c >= f[BASE + k]:  # a scaffold token heads the queue: back into the vocabulary
            scaffold[t] = False
            heapq.heappop(heap)
            size, rejoined = size + 1, rejoined + 1
            continue
        a, b, t = left[k], right[k], BASE + k
        n[t] = f[t]
        n[a] -= f[t]
        n[b] -= f[t]  # a == b: both children were consumed
        size, k = size + 1, k + 1
        head = max(f[BASE + k], top()[0])  # the queue's new head: the next merge or a scaffold token
        for x in (a, b):
            if x >= BASE and not scaffold[x] and n[x] < head:
                scaffold[x] = True
                heapq.heappush(heap, (-n[x], x))
                size -= 1

    # E = the first k merges. Every HF id h demolishes to flat[off[h]:off[h + 1]], in contiguous non-scaffold ids.
    keep = ~np.array(scaffold[:BASE + k])
    to_hf, new = np.flatnonzero(keep), np.cumsum(keep) - 1
    parts = [[i] for i in new.tolist()]
    for t in np.flatnonzero(~keep).tolist():  # children have lower ids, so theirs are already demolished
        parts[t] = parts[left[t - BASE]] + parts[right[t - BASE]]
    off = np.concatenate([[0], np.cumsum([len(p) for p in parts])])
    flat = np.fromiter(itertools.chain.from_iterable(parts), np.int32, int(off[-1]))
    assert len(to_hf) == vocab and flat.max() < vocab

    spec["model"]["vocab"] = {s: i for s, i in ids.items() if i < BASE + k}
    spec["model"]["merges"] = merges[:k]
    os.makedirs(path, exist_ok=True)
    Tokenizer.from_str(json.dumps(spec)).save(os.path.join(path, "tokenizer.json"))
    np.savez(os.path.join(path, "scaffold.npz"), off=off, flat=flat, to_hf=to_hf)
    print(f"{vocab} tokens + {BASE + k - vocab} scaffold tokens ({rejoined} rejoined after being marked), {k} merges",
          flush=True)
    return load(path)


def load(path):
    """The tokenizer at path: a train() directory or its tokenizer.json. A tokenizer.json without scaffold.npz beside it
    is an older plain BPE and comes back as the HF Tokenizer itself, so old checkpoints keep working."""
    d = path if os.path.isdir(path) else os.path.dirname(path)
    if not os.path.exists(os.path.join(d, "scaffold.npz")):
        return Tokenizer.from_file(path)
    return Scaffolded(d)


class Encoded:
    """What encode() and encode_batch() return, as tokenizers.Encoding: .ids, a list of ints, and .offsets, each id's
    (start, end) characters in the input. encode_batch_fast() leaves .offsets unset (HF fills it with zeros)."""
    __slots__ = ("ids", "offsets")

    def __init__(self, ids, offsets=None):
        self.ids = ids
        if offsets is not None:
            self.offsets = offsets


class Scaffolded:
    """HF's tokenizer over the expanded vocabulary E (Algorithm 2's merges), its output demolished and renumbered with
    numpy: HF id h becomes flat[off[h]:off[h + 1]], one id for a normal token, its non-scaffold children for a
    scaffold token. Decoding maps ids back to HF's and lets its ByteLevel decoder join the bytes."""

    def __init__(self, d):
        self.hf = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
        self.hf.encode_special_tokens = True  # a special token's name written in a document is text: only the template
        # (and the packer) put special ids in, which mark structure (documents, metadata, Dyck brackets, CPLM's gate)
        z = np.load(os.path.join(d, "scaffold.npz"))
        self.off, self.flat, self.to_hf = z["off"], z["flat"], z["to_hf"]
        self.len = np.diff(self.off)
        self.new = np.full(len(self.len), -1)  # HF id -> our id, -1 for a scaffold token
        self.new[self.to_hf] = np.arange(len(self.to_hf))
        nbytes = np.zeros(len(self.len), np.int64)  # a ByteLevel token has one character per byte
        for t, h in self.hf.get_vocab().items():
            nbytes[h] = len(t)
        self.nbytes = nbytes[self.to_hf]
        self.nbytes[:len(SPECIALS)] = 0  # set per occurrence: a special token spans the text it was found in, if any

    def _flat(self, encodings):
        """Every encoding's HF ids demolished into ours, concatenated, and each encoding's length in our ids."""
        ids = [np.asarray(e.ids, np.int32) for e in encodings]  # per document: faster than one fromiter over all
        hn = np.fromiter(map(len, ids), np.int64, len(ids))
        h = np.concatenate([np.zeros(0, np.int32)] + ids)
        n = self.len[h]
        end = np.concatenate([[0], np.cumsum(n)])
        out = self.flat[np.arange(end[-1]) + np.repeat(self.off[h] - end[:-1], n)]
        return out, np.diff(end[np.concatenate([[0], np.cumsum(hn)])])

    def _encoded(self, encodings, texts=None):
        if not encodings:
            return []
        out, lens = self._flat(encodings)
        docs = np.split(out, np.cumsum(lens)[:-1])
        if texts is None:
            return [Encoded(x.tolist()) for x in docs]
        return [Encoded(x.tolist(), self._offsets(x, e, t)) for x, e, t in zip(docs, encodings, texts)]

    def _offsets(self, ids, enc, text):
        """Offsets as HF's ByteLevel gives them: the characters holding a token's first and last byte, so a token that
        starts or ends inside a multi-byte character spans that whole character. Our tokens cover the text's bytes in
        order, which places every demolished piece; a special token covers the text HF found it in (none if added)."""
        nb = self.nbytes[ids]
        offsets = enc.offsets
        hf_special = np.flatnonzero(np.asarray(enc.ids) < len(SPECIALS))
        for i, j in zip(np.flatnonzero(ids < len(SPECIALS)), hf_special):  # never demolished: same order in both
            a, b = offsets[j]
            nb[i] = len(text[a:b].encode())
        u = np.frombuffer(text.encode(), np.uint8)
        char = np.cumsum((u & 0xC0) != 0x80) - 1  # each byte's character: UTF-8 continuation bytes are 10xxxxxx
        first, has = np.cumsum(nb) - nb, nb > 0
        start, end = np.zeros(len(ids), np.int64), np.zeros(len(ids), np.int64)  # (0, 0): a special token HF added
        start[has], end[has] = char[first[has]], char[first[has] + nb[has] - 1] + 1
        return list(zip(start.tolist(), end.tolist()))

    def encode(self, text, add_special_tokens=True):
        return self._encoded([self.hf.encode(text, add_special_tokens=add_special_tokens)], [text])[0]

    def encode_batch(self, texts, add_special_tokens=True):
        return self._encoded(self.hf.encode_batch(texts, add_special_tokens=add_special_tokens), texts)

    def encode_batch_fast(self, texts, add_special_tokens=True):
        return self._encoded(self.hf.encode_batch_fast(texts, add_special_tokens=add_special_tokens))

    def encode_np(self, texts):
        """For tokenizing data: every document's ids with <|bos|> in front, concatenated as one uint16 array, and each
        document's length in tokens (<|bos|> included). No Python lists of our ids, no offsets."""
        assert len(self.to_hf) <= 65536
        out, lens = self._flat(self.hf.encode_batch_fast(texts, add_special_tokens=True))
        return out.astype(np.uint16), lens

    def decode(self, ids, skip_special_tokens=True):
        return self.hf.decode(self.to_hf[np.asarray(ids, np.int64)].tolist(), skip_special_tokens=skip_special_tokens)

    def token_to_id(self, token):
        h = self.hf.token_to_id(token)
        return None if h is None or self.new[h] < 0 else int(self.new[h])

    def id_to_token(self, i):
        return self.hf.id_to_token(int(self.to_hf[i]))

    def get_vocab_size(self):
        return len(self.to_hf)
