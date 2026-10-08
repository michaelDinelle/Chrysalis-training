import os

import numpy as np
from tokenizers import Tokenizer

SPECIALS = ["<|bos|>", "<|eos|>", "<|pad|>"] + [f"<|reserved_{i}|>" for i in range(13)]


def load(path):
    return Scaffolded(path)


class Encoded:
    __slots__ = ("ids", "offsets")

    def __init__(self, ids, offsets=None):
        self.ids = ids
        if offsets is not None:
            self.offsets = offsets


class Scaffolded:
    def __init__(self, d):
        self.hf = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
        self.hf.encode_special_tokens = True
        z = np.load(os.path.join(d, "scaffold.npz"))
        self.off, self.flat, self.to_hf = z["off"], z["flat"], z["to_hf"]
        self.len = np.diff(self.off)
        self.new = np.full(len(self.len), -1)
        self.new[self.to_hf] = np.arange(len(self.to_hf))
        nbytes = np.zeros(len(self.len), np.int64)
        for t, h in self.hf.get_vocab().items():
            nbytes[h] = len(t)
        self.nbytes = nbytes[self.to_hf]
        self.nbytes[:len(SPECIALS)] = 0

    def _flat(self, encodings):
        ids = [np.asarray(e.ids, np.int32) for e in encodings]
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
        nb = self.nbytes[ids]
        offsets = enc.offsets
        hf_special = np.flatnonzero(np.asarray(enc.ids) < len(SPECIALS))
        for i, j in zip(np.flatnonzero(ids < len(SPECIALS)), hf_special):
            a, b = offsets[j]
            nb[i] = len(text[a:b].encode())
        u = np.frombuffer(text.encode(), np.uint8)
        char = np.cumsum((u & 0xC0) != 0x80) - 1
        first, has = np.cumsum(nb) - nb, nb > 0
        start, end = np.zeros(len(ids), np.int64), np.zeros(len(ids), np.int64)
        start[has], end[has] = char[first[has]], char[first[has] + nb[has] - 1] + 1
        return list(zip(start.tolist(), end.tolist()))

    def encode(self, text, add_special_tokens=True):
        return self._encoded([self.hf.encode(text, add_special_tokens=add_special_tokens)], [text])[0]

    def encode_batch(self, texts, add_special_tokens=True):
        return self._encoded(self.hf.encode_batch(texts, add_special_tokens=add_special_tokens), texts)

    def encode_batch_fast(self, texts, add_special_tokens=True):
        return self._encoded(self.hf.encode_batch_fast(texts, add_special_tokens=add_special_tokens))

    def decode(self, ids, skip_special_tokens=True):
        return self.hf.decode(self.to_hf[np.asarray(ids, np.int64)].tolist(), skip_special_tokens=skip_special_tokens)

    def token_to_id(self, token):
        h = self.hf.token_to_id(token)
        return None if h is None or self.new[h] < 0 else int(self.new[h])

    def id_to_token(self, i):
        return self.hf.id_to_token(int(self.to_hf[i]))

    def get_vocab_size(self):
        return len(self.to_hf)
