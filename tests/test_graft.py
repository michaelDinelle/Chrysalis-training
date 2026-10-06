"""Memory Grafting tables (prep/graft.py). GPU box: python tests/test_graft.py"""
import os
import random
import sys
import tempfile
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "prep"))
import data  # noqa: E402
import graft  # noqa: E402
import teacher  # noqa: E402
from chrysalis.data import graft_rows, load_graft  # noqa: E402
from chrysalis.tok import load  # noqa: E402

TOP = 5000


def test_tables():
    """prep/graft.py end to end on three sources' first held-out documents (~1.5 MB of text), keeping the top 5,000
    n-grams per order: the counts are exact (a Counter over every n-gram without a special token), graft_rows over
    load_graft's tables finds each position's longest table n-gram inside its document (a lookup of its suffixes), and
    the gathered rows hold the donor's PCA'd states at that n-gram's text: recomputed in another batch (bf16 noise), they
    match their own donor layer better than the layers just below and above it."""
    tok = load(graft.TOKENIZER)
    texts = []
    for source in ("climbmix", "math", "code"):
        size = 0
        for t, _ in data.read_docs(source, "val"):
            texts.append(t)
            size += len(t.encode())
            if size >= 5e5:
                break
    x, lens = tok.encode_np(texts)
    pos = np.arange(len(x)) - np.repeat(np.cumsum(lens) - lens, lens)
    grams = graft.top_ngrams([x], TOP, workers=4)
    xs, index = x.tolist(), {}  # index: n-gram -> table row
    for n in graft.ORDERS:
        seen = Counter(g for g in zip(*(xs[j:len(xs) - n + 1 + j] for j in range(n))) if min(g) >= len(graft.SPECIALS))
        t, c = grams[n]
        assert c.tolist() == sorted(seen.values(), reverse=True)[:TOP], n
        assert all(seen[g] == k for g, k in zip(map(tuple, t.tolist()), c.tolist())), n
        index |= {g: len(index) + i for i, g in enumerate(map(tuple, t.tolist()))}

    with tempfile.TemporaryDirectory() as d:
        graft.save(d, grams)
        graft.states(d)
        hashes, rows, table = load_graft(d)
        hit = graft_rows(x.astype(np.int64), pos, hashes, rows)
        want = [next((index[g] for n in (4, 3, 2) if p >= n - 1 and (g := tuple(xs[i - n + 1:i + 1])) in index), -1)
                for i, p in enumerate(pos)]
        assert hit.tolist() == want
        assert table.dtype == np.uint16 and table.shape == (3 * TOP, 2, 512), (table.dtype, table.shape)

        pca = np.load(f"{d}/pca.npz")
        layers, mean, basis = pca["layers"].tolist(), torch.tensor(pca["mean"]).cuda(), torch.tensor(pca["basis"]).cuda()
        at = sorted(random.Random(0).sample(np.flatnonzero(hit >= 0).tolist(), 64))
        rows_of = {r: g for g, r in index.items()}
        torch._dynamo.reset()  # the compiled layers' caches let go of graft.states' donor
        torch.cuda.empty_cache()
        around = [layer + j for layer in layers for j in (-1, 0, 1)]
        model = teacher.Qwen3("Qwen/Qwen3-4B-Base", depth=around[-1] + 1)
        ref = teacher.last_states(model, [tok.decode(rows_of[hit[i]]) for i in at], around).float().view(len(at), 2, 3, -1)
        ref = torch.einsum("nljd,ldk->nljk", ref - mean[:, None], basis).cpu()
        got = torch.from_numpy(table[hit[at]].astype(np.int16)).view(torch.bfloat16).float()
        cos = F.cosine_similarity(got[:, :, None], ref, dim=-1)  # [hits, layers, (below, the layer, above)]
        med = cos.median(0).values
        assert cos[..., 1].min() > 0.98 and (med[:, 1] > med[:, [0, 2]].amax(1)).all(), med
    print(f"ok  graft tables: exact top {TOP:,} 2-, 3- and 4-gram counts over {len(x):,} tokens; graft_rows finds the "
          f"longest table n-gram at every position ({(hit >= 0).mean():.0%} hit, in-sample); stored states vs the donor's "
          f"recomputed (layers {layers}, PCA to 512) over {len(at)} hits: cosine >= {cos[..., 1].min():.4f}, median "
          f"{' / '.join(f'{m:.4f}' for m in med[:, 1])}, against {' / '.join(f'{m:.4f}' for m in med[:, [0, 2]].amax(1))} "
          f"for the nearest other layer")


if __name__ == "__main__":
    test_tables()
