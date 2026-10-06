"""BETR checks (prep/betr.py), on the CPU, where label ranks. GPU box: python tests/test_betr.py"""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "prep"))
import betr  # noqa: E402


def test_best_rank():
    """best_rank vs a brute-force reference on random unit vectors (float64, so no two similarities tie): every target
    sorts every document, and a document's key is the least rank + (1 - similarity) / 4 over the targets. The same with
    k covering every document; with k = 3, the same where the best rank is at most 3 and inf elsewhere."""
    g = torch.Generator().manual_seed(0)
    t, d = (F.normalize(torch.randn(n, 64, generator=g, dtype=torch.float64), dim=1) for n in (600, 3000))
    sim = t @ d.T
    rank = torch.empty_like(sim).scatter_(1, sim.argsort(1, descending=True),
                                          torch.arange(1, len(d) + 1, dtype=sim.dtype).expand_as(sim))
    ref = (rank + (1 - sim) / 4).min(0).values
    full, top3 = betr.best_rank(t, d, k=len(d)), betr.best_rank(t, d, k=3)
    assert torch.allclose(full, ref, rtol=0, atol=1e-12), (full - ref).abs().max()
    hit = ref < 4
    assert torch.allclose(top3[hit], ref[hit], rtol=0, atol=1e-12) and top3[~hit].isinf().all()
    print(f"ok  best_rank vs a full sort ({len(t)} targets, {len(d)} documents): keys within "
          f"{(full - ref).abs().max().item():.0e}; with k = 3, {hit.sum().item()} documents ranked, the rest inf")


if __name__ == "__main__":
    test_best_rank()
