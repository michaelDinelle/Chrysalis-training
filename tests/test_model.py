"""Model / optimizer / loader checks. GPU box: python tests/test_model.py"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chrysalis.data import BOS, Loader  # noqa: E402
from chrysalis.model import Config, Model, Seq  # noqa: E402
from chrysalis.optim import build, orthogonalize  # noqa: E402


def seq_of(lengths):
    cu = np.concatenate([[0], np.cumsum(lengths)])
    pos = np.concatenate([np.arange(n) for n in lengths])
    return Seq(torch.tensor(cu, dtype=torch.int32, device="cuda"), torch.tensor(cu, device="cuda"),
               torch.tensor(pos, device="cuda"), int(max(lengths)))


def test_no_cross_document_leakage():
    """Two documents packed into one stream give the same logits as each run alone."""
    tok = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tokenizer/tokenizer.json")
    for linear, extra in (("gdn", {}), ("kda", {}),
                          ("gdn", dict(residual="attnres", attnres_blocks=2, engram_rows=1009, engram_layers=(0, 2)))):
        torch.manual_seed(0)
        m = Model(Config(vocab=512, d=256, layers=4, d_ff=512, attn_every=2, linear=linear, tokenizer=tok, **extra)).cuda()
        for p in m.parameters():  # zero-init output projections would hide leakage
            p.data.normal_(0, 0.05)
        a, b = torch.randint(1, 512, (300,), device="cuda"), torch.randint(1, 512, (200,), device="cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            packed = m(torch.cat([a, b]), seq_of([300, 200]))
            alone = torch.cat([m(a, seq_of([300])), m(b, seq_of([200]))])
            other = m(torch.cat([torch.randint(1, 512, (300,), device="cuda"), b]), seq_of([300, 200]))
        err = ((packed - alone).norm() / alone.norm()).item()
        assert err < 3e-2, (linear, err)
        # Stronger: changing document a must leave document b's logits bitwise identical.
        assert torch.equal(packed[300:], other[300:]), (linear, (packed[300:] - other[300:]).abs().max().item())
        linear = linear + ("+attnres+engram" if extra else "")
        print(f"ok  no leakage across documents ({linear}): packed vs alone rel.err {err:.1e} (bf16), "
              f"doc b bitwise unchanged when doc a changes")


def test_orthogonalize():
    g = torch.randn(4, 128, 512, device="cuda")
    s = torch.linalg.svdvals(orthogonalize(g).float())
    assert s.min() > 0.5 and s.max() < 1.5, (s.min().item(), s.max().item())
    print(f"ok  Newton-Schulz singular values in [{s.min():.2f}, {s.max():.2f}]")


def test_param_groups():
    m = Model(Config(vocab=512, d=256, layers=4, d_ff=512)).cuda()
    muon, adamw = build(m, 0.01)
    n_muon = sum(p.numel() for g in muon.param_groups for p in g["params"])
    n_adam = sum(p.numel() for g in adamw.param_groups for p in g["params"])
    assert n_muon + n_adam == sum(p.numel() for p in m.parameters())
    no_decay = {id(p) for p in adamw.param_groups[1]["params"]}
    names = [n for n, p in m.named_parameters() if id(p) in no_decay]
    assert all(n.split(".")[-1] in ("A_log", "dt_bias", "sink") for n in names), names
    print(f"ok  param groups: Muon {n_muon / 1e6:.2f}M, AdamW {n_adam / 1e6:.2f}M, no-decay {names[:3]}...")


def test_loader(root="/root/data"):
    ld = Loader(root, {"math": 1}, seq_len=4096, rows=4, split="val", device="cuda")
    x, y, seq = ld.batch()
    cu, pos, xs = seq.cu64.cpu().numpy(), seq.pos.cpu().numpy(), x.cpu().numpy()
    assert cu[0] == 0 and cu[-1] == x.numel() and seq.max_len <= 4096
    for s in cu[:-1]:  # every segment starts at a document start or a row start, at position 0
        assert pos[s] == 0 and (xs[s] == BOS or s % 4096 == 0)
    assert torch.equal(x[1:4096], y[:4095]), "targets are inputs shifted by one"
    print(f"ok  loader: {len(cu) - 1} segments in {x.numel()} tokens, max segment {seq.max_len}")


if __name__ == "__main__":
    test_orthogonalize()
    test_param_groups()
    test_loader()
    test_no_cross_document_leakage()
