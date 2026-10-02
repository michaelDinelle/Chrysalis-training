"""Model / optimizer / loader checks. GPU box: python tests/test_model.py"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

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
    """Exact information-flow test: backprop from document B's logits; the gradient reaching document A's inputs
    must be exactly zero. (Comparing outputs is not exact with MoE: bf16 noise from a different batch shape can flip a
    top-k expert choice without any information crossing the boundary.)"""
    tok = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tokenizer/tokenizer.json")
    for name, linear, extra in (("gdn", "gdn", {}), ("kda", "kda", {}),
                                ("gdn+attnres+engram+moe", "gdn", dict(residual="attnres", attnres_blocks=2, engram_rows=1009,
                                                                       engram_layers=(0, 2), moe_experts=8))):
        torch.manual_seed(0)
        m = Model(Config(vocab=512, d=256, layers=4, d_ff=512, attn_every=2, linear=linear, tokenizer=tok, **extra)).cuda()
        for p in m.parameters():  # zero-init output projections would hide leakage
            p.data.normal_(0, 0.05)
        a, b = torch.randint(1, 512, (300,), device="cuda"), torch.randint(1, 512, (200,), device="cuda")
        grab = {}

        def keep(mod, inp, out):
            out.retain_grad()
            grab["x"] = out

        h = m.embed.register_forward_hook(keep)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = m(torch.cat([a, b]), seq_of([300, 200]))
        h.remove()
        logits[300:].float().pow(2).sum().backward()
        g = grab["x"].grad
        assert g[300:].abs().sum() > 0, name
        assert g[:300].abs().max().item() == 0.0, (name, g[:300].abs().max().item())
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            alone = torch.cat([m(a, seq_of([300])), m(b, seq_of([200]))])
        err = ((logits.detach() - alone).norm() / alone.norm()).item()
        if "moe" not in name:
            assert err < 3e-2, (name, err)
        print(f"ok  no leakage across documents ({name}): gradient into doc A from doc B's logits is exactly 0; "
              f"packed vs alone rel.err {err:.1e}")


def test_moe_matches_naive():
    """Batched, padded expert dispatch equals routing each token through its experts one at a time."""
    from chrysalis.model import MoE
    torch.manual_seed(0)
    m = MoE(Config(d=256, d_ff=1024, moe_experts=8, moe_topk=3)).cuda()
    m.w_down.data.normal_(0, 0.05)
    m.bias.data.normal_(0, 0.1)  # selection bias must pick experts but not weight them
    x = torch.randn(300, 256, device="cuda")
    bias = m.bias.clone()
    y = m(x)
    m.commit()  # applies the next batch's bias; routing above used `bias`
    scores = torch.sqrt(F.softplus(m.router(x)))
    idx = (scores + bias).topk(3, -1).indices
    ref = m.shared(x).clone()
    for t in range(300):
        w = scores[t, idx[t]] / scores[t, idx[t]].sum()
        for j, e in enumerate(idx[t]):
            gate, up = m.w_gu[e, :m.f], m.w_gu[e, m.f:]
            h = F.silu((gate @ x[t]).clamp(max=10)) * (up @ x[t]).clamp(-10, 10)
            ref[t] += w[j] * (m.w_down[e] @ h)
    err = ((y - ref).norm() / ref.norm()).item()
    assert err < 1e-2, err  # experts run in bf16 on K6; the reference is fp32
    assert m.load.sum().item() == 300 * 3
    imb = m.balance().item()
    assert m.load.sum().item() == 0 and imb >= 1.0
    print(f"ok  MoE dispatch matches the per-token reference: rel.err {err:.1e}; balance() ran (max/mean load {imb:.2f})")


def test_quantile_balancing():
    """A router that strongly prefers some experts (strong enough to saturate a sigmoid) is balanced within a few batches."""
    from chrysalis.model import MoE
    torch.manual_seed(0)
    m = MoE(Config(d=256, d_ff=1024, moe_experts=16, moe_topk=3)).cuda().train()
    m.router.weight.data[:4] += 0.5  # experts 0-3 dominate without balancing
    x = torch.randn(8192, 256, device="cuda")
    loads = []
    for _ in range(6):
        with torch.no_grad():
            m(x)
        m.commit()
        loads.append(m.balance().item())
    assert loads[0] > 1.5 and loads[-1] < 1.1, loads
    print(f"ok  Quantile Balancing: max/mean expert load {' -> '.join(f'{v:.2f}' for v in loads)}")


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


def test_bags():
    """Token superposition batches: bags of s tokens stay inside documents (inputs from a bag's last <|bos|> on, targets
    up to the next bag's first <|bos|>), segments start at row starts and at bags that hold a <|bos|>."""
    ld = Loader.__new__(Loader)
    ld.seq_len = 4
    s, row = 3, np.array([5, 6, 7, 0, 8, 9, 1, 2, 3, 4, 0, 11, 12, 13, 14])  # (seq_len + 1) * s tokens, <|bos|> = 0
    x, y, new = ld.bagged(row[None], s)
    assert (x == [[5, 6, 7], [0, 8, 9], [1, 2, 3], [-1, 0, 11]]).all(), x
    assert (y == [[-1, -1, -1], [1, 2, 3], [4, -1, -1], [12, 13, 14]]).all(), y
    assert new.tolist() == [False, True, False, True]
    b = ld.cpu_batch(row[None])
    assert b["cu64"].tolist() == [0, 1, 3, 4] and b["pos"].tolist() == [0, 0, 1, 0]
    print("ok  token-superposition bags stay inside documents")


def test_global_balance():
    """Global-batch balancing: the bias is set once per optimizer step from every micro-batch's sampled scores (every
    4th token), matching a Quantile Balancing solve over their concatenation; it doesn't move within a step."""
    import dataclasses
    from chrysalis.model import MoE
    from kernels.reference import quantile_balance
    torch.manual_seed(0)
    m = MoE(dataclasses.replace(Config(), d=64, d_ff=256, moe_experts=8, moe_topk=2, moe_shared=1,
                                moe_global_balance=True)).cuda().train()
    with torch.no_grad():
        m.router.weight.normal_()
    sampled = []
    for _ in range(3):
        x = torch.randn(512, 64, device="cuda")
        m(x)
        sampled.append(torch.sqrt(F.softplus(m.router(x).float()))[::4])
        m.commit()
        assert (m.bias == 0).all()
    m.step_balance()
    ref = quantile_balance(torch.cat(sampled), torch.zeros(8, device="cuda"), 2, 4, 1)
    assert torch.allclose(m.bias, ref, atol=1e-5), (m.bias, ref)
    print("ok  global-batch balancing solves once per step over every micro-batch")


def test_mome_bags():
    """Token superposition: a bag reads the mean of its tokens' memory rows, empty slots skipped. The slot choice and the
    gates depend only on the hidden state, so a bag's memory read is the mean of its tokens' reads; a bag of one token
    reads exactly what the token does, and every token in a bag gets a gradient."""
    import dataclasses
    from chrysalis.model import MoME
    torch.manual_seed(0)
    c = dataclasses.replace(Config(), d=64, mome_rows=50, mome_slots=4)
    m = MoME(c, 2, 16).cuda()
    x, a, b = torch.randn(7, 64, device="cuda"), torch.randint(0, 500, (7,), device="cuda"), torch.randint(0, 500, (7,), device="cuda")
    none = torch.full_like(a, -1)
    assert torch.allclose(m(x, torch.stack([a, none, none], 1)), m(x, a), atol=1e-6)
    assert torch.allclose(m(x, torch.stack([a, b, none], 1)), (m(x, a) + m(x, b)) / 2, atol=1e-6)
    m(x, torch.stack([a, b], 1)).sum().backward()
    assert (m.table.grad[b % 50].abs().sum((1, 2)) > 0).all()
    print("ok  MoME reads the mean of a bag's memory rows")


def test_decontamination():
    """prep.data.dirty: a SQuAD passage and a re-cased, re-punctuated copy of it are caught inside a longer document;
    coqa's instruction (in every coqa row) and ordinary text are not."""
    import json
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "prep"))
    from data import DATA, dirty

    rows = [json.loads(line) for line in open(f"{DATA}/eval_bundle/eval_data/reading_comprehension/squad.jsonl")]
    passage = rows[0]["context"].split("Context:", 1)[-1].split("\nQuestion:", 1)[0].strip()
    filler = "The weather in the valley was mild for most of the year, and the farmers planted early. " * 5
    assert dirty(filler + passage + filler)
    assert dirty(filler + passage.upper().replace(",", " ;") + filler)
    coqa = json.loads(open(f"{DATA}/eval_bundle/eval_data/reading_comprehension/coqa.jsonl").readline())["context"]
    assert not dirty(coqa.split("\n")[0] + " " + filler), coqa.split("\n")[0]
    assert not dirty(filler)
    print("ok  decontamination: a CORE passage is caught (re-cased too); coqa's instruction and plain text are not")


if __name__ == "__main__":
    test_bags()
    test_mome_bags()
    test_global_balance()
    test_decontamination()
    test_moe_matches_naive()
    test_quantile_balancing()
    test_orthogonalize()
    test_param_groups()
    test_loader()
    test_no_cross_document_leakage()
