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


def test_moe_gradients():
    """MoE backward, eager and compiled, over two micro-batches (expert weight gradients are added in place, the
    token permutations backpropagate by gathers): every gradient is twice an fp32 per-token reference's."""
    from chrysalis.model import MoE
    torch.manual_seed(0)
    m = MoE(Config(d=256, d_ff=1024, moe_experts=8, moe_topk=3)).cuda()
    with torch.no_grad():
        m.w_down.normal_(0, 0.05)
        m.shared.down.weight.normal_(0, 0.05)
        m.bias.normal_(0, 0.1)
    x = torch.randn(300, 256, device="cuda", requires_grad=True)
    gy = torch.randn(300, 256, device="cuda")
    params = dict(x=x, router=m.router.weight, w_gu=m.w_gu, w_down=m.w_down, shared=m.shared.gate.weight)
    scores = torch.sqrt(F.softplus(m.router(x)))
    idx = (scores + m.bias).topk(3, -1).indices
    rows = []
    for t in range(300):
        w = scores[t, idx[t]] / scores[t, idx[t]].sum()
        acc = 0
        for j, e in enumerate(idx[t].tolist()):
            gate, up = m.w_gu[e, :m.f], m.w_gu[e, m.f:]
            acc = acc + w[j] * (m.w_down[e] @ (F.silu((gate @ x[t]).clamp(max=10)) * (up @ x[t]).clamp(-10, 10)))
        rows.append(acc)
    want = torch.autograd.grad(((m.shared(x) + torch.stack(rows)) * gy).sum(), list(params.values()))
    for name, f in (("eager", m), ("compiled", torch.compile(m)), ("eager, FP8 experts", m)):
        if "FP8" in name:
            m.use_fp8()  # e4m3 expert matmuls (on from 1024 wide), whose dispatch and combine still permute copies
        for p in params.values():
            p.grad = None
        for _ in range(2):
            m.sync(True)  # as Model.trunk does before the compiled blocks: allocates the expert gradients
            (f(x) * gy).sum().backward()
        errs = {k: ((p.grad / 2 - g).norm() / g.norm()).item() for (k, p), g in zip(params.items(), want)}
        tol = 0.1 if "FP8" in name else 2e-2  # bf16 experts (or two chained e4m3 matmuls) vs an fp32 reference
        assert all(e < tol for e in errs.values()), (name, errs)
        print(f"ok  MoE gradients over 2 micro-batches, {name}, vs fp32 per-token reference: "
              + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))


def test_moe_matches_copies():
    """Compiled as in training, over two micro-batches: the MoE (kernels read token rows and write token-major by index,
    expert gradients added in place, 8-bit sort keys) against the formulation it replaced (an expert-sorted copy of the
    tokens, a scatter back, autograd adding the expert gradients). Output and every gradient match bitwise, or for the
    input gradient, which sums the same terms in another fused kernel, to fp32 rounding."""
    from chrysalis.model import MoE
    from kernels.grouped_gemm import grouped_linear, tile_map
    torch.manual_seed(0)
    m = MoE(Config(d=256, d_ff=1024, moe_experts=8, moe_topk=3)).cuda()
    with torch.no_grad():
        m.w_down.normal_(0, 0.05)
        m.shared.down.weight.normal_(0, 0.05)
        m.bias.normal_(0, 0.1)

    def copies(x):  # MoE.forward before (chrysalis/model.py at 6ec185d)
        n, d = x.shape
        scores = torch.sqrt(F.softplus(m.router(x).float()))
        idx = (scores + m.bias).topk(m.k, dim=-1).indices
        w = scores.gather(1, idx)
        w = w / w.sum(-1, keepdim=True)
        e = idx.flatten()
        order = torch.argsort(e, stable=True)
        counts = torch.zeros(m.E, dtype=e.dtype, device=e.device).scatter_add_(0, e, torch.ones_like(e))
        offs = F.pad(counts.cumsum(0), (1, 0)).to(torch.int32)
        tiles = tile_map(counts, n * m.k)
        xs = x.to(torch.bfloat16).unsqueeze(1).expand(n, m.k, d).reshape(n * m.k, d)[order]
        g, u = grouped_linear(xs, m.w_gu, offs, tiles, m.wb_gu).split(m.f, dim=-1)
        out = grouped_linear((F.silu(g.clamp(max=m.clamp)) * u.clamp(-m.clamp, m.clamp)).to(torch.bfloat16), m.w_down,
                             offs, tiles, m.wb_down)
        per_assignment = torch.empty_like(out)
        per_assignment[order] = out
        return (per_assignment.view(n, m.k, d).float() * w[..., None]).sum(1).to(x.dtype) + m.shared(x)

    m.sync()  # the bf16 expert weights both versions multiply by
    x = torch.randn(3000, 256, device="cuda", requires_grad=True)
    gy = torch.randn(3000, 256, device="cuda")
    params = [x, m.router.weight, m.w_gu, m.w_down, m.shared.gate.weight]
    got = []
    for f, in_place in ((torch.compile(copies), False), (torch.compile(m), True)):
        for p in params:
            p.grad = None
        for _ in range(2):
            if in_place:
                m.sync(True)  # as Model.trunk does: the expert gradients the kernels add into
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = f(x)
            (y * gy).sum().backward()
        got.append([y.detach()] + [p.grad.clone() for p in params])
    names = ["y", "x", "router", "w_gu", "w_down", "shared"]
    for name, a, b in zip(names, *got):
        if name == "x":
            assert ((a - b).norm() / b.norm()).item() < 1e-6, name
        else:
            assert torch.equal(a, b), (name, (a - b).abs().max().item())
    print("ok  MoE by index vs the copy-based MoE, compiled, 2 micro-batches: output and weight gradients bitwise equal, "
          f"input gradient max |diff| {(got[0][1] - got[1][1]).abs().max().item():.1e}")


def test_recompute_depth():
    """recompute_depth: K7 re-run on the same inputs gives its outputs bit for bit, so a block may drop its saved copy
    and get it back in backward. Through Model._recompute_depth around a compiled consumer of both outputs: the copy is
    freed after the forward, and the sources' and queries' gradients are bit-identical to keeping it."""
    import dataclasses
    from kernels.depth_attn import depth_attn, recompute_outputs
    torch.manual_seed(0)
    srcs = [torch.randn(16384, 768, device="cuda").bfloat16().requires_grad_() for _ in range(5)]
    qs = torch.randn(2, 768, device="cuda", requires_grad=True)
    out, _, passed = depth_attn(srcs, qs)
    assert all(torch.equal(a, b) for a, b in zip(out, recompute_outputs(passed, qs)))
    del out, passed
    m = Model(dataclasses.replace(Config(), d=768, layers=4, residual="attnres"))
    consumer = torch.compile(lambda a, b: (a * b).sum())  # its backward needs both outputs as they are
    got, freed = [], []
    for flag in (False, True):
        m.c.recompute_depth = flag
        for t in (*srcs, qs):
            t.grad = None
        o, lse, passed = depth_attn(srcs, qs)
        with m._recompute_depth(o, passed, qs):
            loss = consumer(o[0], o[1])
        before = torch.cuda.memory_allocated()
        del o
        freed.append(before - torch.cuda.memory_allocated())
        loss.backward()
        got.append([loss.detach()] + [t.grad for t in (*srcs, qs)])
    assert all(torch.equal(a, b) for a, b in zip(*got))
    assert freed[0] == 0 and freed[1] == 2 * 16384 * 768 * 4, freed
    print("ok  recompute_depth: K7 outputs recomputed bit for bit; gradients through a compiled consumer bit-identical; "
          f"{freed[1] / 1e6:.0f} MB freed after the forward")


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


def test_fp8_weight_cache():
    """to_fp8's layers keep e4m3 weights cached between optimizer steps and requantize after every one, Muon's
    (in-place adds) and fused AdamW's (no version bump: a global post-step hook), so the cache always equals a fresh
    quantization of the current weights."""
    from chrysalis.model import to_fp8
    from kernels.fp8 import _quantize_weight
    torch._dynamo.reset()  # fresh compile caches: _quantize_weight compiles once per weight shape, as in training
    torch.manual_seed(0)
    m = Model(Config(vocab=512, d=768, layers=4, d_ff=2048)).cuda()  # 768 wide: the gates (AdamW) go FP8 too
    muon, adamw = build(m, 0.01)
    to_fp8(m)
    muon_ids = {id(p) for g in muon.param_groups for p in g["params"]}
    kinds = {id(x.weight) in muon_ids for x in m.fp8_layers}
    assert kinds == {True, False}, "want FP8 layers trained by each optimizer"
    for step in range(3):
        for x in m.fp8_layers:
            x.sync()
        for p in m.parameters():
            p.grad = torch.randn_like(p)
        (muon if step % 2 else adamw).step()  # one optimizer at a time: each must trigger the refresh
        for x in m.fp8_layers:
            x.sync()
            with torch.no_grad():  # as sync() calls it
                fresh = _quantize_weight(x.weight.detach())
            assert all(torch.equal(a, b) for a, b in zip((x.w8, x.w8t, x.w_inv), fresh)), f"stale e4m3 at step {step}"
    print(f"ok  FP8 weight caches follow Muon and fused-AdamW steps ({len(m.fp8_layers)} layers)")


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


def test_embedding_grad():
    """Embedding adds its rows' gradients straight into weight.grad: over two backward passes, with repeated tokens and
    token-superposition bags (-1 slots), the result equals nn.Embedding's accumulated gradient."""
    from chrysalis.model import Embedding
    torch.manual_seed(0)
    ours, ref = Embedding(500, 64).cuda(), torch.nn.Embedding(500, 64).cuda()
    ref.weight.data.copy_(ours.weight.data)
    idx = torch.randint(0, 50, (2000,), device="cuda")  # many repeats
    bags = torch.randint(0, 500, (300, 4), device="cuda")
    bags[torch.rand(300, 4, device="cuda") < 0.3] = -1
    gy, gb = torch.randn(2000, 64, device="cuda"), torch.randn(300, 64, device="cuda")
    for emb in (ours, ref):
        for _ in range(2):
            m = (bags >= 0).unsqueeze(-1)
            ((emb(idx) * gy).sum() + ((emb(bags.clamp(min=0)) * m).sum(1) / m.sum(1).clamp(min=1) * gb).sum()).backward()
    err = ((ours.weight.grad - ref.weight.grad).norm() / ref.weight.grad.norm()).item()
    assert err < 1e-6, err
    with torch.no_grad():
        assert torch.equal(ours(idx), ref(idx))
    print(f"ok  Embedding accumulates its gradient in place (repeats, bags, two passes): rel.err {err:.1e}")


def test_attnres_trunk():
    """Wiring of the trunk's chained K7 calls (sources handed from call to call, their gradients summed in the kernel,
    block sums cast to bf16 inside the blocks) against the same model on the PyTorch reference depth attention
    (autograd sums the gradients): fp32 and bf16 sources, AttnRes blocks of 1 and 2 layers. Not a precision test (that
    is test_kernels.test_depth_attn*): K7's few-ulp fp32 differences flip a few bf16 roundings downstream, which this
    random 4-layer net amplifies to ~1.5e-2 in its gradients (measured 2026-10-02; the old K7 gives the same, its
    forward bitwise equal to this one's). A wiring error moves them by O(1)."""
    import chrysalis.model as cm
    from kernels.reference import depth_attn as ref
    tok = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tokenizer/tokenizer.json")
    for bf16 in (False, True):
        for per in (1, 2):
            torch.manual_seed(0)
            m = Model(Config(vocab=512, d=256, layers=4, d_ff=512, attn_every=2, residual="attnres", attnres_blocks=4 // per,
                             attnres_bf16=bf16, tokenizer=tok)).cuda()
            for p in m.parameters():  # zero-initialized queries and output projections would hide wiring errors
                p.data.normal_(0, 0.02)
            idx, tgt = torch.randint(1, 512, (500,), device="cuda"), torch.randint(1, 512, (500,), device="cuda")
            runs = []
            for reference in (False, True):
                kernel = cm.depth_attn
                if reference:
                    cm.depth_attn = lambda s, q, eps=1e-6: (*ref(s, q, eps), s)
                try:
                    m.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = m(idx, seq_of([300, 200]), tgt)
                    loss.backward()
                finally:
                    cm.depth_attn = kernel
                runs.append((loss.item(), torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None])))
            (lk, gk), (lr, gr) = runs
            err = ((gk - gr).norm() / gr.norm()).item()
            assert abs(lk - lr) / lr < 1e-4 and err < 4e-2, (bf16, per, lk, lr, err)
            print(f"ok  AttnRes trunk wiring (bf16 sources {bf16}, {per}-layer blocks) vs reference depth attention: loss "
                  f"{lk:.5f} vs {lr:.5f}, gradients rel.err {err:.1e}")


def test_mome_table_grad():
    """K8: with table.grad allocated (training), MoME's table gradient is added into it in place: over two backward
    passes, for single tokens and for bags of tokens (-1 slots), the same output (bitwise) and the same table gradient
    as autograd's, up to the order of the fp32 adds."""
    import dataclasses
    from chrysalis.model import MoME
    torch.manual_seed(0)
    c = dataclasses.replace(Config(), d=64, mome_rows=50, mome_slots=4)
    x = torch.randn(300, 64, device="cuda")
    bags = torch.randint(0, 500, (300, 4), device="cuda")
    bags[torch.rand(300, 4, device="cuda") < 0.3] = -1
    bags[:5] = -1  # bags with no token at all
    errs = {}
    for name, idx in (("tokens", torch.randint(0, 500, (300,), device="cuda")), ("bags", bags)):
        ref, ours = MoME(c, 2, 16).cuda(), MoME(c, 2, 16).cuda()
        ours.load_state_dict(ref.state_dict())
        ours.table.grad = torch.zeros_like(ours.table)
        g, want = torch.randn(300, 2, 16, device="cuda"), 0
        for _ in range(2):
            a, b = ref(x, idx), ours(x, idx)
            (a * g).sum().backward()
            (b * g).sum().backward()
            want, ref.table.grad = want + ref.table.grad, None  # the reference stays on autograd's path
        assert torch.equal(a, b) and torch.equal(ref.gate.weight.grad, ours.gate.weight.grad), name
        errs[name] = ((ours.table.grad - want).norm() / want.norm()).item()
        assert errs[name] < 1e-6, errs
    print("ok  MoME table gradient added in place (K8) vs autograd: " + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))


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


def test_small_grads():
    """SmallGrads sums the micro-batches' gradients bit for bit as autograd's accumulation does, including a parameter
    without a gradient in some micro-batches, and leaves the embedding (its backward adds into .grad) to itself."""
    import copy

    from chrysalis.model import Embedding, GatedNorm, Proj, RMSNorm
    from chrysalis.optim import SmallGrads

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = Embedding(512, 256)
            self.norm, self.gn = RMSNorm(256), GatedNorm(256, 32)
            self.proj, self.side = Proj(256, 512, heads=4), torch.nn.Linear(256, 256)

        def forward(self, idx, side):
            h = self.gn(self.norm(self.embed(idx)))
            return self.proj(h + self.side(h) if side else h).square().mean()

    torch.manual_seed(0)
    a = Toy().cuda()
    b = copy.deepcopy(a)
    batches = [(torch.randint(0, 512, (300,), device="cuda"), i % 2 == 1) for i in range(5)]
    for idx, side in batches:
        a(idx, side).backward()
    small = SmallGrads(b)
    for idx, side in batches:
        b(idx, side).backward()
        small.collect()
    small.release()
    assert all(torch.equal(p.grad, q.grad) for p, q in zip(a.parameters(), b.parameters()))
    assert all(p is not b.embed.weight for p in small.params) and len(small.params) == len(list(b.parameters())) - 1
    print(f"ok  SmallGrads: {len(small.params)} parameters' sums over 5 micro-batches bit-exact with autograd's")


def test_fla_chunks(root="/root/data"):
    """The loader's chunk indices equal FLA's prepare_chunk_indices, and with them in FLA's cache a Gated DeltaNet
    layer (short convolution and delta rule) runs forward and backward without a host sync, bit for bit as when FLA
    builds them itself."""
    from fla.ops.utils.index import prepare_chunk_indices

    from chrysalis.data import chunk_indices
    from chrysalis.model import LinearAttention

    ld = Loader(root, {"math": 1, "code": 1}, seq_len=4096, rows=4, split="val", device="cuda")
    for _ in range(3):
        cu = torch.tensor(np.unique(np.r_[0, np.random.randint(1, 16384, 40), 16384]))
        assert torch.equal(torch.from_numpy(chunk_indices(cu.numpy())), prepare_chunk_indices.__wrapped__(cu, 64, cu_seqlens_cpu=cu))
    torch.manual_seed(0)
    layer = LinearAttention(Config(d=512)).cuda()
    x, _, seq = ld.batch()
    h = torch.randn(x.numel(), 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = layer(h, seq)
        out.float().square().sum().backward()
    finally:
        torch.cuda.set_sync_debug_mode(0)
    fresh = Seq(seq.cu32.clone(), seq.cu64.clone(), seq.pos, seq.max_len, cu_cpu=seq.cu_cpu.clone())  # not cached
    g, h.grad = h.grad, None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        again = layer(h, fresh)
    again.float().square().sum().backward()
    assert torch.equal(out, again) and torch.equal(g, h.grad)
    print(f"ok  FLA chunk indices from the loader: no host sync in a GDN layer's forward and backward, same outputs")


if __name__ == "__main__":
    test_fla_chunks()
    test_small_grads()
    test_bags()
    test_embedding_grad()
    test_attnres_trunk()
    test_mome_bags()
    test_mome_table_grad()
    test_global_balance()
    test_decontamination()
    test_moe_matches_naive()
    test_moe_gradients()
    test_moe_matches_copies()
    test_quantile_balancing()
    test_orthogonalize()
    test_param_groups()
    test_fp8_weight_cache()
    test_loader()
    test_no_cross_document_leakage()
