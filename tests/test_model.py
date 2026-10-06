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
                                                                       engram_layers=(0, 2), moe_experts=8)),
                                ("gdn+dar+engram+moe", "gdn", dict(residual="dar", engram_rows=1009, engram_layers=(0, 2),
                                                                   moe_experts=8))):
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


def test_moe_polynorm():
    """PolyNorm experts with a routed scale (Chrysalis 6): K6 dispatch on CUDA, and the portable paths on the CPU (a few
    tokens gathered; a prompt through every expert), against routing each token through its experts one at a time in
    fp32, each expert with its own coefficients; the coefficients' and the input's gradients against that reference."""
    import copy

    from chrysalis.model import MoE, polynorm
    torch.manual_seed(0)
    m = MoE(Config(d=256, d_ff=1024, moe_experts=8, moe_topk=3, act="polynorm", moe_scale=2.5)).cuda()
    with torch.no_grad():
        m.w_down.normal_(0, 0.05)
        m.shared.down.weight.normal_(0, 0.05)
        m.bias.normal_(0, 0.1)
        m.poly_a.uniform_(0.1, 0.6)
        m.poly_b.normal_(0, 0.1)

    def reference(m, x):
        scores = torch.sqrt(F.softplus(m.router(x)))
        idx = (scores + m.bias).topk(3, -1).indices
        rows = []
        for t in range(x.shape[0]):
            w = scores[t, idx[t]] / scores[t, idx[t]].sum() * 2.5
            rows.append(sum(w[j] * (m.w_down[e] @ polynorm(m.w_gu[e] @ x[t], m.poly_a[e], m.poly_b[e]))
                            for j, e in enumerate(idx[t].tolist())))
        return m.shared(x) + torch.stack(rows)

    x = torch.randn(300, 256, device="cuda", requires_grad=True)
    gy = torch.randn(300, 256, device="cuda")
    params = [x, m.poly_a, m.poly_b]
    want = torch.autograd.grad((reference(m, x) * gy).sum(), params)
    m.sync(True)
    y = m(x)
    got = torch.autograd.grad((y * gy).sum(), params)
    errs = [((y - reference(m, x)).norm() / y.norm()).item()]
    errs += [((g - w).norm() / w.norm()).item() for g, w in zip(got, want)]
    assert max(errs) < 2e-2, errs  # experts in bf16 on K6; the reference in fp32
    cpu = copy.deepcopy(m).cpu()
    cpu.sync()
    for n in (20, 300):  # 20 x 3 assignments: gathered weights; 300: every expert on every token
        xc = torch.randn(n, 256)
        with torch.no_grad():
            e = ((cpu(xc) - reference(cpu, xc)).norm() / reference(cpu, xc).norm()).item()
        assert e < 2e-2, (n, e)
        errs.append(e)
    print("ok  PolyNorm experts with a routed scale vs the per-token fp32 reference: output, input / coefficient "
          "gradients, portable paths: " + ", ".join(f"{e:.1e}" for e in errs))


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
    for name, f in (("eager", m), ("compiled", torch.compile(m)), ("eager, FP8 experts", m),
                    ("compiled, MXFP8 experts", torch.compile(m))):
        if "FP8" in name:  # e4m3 expert matmuls: tensorwise (on from 1024 wide), whose dispatch and combine still
            m.use_fp8(mx="MX" in name)  # permute copies, or MXFP8 (below 1024)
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
    quantization of the current weights; so do the MXFP8 experts' caches. With learnable multipliers and PC the caches
    hold W_eff, which fused AdamW moves through the multipliers alone: the e4m3 and MXFP8 copies and the other layers'
    W_eff follow."""
    from chrysalis.model import to_fp8
    from kernels.fp8 import _quantize_weight
    from kernels.grouped_gemm import quantize_weight_mx
    torch._dynamo.reset()  # fresh compile caches: _quantize_weight compiles once per weight shape, as in training
    for kw in ({}, dict(mult=True, pc=True)):
        torch.manual_seed(0)
        m = Model(Config(vocab=512, d=768, layers=4, d_ff=2048, moe_experts=8, **kw)).cuda()  # 768 wide: the gates
        # (AdamW) go FP8 too, and the experts MXFP8
        muon, adamw = build(m, 0.01)
        to_fp8(m)
        muon_ids = {id(p) for g in muon.param_groups for p in g["params"]}
        kinds = {id(x.weight) in muon_ids for x in m.fp8_layers}
        assert kinds == {True, False}, "want FP8 layers trained by each optimizer"
        eff = lambda mu, w: w.detach() if mu is None else mu.effective(w)  # noqa: E731
        for step in range(3):
            for x in m.fp8_layers:
                x.sync()
            for p in m.parameters():
                p.grad = torch.randn_like(p)
            (muon if step % 2 else adamw).step()  # one optimizer at a time: each must trigger the refresh
            for x in m.fp8_layers:
                x.sync()
                with torch.no_grad():  # as sync() calls it
                    fresh = _quantize_weight(eff(x.mult, x.weight))
                assert all(torch.equal(a, b) for a, b in zip((x.w8, x.w8t, x.w_inv), fresh)), f"stale e4m3 at step {step}"
            for x in m.moes:
                x.sync()
                for name in ("gu", "down"):
                    with torch.no_grad():  # as sync() calls it
                        fresh = quantize_weight_mx(eff(getattr(x, "mult_" + name), getattr(x, "w_" + name)))
                    cache = [getattr(x, buf + name) for buf in ("w8_", "ws_", "w8t_", "wts_")]
                    assert all(torch.equal(a.view(torch.uint8), b.view(torch.uint8)) for a, b in zip(cache, fresh)), step
            for x in m.eff_layers:
                x.mult.sync(x.weight)
                assert torch.equal(x.mult.eff, x.mult.effective(x.weight)), f"stale W_eff at step {step}"
        assert all(x.fp8 == "mx" for x in m.moes)
        print(f"ok  FP8 weight caches follow Muon and fused-AdamW steps ({len(m.fp8_layers)} layers, "
              f"{len(m.moes)} MXFP8 expert layers" + (f"; W_eff's with multipliers and PC, {len(m.eff_layers)} other "
                                                       f"layers too)" if kw else ")"))


def test_loader(root="/root/data"):
    ld = Loader(root, {"math": 1}, seq_len=4096, rows=4, split="val", device="cuda")
    x, y, seq = ld.batch()
    cu, pos, xs = seq.cu64.cpu().numpy(), seq.pos.cpu().numpy(), x.cpu().numpy()
    assert cu[0] == 0 and cu[-1] == x.numel() and seq.max_len <= 4096
    real = cu[:np.argmax(cu == x.numel())]  # then empty segments, up to a power of two (chrysalis/data.padded)
    assert len(cu) - 1 == max(64, 1 << (len(real) - 1).bit_length()) and (cu[len(real):] == x.numel()).all()
    for s in real:  # every segment starts at a document start or a row start, at position 0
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
    assert b["cu64"].tolist() == [0, 1, 3] + [4] * 62 and b["pos"].tolist() == [0, 0, 1, 0]  # padded to 64 segments
    print("ok  token-superposition bags stay inside documents")


def test_dyck():
    """prep/selection.py's procedural pre-pretraining rows: each a balanced 64-Shuffle Dyck word (per bracket type,
    opens minus closes never negative and zero at the end; depth at most 8, and reached) in which types interleave, two
    tokens per bracket, then <|pad|>; brackets open with probability 0.5 where the depth leaves a choice. Every token is
    one no text holds under Chrysalis 6's tokenizer: <|reserved_2..12|> or a byte that UTF-8 never uses."""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(repo, "prep"))
    from selection import DYCK_IDS, dyck_rows

    from chrysalis.data import PAD, _byte_decoder
    from chrysalis.tok import load

    tok, byte = load(os.path.join(repo, "tokenizer/chrysalis6")), _byte_decoder()
    never = {f"<|reserved_{r}|>" for r in range(2, 13)} | {s for s, v in byte.items() if v in (0xC0, 0xC1) or v >= 0xF5}
    assert {tok.id_to_token(i) for i in DYCK_IDS.tolist()} == never
    rows = dyck_rows(64, 4097)
    assert rows.shape == (64, 4097) and (rows[:, -1] == PAD).all()
    slot = np.full(65536, -1)
    slot[DYCK_IDS] = np.arange(24)
    hi, lo = slot[rows[:, :-1:2]], slot[rows[:, 1:-1:2]]  # each bracket's two tokens, [64, 2048] each
    assert ((0 <= hi) & (hi < 16)).all() and (lo >= 16).all()
    b = 8 * hi + lo - 16  # t opens a bracket of type t, 64 + t closes one
    count = np.cumsum(np.where(b < 64, 1, -1)[..., None] * (b[..., None] % 64 == np.arange(64)), 1)  # per type
    assert (count >= 0).all() and (count[:, -1] == 0).all(), "a bracket type doesn't balance"
    depth = count.sum(2)
    before = np.concatenate([np.zeros((64, 1), int), depth[:, :-1]], 1)
    free = (before > 0) & (before < 8) & (np.arange(2048, 0, -1) > before)  # neither forced open nor forced closed
    p_open = (b < 64)[free].mean()
    assert depth.max() == 8 and len(np.unique(b)) == 128 and abs(p_open - 0.5) < 0.01, (depth.max(), p_open)
    stack, crossed = [], 0  # closes that skip the most recent open bracket: the shuffle, not nested Dyck
    for x in b[0].tolist():
        if x < 64:
            stack.append(x)
        else:
            i = len(stack) - 1 - stack[::-1].index(x - 64)
            crossed += i < len(stack) - 1
            del stack[i]
    assert crossed > 0.2 * 1024, crossed
    print(f"ok  k-Shuffle Dyck rows: 64 x 2,048 brackets, balanced per type, depth <= 8 (mean {depth.mean():.2f}), "
          f"p_open {p_open:.3f}, {crossed / 1024:.0%} of closes cross; 24 ids no text holds")


def test_pieces():
    """prep/selection.py's pieces: a document longer than a row splits into pieces of at most `width` tokens, each
    behind the document's own header (<|bos|>, then the metadata in metadata phases), so every piece is a document to
    chrysalis.data wherever best_fit puts it; the bodies tile the document's tokens in order."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "prep"))
    from selection import pieces

    from chrysalis.tok import load

    tok = load(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tokenizer/chrysalis6"))
    url, width, long = "https://example.com/a", 512, "The quick brown fox jumps over the lazy dog. " * 120
    for text in (long, "short one", ""):
        body = tok.encode_np([text])[0][1:].tolist()
        for meta in (False, True):
            head = pieces(tok, [""], [url], "climbmix", width, meta)[0].tolist()  # an empty document: its header alone
            out = pieces(tok, [text], [url], "climbmix", width, meta)
            assert all(len(p) <= width and p[: len(head)].tolist() == head for p in out), meta
            assert sum((p[len(head):].tolist() for p in out), []) == body, meta
            assert len(out) == max(1, -(-len(body) // (width - len(head)))), (len(out), len(body))
    assert head[0] == BOS and head[1] == 3 and head[-1] == 4 and len(head) > 3, head
    print(f"ok  pieces: a {len(tok.encode_np([long])[0])}-token document in pieces of <= {width}, each behind its own "
          "header (<|bos|>, metadata); the bodies tile it; short and empty documents whole")


def test_packed_phases():
    """chrysalis.data.Packed with procedural pre-pretraining's phase first (batches -3 to -1) reads the Dyck rows in
    order, each row one segment, its <|pad|> target dropped. From batch 0 every batch is a loader's without the phase,
    across the switch to the decay's mix (the phase draws nothing from the RNG), and a state saved inside the phase
    resumes there."""
    import tempfile

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "prep"))
    from selection import dyck_rows

    from chrysalis.data import PAD, Packed

    seq, rng, files = 16, np.random.default_rng(0), {("dyck", "dyck"): dyck_rows(6, 17)}
    for name in ("a", "b"):
        for ph in ("tok", "decay"):
            files[name, ph] = rng.integers(16, 65536, (40, seq + 1), dtype=np.uint16)
            files[name, ph][:, [0, 7]] = BOS  # documents start at the row's start and inside it
    main = [(0, "tok", {"a": 1.0, "b": 1.0}), (3, "decay", {"a": 1.0, "b": 3.0})]
    with tempfile.TemporaryDirectory() as root:
        for (name, ph), r in files.items():
            os.makedirs(f"{root}/c6/{name}", exist_ok=True)
            r.tofile(f"{root}/c6/{name}/{ph}.bin")
        ld, plain = Packed(root, [(-3, "dyck", {"dyck": 1.0})] + main, seq, 2), Packed(root, main, seq, 2)
        dyck, states = [], []
        for i in range(3):
            d, r = ld.cpu_batch(), files["dyck", "dyck"][2 * i: 2 * i + 2]
            assert (d["x"].numpy() == r[:, :-1].ravel()).all() and d["cu64"].tolist() == [0, seq] + [2 * seq] * 63
            assert (d["y"].numpy() == np.where(r == PAD, -1, r.astype(np.int64))[:, 1:].ravel()).all()  # pad: dropped
            dyck.append(d)
            states.append(ld.state())
        assert ld.count == 0
        for _ in range(6):  # batches 0-5: token rows, then the decay's mix from batch 3
            a, b = ld.cpu_batch(), plain.cpu_batch()
            assert all(torch.equal(a[k], b[k]) for k in b)
        again = Packed(root, [(-3, "dyck", {"dyck": 1.0})] + main, seq, 2)
        again.load_state(states[0])
        d = again.cpu_batch()
        assert all(torch.equal(d[k], dyck[1][k]) for k in dyck[1])
    print("ok  packed loader: the Dyck phase's rows first (batches -3 to -1, whole-row segments, the <|pad|> target "
          "dropped), then exactly the batches of a loader without it; resume inside the phase")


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


def cpu_seq(lengths):
    cu = torch.tensor([0, *lengths]).cumsum(0)
    return Seq(cu.int(), cu, torch.cat([torch.arange(n) for n in lengths]), max(lengths))


def test_dar_reduces_to_attnres():
    """Dual Attention Residuals whose queries are the same for both streams, with alpha_0 + alpha_1 = 1 and beta = (1, 1)
    (rho anything), keep their two streams equal and compute Block AttnRes (impl-specs-b §1.7): on the same weights the
    trunk's output before the final norm is exactly twice AttnRes's (the norm removes the 2), with DAR at AttnRes's eps.
    fp32 on the CPU: full attention and Engram, one-layer AttnRes blocks."""
    import chrysalis.model as cm
    from kernels import reference as ref
    tok = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tokenizer/tokenizer.json")
    base = dict(vocab=512, d=64, layers=4, d_ff=128, head_dim=32, kv_heads=1, attn_every=1, attnres_bf16=False,
                engram_rows=101, engram_layers=(1, 2), tokenizer=tok)
    torch.manual_seed(0)
    ar, dar = Model(Config(**base, residual="attnres", attnres_blocks=4)), Model(Config(**base, residual="dar"))
    for p in ar.parameters():
        p.data.normal_(0, 0.1)
    shared = {k: v for k, v in ar.state_dict().items() if k in dar.state_dict()}
    dar.load_state_dict({**dar.state_dict(), **shared})
    with torch.no_grad():
        for b, a in zip(dar.blocks, ar.blocks):
            for r, res in ((b.dar1, a.res1), (b.dar2, a.res2)):
                r.query.copy_(res.q().expand(2, -1))
                r.w.normal_()
                r.w[1], r.w[2:] = -r.w[0], 0  # alpha_1 = 1 - alpha_0 below; beta = 2 sigmoid(0) = 1
                r.bias.copy_(torch.tensor([0.7, -0.7, 0, 0]))
                r.scale.fill_(0.5)
            b.dar2.keep_w.normal_()
            b.dar2.keep_bias.fill_(-0.3)
            b.dar2.keep_scale.fill_(0.8)
        dar.final_dar.copy_(ar.final_res.q().expand(2, -1))
    ar.norm = dar.norm = torch.nn.Identity()
    idx, seq = torch.randint(1, 512, (50,)), cpu_seq([30, 20])
    kept = cm.dar_layer, cm.dar_read2, cm.dar_attn
    cm.dar_layer = lambda s, *a: (*ref.dar_layer(s, *a, eps=1e-6), s)
    cm.dar_read2 = lambda *a: ref.dar_read2(*a, eps=1e-6)
    cm.dar_attn = lambda s, q: (*ref.dar_attn(s, q, 1e-6), s)
    try:
        with torch.no_grad():
            want, got = ar.trunk(idx, seq), dar.trunk(idx, seq)
    finally:
        cm.dar_layer, cm.dar_read2, cm.dar_attn = kept
    err = ((got - 2 * want).abs().max() / want.abs().max()).item()
    assert err < 1e-5, err
    print(f"ok  DAR with symmetric queries, alpha_0 + alpha_1 = 1, beta = 1 is Block AttnRes: output 2x AttnRes's before "
          f"the final norm, max rel. diff {err:.1e}")


class StandIn(torch.nn.Linear):
    """A position-wise stand-in for a mixer: fp64 end to end (attention scores and the delta rule round on purpose)."""

    def forward(self, x, seq, cache=None, idx=None):
        return torch.tanh(super().forward(x))


def dar_by_the_equations(m, idx):
    """The trunk of a DAR model as impl-specs-b §1.8 writes it (K = 1): each branch attends over the stacked history and
    the block's partial pair at once; alpha, beta from the attended streams, rho from the partial; the output reads the
    whole history (Model.trunk: the embedding too) and the final norm takes the two streams' sum."""
    rms = lambda x, eps: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)  # noqa: E731

    def retrieve(q, srcs):  # output stream j: keys from stream 1 - j, values from stream j
        v = torch.stack(srcs)  # [R, N, 2, d]
        return ((rms(v, 1e-5).flip(2) * q).sum(-1).softmax(0)[..., None] * v).sum(0)

    def read(r, hist, part=None):
        h = retrieve(r.query, hist + ([part] if part is not None else []))
        z = rms(h.flatten(1), 1e-5 / h[0].numel()) @ r.w.T
        alpha = torch.sigmoid(z[:, :2] * r.scale[0] + r.bias[:2])
        beta = 2 * torch.sigmoid(z[:, 2:] * r.scale[1] + r.bias[2:])
        t = None
        if part is not None:
            rho = torch.sigmoid((rms(part.flatten(1), 1e-5 / h[0].numel()) @ r.keep_w) * r.keep_scale + r.keep_bias)[:, None]
            t = torch.stack([rho * part[:, 0] + (1 - rho) * part[:, 1], (1 - rho) * part[:, 0] + rho * part[:, 1]], 1)
        return alpha[:, 0:1] * h[:, 0] + alpha[:, 1:2] * h[:, 1], beta, t

    hist, part = [m.embed(idx)[:, None].expand(-1, 2, -1)], None
    for i, b in enumerate(m.blocks):
        if i:
            hist, part = hist + [part], None
        x, beta, _ = read(b.dar1, hist)
        part = beta[..., None] * b.mix(b.n1(x), None)[:, None]
        x, beta, t = read(b.dar2, hist, part)
        part = t + beta[..., None] * b.mlp(b.n2(x))[:, None]
    return m.norm(retrieve(m.final_dar, hist + [part]).sum(1))


def test_dar_gradients():
    """Dual Attention Residuals' trunk against autograd over the read and write equations as written
    (dar_by_the_equations), output and every parameter's gradient, with random parameters and asymmetric query pairs:
    in fp64 on the CPU and on CUDA (the PyTorch math, the Mac's path), and in fp32 on CUDA through the kernels training
    runs (dar_layer, dar_read2, dar_attn). Mixers are position-wise stand-ins."""
    errs = {}
    for dev, dt, tol in (("cpu", torch.float64, 1e-10), ("cuda", torch.float64, 1e-10), ("cuda", torch.float32, 1e-4)):
        torch.manual_seed(0)
        m = Model(Config(vocab=512, d=64, layers=4, d_ff=128, head_dim=32, kv_heads=1, residual="dar", attnres_bf16=False))
        for b in m.blocks:
            b.mix = StandIn(64, 64, bias=False)
        m = m.to(dev, dt)
        for p in m.parameters():
            p.data.normal_(0, 0.3)
        idx, g = torch.randint(1, 512, (50,), device=dev), torch.randn(50, 64, device=dev, dtype=dt)
        seq = cpu_seq([50]) if dev == "cpu" else seq_of([50])
        out, grads = [], []
        for f in (lambda: m.trunk(idx, seq), lambda: dar_by_the_equations(m, idx)):
            m.zero_grad(set_to_none=True)
            h = f()
            (h * g).sum().backward()
            out.append(h.detach())
            grads.append({n: p.grad for n, p in m.named_parameters() if n != "head.weight"})  # the trunk stops before it
        assert all(v is not None for v in grads[0].values())
        zero = grads[1].pop("blocks.0.dar1.query")  # block 0's mixer reads one source, the embedding: no gradient
        assert zero.abs().max() == 0 and grads[0]["blocks.0.dar1.query"].abs().max() < 1e-9, dev
        rel = lambda a, b: ((a - b).norm() / b.norm()).item()  # noqa: E731
        if dt == torch.float64:  # each parameter's
            e = max(rel(grads[0][n], grads[1][n]) for n in grads[1])
        else:  # all at once: in fp32, sums over a few thousand terms that nearly cancel lose a scalar's last digits
            e = rel(*(torch.cat([d[n].flatten() for n in grads[1]]) for d in grads))
        errs[f"{dev} {str(dt)[6:]}"] = max(rel(*out), e)
        assert errs[f"{dev} {str(dt)[6:]}"] < tol, errs
    print("ok  DAR trunk vs autograd over the equations as written (output, every parameter's gradient): "
          + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))


def test_dar_checkpoint():
    """A DAR model at its own init (zero-initialized output projections and LM head) learns: its output reads the
    embedding too. Its parameters train in AdamW without decay (the query pairs in the query-LR group) and survive a
    checkpoint round trip: after two steps, saved and loaded into a fresh model, every weight and optimizer moment is
    bitwise equal, and so is the next loss, below the first (with Engram, and NITP's target from the DAR sources)."""
    import tempfile

    from chrysalis.ckpt import Checkpointer
    tok = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tokenizer/tokenizer.json")
    c = Config(vocab=512, d=256, layers=4, d_ff=512, attn_every=2, residual="dar", engram_rows=1009, nitp=0.1,
               tokenizer=tok)
    idx, tgt = torch.randint(1, 512, (500,), device="cuda"), torch.randint(1, 512, (500,), device="cuda")

    def make(seed):
        torch.manual_seed(seed)
        m = Model(c).cuda()
        return m, build(m, 0.01, query_lr=0.001)

    def step(m, opts):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = m(idx, seq_of([300, 200]), tgt)
        loss.backward()
        for o in opts:
            o.step()
        m.zero_grad(set_to_none=True)
        return loss.detach()

    m, opts = make(0)
    group = {id(p): g for g in opts[1].param_groups for p in g["params"]}
    dar = {n: p for n, p in m.named_parameters() if ".dar" in n or n == "final_dar"}
    assert len(dar) == 4 * (4 + 7) + 1 and all(group[id(p)]["weight_decay"] == 0 for p in dar.values())
    assert all((group[id(p)]["lr_max"] == 0.001) == n.endswith(("query", "final_dar")) for n, p in dar.items())
    first = [step(m, opts) for _ in range(2)][0]
    with tempfile.TemporaryDirectory() as d:
        ck = Checkpointer(d)
        ck.save(2, m, *opts, {}, blocking=True)
        m2, opts2 = make(1)
        ck.load(ck.latest(), m2, *opts2)
    assert all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), m2.state_dict().values()))
    for o, o2 in zip(opts, opts2):
        for p, p2 in zip(m.parameters(), m2.parameters()):
            st, st2 = o.state.get(p, {}), o2.state.get(p2, {})
            assert st.keys() == st2.keys() and all(torch.equal(torch.as_tensor(st[k]), torch.as_tensor(st2[k])) for k in st)
    a, b = step(m, opts), step(m2, opts2)
    assert torch.equal(a, b) and a < first - 0.05, (first, a, b)
    print(f"ok  DAR learns from its init (loss {first.item():.4f} -> {a.item():.4f}); parameters in AdamW without decay, "
          f"queries at the query LR; a checkpoint round trip keeps every weight and moment bitwise, and the next loss")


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


def test_mome_rows():
    """MoME's token groups (prep/mome_rows.py): the map for Chrysalis 6's tokenizer pairs its 65,536 tokens perfectly,
    every row holding exactly 2; and the greedy pairing on a toy embedding, by cosine: the most frequent token takes its
    nearest neighbour, the next one its nearest among the tokens still unpaired (Euclidean distance would pick another)."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(root, "prep"))
    from mome_rows import pair
    row = np.load(os.path.join(root, "tokenizer/chrysalis6/mome_rows.npy"))
    assert row.shape == (65536,) and (np.bincount(row) == 2).all()
    deg = torch.deg2rad(torch.tensor([0.0, 10, 25, 90, 100, 180]))
    toy = torch.stack([deg.cos(), deg.sin()], 1) * torch.tensor([3, 1, 1, 2, 0.2, 1])[:, None]
    assert pair(toy, np.array([5, 1, 9, 1, 3, 0])).tolist() == [1, 0, 0, 1, 2, 2]
    print(f"ok  MoME token groups: {len(row) // 2} rows of exactly 2 tokens; greedy pairing by cosine on a toy embedding")


def test_mome_groups():
    """Grouped MoME (mome_group 2) reads each token's row through its map: the output and the table gradient against a
    per-token reference that looks every row up by hand, for single tokens and bags of tokens (-1 slots), the gradient
    added in place by K8 as in training; a CPU copy (the Mac's path) computes the same. At init the router is zero, the
    gate (first 32 channels) 1 and the table within +-sqrt(3 / d)."""
    import copy
    import dataclasses
    from chrysalis.model import MoME
    torch.manual_seed(0)
    c = dataclasses.replace(Config(), vocab=100, d=64, mome_rows=50, mome_slots=4, mome_group=2)
    m = MoME(c, 2, 16).cuda()
    assert not (m.gate.weight.any() or m.gate.bias.any() or m.mix.weight.any()) and m.table.abs().max() <= (3 / 64) ** 0.5
    m.row_of.copy_(torch.randperm(100, device="cuda") // 2)  # a random perfect pairing
    with torch.no_grad():
        for p in (m.gate.weight, m.gate.bias, m.mix.weight):
            p.normal_(0, 0.5)

    def reference(x, idx):
        out = []
        for n in range(len(x)):
            logit, gamma = (m.gate.weight @ x[n] + m.gate.bias).view(2, 4), 2 * torch.sigmoid(m.mix.weight @ x[n, :32])
            toks = [t for t in (idx[n].tolist() if idx.dim() == 2 else [idx[n].item()]) if t >= 0]
            mem = torch.stack([m.table[m.row_of[t]] for t in toks]).mean(0)  # [slots, hd]
            heads = []
            for h in range(2):
                a = logit[h].topk(2).indices
                w = torch.sigmoid(logit[h, a])
                heads.append(gamma[h] * (w[:, None] / w.sum() * mem[a]).sum(0))
            out.append(torch.stack(heads))
        return torch.stack(out)

    x, g = torch.randn(200, 64, device="cuda"), torch.randn(200, 2, 16, device="cuda")
    bags = torch.randint(0, 100, (200, 3), device="cuda")
    bags[:, 1:] = bags[:, 1:].masked_fill(torch.rand(200, 2, device="cuda") < 0.3, -1)
    errs = []
    for idx in (torch.randint(0, 100, (200,), device="cuda"), bags):
        m.table.grad = None
        want = reference(x, idx)
        gt, = torch.autograd.grad((want * g).sum(), m.table)
        m.table.grad = torch.zeros_like(m.table)  # training: K8 adds into it
        got = m(x, idx)
        (got * g).sum().backward()
        with torch.no_grad():
            mac = copy.deepcopy(m).cpu()(x.cpu(), idx.cpu())
        errs += [((a - b).norm() / b.norm()).item() for a, b in ((got, want), (m.table.grad, gt), (mac, want.cpu()))]
        assert max(errs) < 1e-5, errs
    print("ok  grouped MoME reads through its map (tokens, bags) vs a per-token reference: output, K8 table gradient, "
          "CPU path: " + ", ".join(f"{e:.1e}" for e in errs))


def test_mome_checkpoint():
    """A checkpoint carries grouped MoME's map: saved by train.py's Checkpointer and loaded as the scorer loads it
    (chrysalis/generate.load: a model built from the checkpoint's config alone, here on the CPU as on a Mac), the map
    comes back exactly and the loaded model's logits equal the saved model's on the same path, bit for bit (another map
    moves them by ~2e-2). And the optimizer at the paper's settings: the router's and the gate's weights on Muon, the
    tables in a lean Adam group of their own at the paper's LR, beta2 and decay (test_mome_adam)."""
    import copy
    import tempfile
    from chrysalis.ckpt import Checkpointer
    from chrysalis.generate import load
    torch.manual_seed(0)
    tok = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tokenizer/tokenizer.json")
    c = Config(vocab=512, d=256, layers=4, d_ff=512, attn_every=2, mome_rows=256, mome_slots=4, mome_group=2, tokenizer=tok)
    m = Model(c).cuda()
    for p in m.parameters():  # zero-initialized router and output projections would hide the memory
        p.data.normal_(0, 0.05)
    for mo in m.momes:
        mo.row_of.copy_(torch.randperm(512, device="cuda") // 2)
    muon, adamw = build(m, 0.01)
    on_muon = {id(p) for g in muon.param_groups for p in g["params"]}
    assert all(id(mo.gate.weight) in on_muon and id(mo.mix.weight) in on_muon for mo in m.momes)
    tables = [g for g in adamw.param_groups if g["betas"] == (0.0, 0.995)]
    assert len(tables) == 1 and tables[0]["rows"] and not tables[0].get("cautious") and tables[0]["weight_decay"] == 0.001
    assert abs(tables[0]["lr_max"] - 0.2 * 3 ** 0.5) < 1e-9
    assert {id(p) for p in tables[0]["params"]} == {id(mo.table) for mo in m.momes}
    with tempfile.TemporaryDirectory() as d:
        Checkpointer(d).save(1, m, muon, adamw, dict(config=vars(c)), blocking=True)
        mac, _ = load(os.path.join(d, "ckpt", "step_0000001"), torch.device("cpu"))
    assert len(mac.momes) == 2 and all(torch.equal(a.row_of.cpu(), b.row_of) for a, b in zip(m.momes, mac.momes))
    idx, cu = torch.randint(0, 512, (500,)), torch.tensor([0, 300, 500])
    seq = Seq(cu.int(), cu, torch.cat([torch.arange(300), torch.arange(200)]), 300)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        assert torch.equal(mac(idx, seq), copy.deepcopy(m).cpu()(idx, seq))
    print("ok  checkpoint round trip: grouped MoME's map saved and loaded exactly, the scorer's model bit for bit the "
          "saved one; router and gate on Muon, tables in their own lean Adam group")


def test_mome_adam():
    """Grouped MoME's tables on record #360's lean Adam, one second moment per slot (a [rows, slots, hd] table's
    vectors along hd), at the paper's LR, beta2 and decoupled decay (AdamW's lr wd p on every slot, gradient or not):
    over two steps against that statement in fp32 (fused ops round once, it twice: within 1e-5 of the update), slots
    without a gradient only decayed; the state is 4 bytes a slot."""
    torch.manual_seed(0)
    tok = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tokenizer/tokenizer.json")
    c = Config(vocab=512, d=256, layers=2, d_ff=512, attn_every=2, mome_rows=256, mome_slots=4, mome_group=2, tokenizer=tok)
    m = Model(c).cuda()
    _, adamw = build(m, 0.01)
    p = m.momes[0].table
    g = next(g for g in adamw.param_groups if any(q is p for q in g["params"]))
    lr, wd, eps = g["lr"], g["weight_decay"], g["eps"]
    ref, v, p0 = p.detach().clone(), torch.zeros(256 * 4, 1, device="cuda"), p.detach().clone()
    never = torch.ones(256, 4, 1, dtype=torch.bool, device="cuda")
    for t in (1, 2):
        read = torch.rand(256, 4, 1, device="cuda") < 0.3  # 30% of the slots read
        never &= ~read
        grad = torch.randn_like(p) * read
        for q in m.parameters():
            q.grad = None
        p.grad = grad.clone()
        adamw.step()
        v.mul_(0.995).add_(0.005 * grad.view(-1, 128).square().mean(1, keepdim=True))
        u = grad.view(-1, 128) / (v.sqrt() + eps) * (lr * (1 - 0.995 ** t) ** 0.5)
        ref = (ref.view(-1, 128) - u - lr * wd * ref.view(-1, 128)).view_as(ref)
    st = adamw.state[p]
    err = ((p.detach() - ref).norm() / (ref - p0).norm()).item()
    assert set(st) == {"step", "exp_avg_sq"} and st["exp_avg_sq"].shape == (256 * 4, 1) and err < 1e-5, (set(st), err)
    quiet = never.expand_as(p)
    assert torch.allclose(p[quiet], p0[quiet] * (1 - lr * wd) ** 2, rtol=1e-6, atol=0) and (p0[quiet] != p[quiet]).all()
    print(f"ok  MoME's tables on the lean Adam per slot (4 bytes a slot) vs the statement over two steps: {err:.1e} of the "
          f"update; decoupled decay on every slot, gradient or not")


def test_bigram_hash():
    """bigram_rows against modded-nanogpt's own int32 code (record #360's ngram_table.py: int32 products that wrap,
    Python-signed %) over the whole vocabulary, where 36313 x passes 2^31, on every device here (the box: CPU, CUDA; a
    Mac: CPU, MPS); the reserved last row where a token has no previous one."""
    from chrysalis.model import bigram_rows
    rows, devs = 5 * 65536, ["cpu"] + ["cuda"] * torch.cuda.is_available() + ["mps"] * torch.backends.mps.is_available()
    x, prev = torch.randint(0, 65536, (100000,)), torch.randint(0, 65536, (100000,))
    x[0] = prev[0] = 65535
    ref = torch.bitwise_xor(36313 * x.int(), 27191 * prev.int()) % (rows - 1)  # modded's arithmetic, as it is
    assert (36313 * x >= 2**31).any() and ref.min() >= 0
    assert all(torch.equal(bigram_rows(x.to(d), prev.to(d), rows).cpu(), ref.long()) for d in devs)
    assert torch.equal(bigram_rows(x[:3], torch.tensor([-1, 7, -1]), rows)[[0, 2]], torch.tensor([rows - 1] * 2))
    print(f"ok  bigram rows equal modded-nanogpt's int32 hash over the vocabulary (products past 2^31; {', '.join(devs)}); "
          "no previous token: the reserved row")


def test_bigram_rows():
    """Engram-lite's table (Config.bigram) starts at zero: a model's logits are bitwise those of the same model without
    it. With random rows, each position reads the scale times the row of (its token, the one before) along its
    document, the reserved row at a document's start, so a document's rows never depend on another's tokens; a bag
    reads the mean of its tokens' rows, its first slot following the bag before's last. The table's gradient lands in
    place on the rows read (autograd's, and the scale's), and the CPU path (the Mac's) equals CUDA bit for bit."""
    import copy
    import dataclasses
    from chrysalis.model import Bigram
    torch.manual_seed(0)
    tok = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tokenizer/tokenizer.json")
    c = Config(vocab=512, d=256, layers=2, d_ff=512, attn_every=2, tokenizer=tok)
    plain, ours = Model(c).cuda(), Model(dataclasses.replace(c, bigram=True)).cuda()
    ours.load_state_dict(plain.state_dict(), strict=False)
    idx, seq = torch.randint(0, 512, (500,), device="cuda"), seq_of([300, 200])
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        assert torch.equal(plain(idx, seq), ours(idx, seq))

    m, R = Bigram(c).cuda(), 5 * 512
    with torch.no_grad():
        m.table.normal_()
        m.lam.fill_(0.5)
    row = lambda x, p: R - 1 if p < 0 else ((36313 * x) ^ (27191 * p)) % (R - 1)  # noqa: E731  (no product reaches 2^31)
    out = m(idx, seq)
    ids, pos = idx.tolist(), seq.pos.tolist()
    rows = [row(ids[t], ids[t - 1] if pos[t] else -1) for t in range(500)]
    assert m.table.dtype == torch.bfloat16 and torch.equal(out, 0.5 * m.table[rows].float())  # stored bf16, read fp32
    other = torch.cat([torch.randint(0, 512, (300,), device="cuda"), idx[300:]])
    assert torch.equal(m(other, seq)[300:], out[300:])
    g = torch.randn_like(out)
    (out * g).sum().backward()
    ref = m.table.detach().clone().requires_grad_()
    (0.5 * ref[rows] * g).sum().backward()
    assert torch.allclose(m.table.grad, ref.grad, atol=1e-6) and m.table.grad[R - 1].abs().sum() > 0
    assert torch.allclose(m.lam.grad, (m.table[rows] * g).sum())
    cpu = copy.deepcopy(m).cpu()
    with torch.no_grad():
        assert torch.equal(cpu(idx.cpu(), Seq(seq.cu32.cpu(), seq.cu64.cpu(), seq.pos.cpu(), seq.max_len)), out.cpu())

    bags = torch.tensor([[-1, 3, 4], [5, 6, 7], [8, 9, 10], [-1, -1, 11], [12, 13, 14]], device="cuda")
    bseq = Seq(*(torch.tensor(v, device="cuda") for v in ([0, 3, 5], [0, 3, 5], [0, 1, 2, 0, 1])), 3)
    bseq.cu32 = bseq.cu32.int()
    want = []
    for doc in (bags[:3].tolist(), bags[3:].tolist()):
        flat = [t for b in doc for t in b if t >= 0]
        r = iter([row(t, flat[i - 1] if i else -1) for i, t in enumerate(flat)])
        want += [m.table[[next(r) for t in b if t >= 0]].float().mean(0) for b in doc]
    assert torch.allclose(m(bags, bseq), 0.5 * torch.stack(want), atol=1e-6)
    print("ok  bigram table: zero at init (logits bitwise unchanged); rows of (token, previous) along each document, "
          "the reserved row at its start, no dependence on another document; bags read their tokens' mean; gradient "
          "in place as autograd's; CPU equals CUDA bitwise")


def test_bigram_paths():
    """The bigram table on the Mac's other paths reads what a pack of whole documents reads, bit for bit: decoding a
    document from a cache (a 13-token prompt, then a 20-token chunk holding 17 real tokens and 3 pads, then a token at
    a time), and evaluation packs whose documents continue another segment (Seq.parent) or a cached prompt
    (Seq.prefix)."""
    from chrysalis.model import Bigram
    torch.manual_seed(0)
    m = Bigram(Config(vocab=512, d=32))
    with torch.no_grad():
        m.table.normal_()
    def pack(parts, start=None, **kw):  # documents back to back, each from its start position
        cu = torch.tensor([0] + [len(t) for t in parts]).cumsum(0)
        pos = torch.cat([torch.arange(a, a + len(t)) for t, a in zip(parts, start or [0] * len(parts))])
        return Seq(cu.int(), cu, pos, 4096, **kw)

    alone = lambda t: m(t, pack([t]))  # noqa: E731
    doc = torch.randint(0, 512, (50,))
    cache, x = {}, torch.cat([doc[13:30], torch.full((3,), 7)])
    got = [m(doc[:13], pack([doc[:13]]), cache),
           m(x, pack([x], start=[13], valid=torch.arange(20) < 17), cache)[:17]]
    got += [m(doc[t:t + 1], pack([doc[t:t + 1]], start=[t]), cache) for t in range(30, 50)]
    assert torch.equal(torch.cat(got), alone(doc))
    P, C1, C2, X = (torch.randint(0, 512, (n,)) for n in (20, 6, 5, 9))
    got = m(torch.cat([P, C1, C2, X]), pack([P, C1, C2, X], start=[0, 20, 20, 0], parent=[-1, 0, 0, -1])).split([20, 6, 5, 9])
    want = (alone(P), alone(torch.cat([P, C1]))[20:], alone(torch.cat([P, C2]))[20:], alone(X))
    assert all(torch.equal(a, b) for a, b in zip(got, want))
    Q, D1, D2 = (torch.randint(0, 512, (n,)) for n in (12, 7, 4))
    first = pack([Q])
    first.capture = {"n": 12}
    m(Q, first)
    del first.capture["n"]
    got = m(torch.cat([D1, D2]), pack([D1, D2], start=[12, 12], parent=[-1, -1], prefix=first.capture)).split([7, 4])
    assert all(torch.equal(a, alone(torch.cat([Q, d]))[12:]) for a, d in zip(got, (D1, D2)))
    print("ok  bigram table on the Mac's paths: decoding from a cache (prompt, padded chunk, single tokens), prefix "
          "sharing and a cached prompt read what whole documents read, bit for bit")


def test_bigram_adam():
    """Record #360's lean Adam on the bigram table (chrysalis/optim.AdamW, compiled) against the record's own
    statement of it (perf/kernels/ngram_adam.py: v *= beta2 on every row; on the rows with a gradient
    v += (1 - beta2) mean(g^2), u = g / (sqrt(v) + eps) step_size, u += p decay where u p > 0, p -= u), over two steps;
    rows never given a gradient stay bitwise. The table is bf16, as the record's: the statement runs in fp32 and stores
    each step's rows in bf16. Then through a training checkpoint: the table, its per-row state and its step come back
    exactly, the next step is equal bit for bit, and the Mac's loader gives the same logits."""
    import shutil
    import tempfile
    from chrysalis.ckpt import Checkpointer
    from chrysalis.generate import load
    torch.manual_seed(0)
    c = Config(vocab=512, d=256, layers=2, d_ff=512, attn_every=2, bigram=True)
    m = Model(c).cuda()
    muon, adamw = build(m, 0.01)
    p, g = m.bigram.table, next(g for g in adamw.param_groups if g.get("rows"))
    assert g["params"] == [p] and g["betas"] == (0.0, 0.95) and (g["lr"], g["weight_decay"]) == (0.008 * 70, 0.005 * 5)
    with torch.no_grad():
        p.normal_()
    p0, v, lr, decay = p.detach().clone(), torch.zeros(len(p), device="cuda"), g["lr"], g["lr"] ** 2 * g["weight_decay"]
    ref, never = p0.clone(), torch.ones(len(p), dtype=torch.bool, device="cuda")
    for t in (1, 2):
        grad = torch.randn_like(p) * (torch.rand(len(p), 1, device="cuda") < 0.3)
        hit = grad.abs().sum(1) > 0
        never &= ~hit
        p.grad = grad.clone()
        adamw.step()
        v *= 0.95
        g32, r32 = grad[hit].float(), ref[hit].float()
        v[hit] += 0.05 * g32.square().mean(1)
        u = g32 / (v[hit].sqrt()[:, None] + 1e-10) * (lr * (1 - 0.95 ** t) ** 0.5)
        u += torch.where(u * r32 > 0, r32 * decay, 0)
        ref[hit] = (r32 - u).bfloat16()
        err = ((p.detach() - ref).float().norm() / (ref - p0).float().norm()).item()  # against the updates so far
        # within a bf16 ulp of the operands' size (an update can cancel): fused ops round once where these round twice;
        # a handful within 4, where an ulp moved the cautious decay's sign test (lr^2 wd |p| is ~2 ulps)
        scale, diff = ref.float().abs() + (ref.float() - p0.float()).abs(), (p.detach().float() - ref.float()).abs()
        one = (diff <= 2 ** -7 * scale).float().mean().item()
        assert one > 0.9999 and (diff <= 2 ** -5 * scale).all() and torch.equal(p[never], p0[never]), (err, one)
    idx, seq = torch.randint(0, 512, (500,), device="cuda"), seq_of([300, 200])
    out = tempfile.mkdtemp()
    try:
        ck = Checkpointer(out)
        ck.save(1, m, muon, adamw, dict(config=vars(c)), blocking=True)
        m2 = Model(c).cuda()
        mu2, ad2 = build(m2, 0.01)
        ck.load(ck.latest(), m2, mu2, ad2)
        st, st2 = adamw.state[p], ad2.state[m2.bigram.table]
        assert torch.equal(m2.bigram.table, p) and all(torch.equal(st[k], st2[k]) for k in ("step", "exp_avg_sq"))
        assert st["exp_avg_sq"].dtype == torch.float32  # the record's fp32 moment per row, whatever the table's dtype
        mac, _ = load(ck.latest(), "cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            assert torch.equal(m(idx, seq), mac(idx, seq))
        grad = torch.randn_like(p)
        for model, opt in ((m, adamw), (m2, ad2)):
            model.bigram.table.grad = grad.clone()
            opt.step()
        assert torch.equal(m2.bigram.table, p)
    finally:
        shutil.rmtree(out)
    print(f"ok  bigram table's lean Adam (record #360) on its bf16 table vs the record's statement over two steps: "
          f"{one:.5f} of values within a bf16 ulp, all within 4, {err:.1e} of the update (rows without a gradient "
          "bitwise); through a checkpoint the table and its per-row state exact, the next step "
          "bitwise, the Mac's loader the same logits")


def graft_case(folder, docs, seed=0):
    """A synthetic Memory Grafting table (test_generate.synthetic_graft) holding half of the 2-, 3- and 4-grams of the
    documents `docs` and as many that none holds; returns {n-gram: its table row}."""
    from test_generate import synthetic_graft
    rng, grams, index = np.random.default_rng(seed), {}, {}
    for n in (2, 3, 4):
        seen = sorted({tuple(d[i:i + n].tolist()) for d in docs for i in range(len(d) - n + 1)})
        other = {tuple(g) for g in rng.integers(1, 512, (len(seen), n)).tolist()} - set(seen)
        grams[n] = seen[::2] + sorted(other)
        index |= {g: len(index) + i for i, g in enumerate(grams[n])}
    synthetic_graft(folder, grams, seed)
    return index


def test_graft_lookup():
    """Memory Grafting's lookup, the loader's (chrysalis/data.graft_rows) and the model's where no loader made it
    (Model.graft_lookup), against a dict of the table's n-grams: each position's longest suffix in the table, never
    across a document start. The model's own agrees with the loader's on a pack, and on the Mac's other paths reads what
    whole documents read: evaluation packs whose documents continue another segment (Seq.parent) or a cached prompt
    (Seq.prefix), and decoding from a cache (a prompt, a padded chunk, single tokens). A hit's states are its row's;
    the hit mask is explicit."""
    import tempfile
    from chrysalis.data import graft_rows, load_graft
    tok = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tokenizer/tokenizer.json")
    rng = np.random.default_rng(0)
    docs = [rng.integers(1, 24, n) for n in (40, 1, 2, 3, 90, 25)]  # few token kinds: n-grams recur
    x, pos = np.concatenate(docs), np.concatenate([np.arange(len(d)) for d in docs])
    with tempfile.TemporaryDirectory() as folder:
        index = graft_case(folder, docs)
        hashes, rows, table = load_graft(folder)
        longest = [next((n for n in (4, 3, 2) if p >= n - 1 and tuple(x[i - n + 1:i + 1].tolist()) in index), 0)
                   for i, p in enumerate(pos)]  # 0: no suffix in the table
        want = np.array([index[tuple(x[i - n + 1:i + 1].tolist())] if n else -1 for i, n in enumerate(longest)])
        order = [longest.count(n) for n in (4, 3, 2)]
        assert np.array_equal(graft_rows(x, pos, hashes, rows), want) and min(order) > 0 and (want < 0).any(), order
        m = Model(Config(vocab=512, d=64, layers=2, d_ff=128, head_dim=32, kv_heads=1, attn_every=2, engram_rows=101,
                         engram_layers=(0, 1), graft=True, tokenizer=tok))
        m.graft_dir = folder

        def pack(parts, start=None, **kw):  # documents back to back, each from its start position
            cu = torch.tensor([0] + [len(t) for t in parts]).cumsum(0)
            p = torch.cat([torch.arange(a, a + len(t)) for t, a in zip(parts, start or [0] * len(parts))])
            return Seq(cu.int(), cu, p, 4096, **kw)

        def bits(s):  # the states as table rows: bf16 bits
            return s.view(torch.int16).numpy().view(np.uint16)

        def alone(t):
            return m.graft_lookup(torch.as_tensor(t), pack([t]))

        states, hit = m.graft_lookup(torch.as_tensor(x), pack(docs))
        assert np.array_equal(hit.numpy(), want >= 0) and np.array_equal(bits(states)[want >= 0], table[want[want >= 0]])
        doc = docs[4]
        cache, x2 = {}, torch.cat([torch.as_tensor(doc[13:30]), torch.full((3,), 7)])
        got = [m.graft_lookup(torch.as_tensor(doc[:13]), pack([doc[:13]]), cache),
               m.graft_lookup(x2, pack([x2], start=[13], valid=torch.arange(20) < 17), cache)]
        got[1] = tuple(t[:17] for t in got[1])
        got += [m.graft_lookup(torch.as_tensor(doc[t:t + 1]), pack([doc[t:t + 1]], start=[t]), cache) for t in range(30, 90)]
        same = lambda a, b: torch.equal(a[1], b[1]) and torch.equal(a[0][a[1]], b[0][b[1]])  # noqa: E731
        assert same(tuple(torch.cat(t) for t in zip(*got)), alone(doc))
        P, C1, C2, X = doc[:20], doc[20:26], docs[0][:5], docs[5]
        got = m.graft_lookup(torch.as_tensor(np.concatenate([P, C1, C2, X])),
                             pack([P, C1, C2, X], start=[0, 20, 20, 0], parent=[-1, 0, 0, -1]))
        want2 = [alone(P), tuple(t[20:] for t in alone(np.concatenate([P, C1]))),
                 tuple(t[20:] for t in alone(np.concatenate([P, C2]))), alone(X)]
        assert all(same(a, b) for a, b in zip(zip(*(t.split([20, 6, 5, 25]) for t in got)), want2))
        Q, D1, D2 = doc[:12], doc[12:30], docs[0][:9]
        first = pack([Q])
        first.capture = {"n": 12}
        m.graft_lookup(torch.as_tensor(Q), first)
        del first.capture["n"]
        got = m.graft_lookup(torch.as_tensor(np.concatenate([D1, D2])),
                             pack([D1, D2], start=[12, 12], parent=[-1, -1], prefix=first.capture))
        want2 = [tuple(t[12:] for t in alone(np.concatenate([Q, d]))) for d in (D1, D2)]
        assert all(same(a, b) for a, b in zip(zip(*(t.split([18, 9]) for t in got)), want2))
    print(f"ok  graft lookup vs a dict of the table's n-grams: longest suffix first ({order[0]} 4-gram, {order[1]} "
          f"3-gram, {order[2]} 2-gram hits of {len(x)}), never across a document start; the model's own lookup equal on "
          "a pack, and on the Mac's paths (cached decoding with a padded chunk, prefix sharing, a cached prompt) to "
          "whole documents; hit mask explicit")


def test_graft_engram():
    """Engram with Memory Grafting (Config.graft). With no hit, its output is the plain Engram's, bit for bit. At a hit
    its key and value come from wk_mem and wv_mem of the RMS-normalized state of its own donor layer, and positions
    whose convolution window (9 back) holds only hits or only misses equal the all-hit and all-miss passes. Gradients:
    at hits none reaches W_K e or W_V e (so the hashed table and W_K, W_V learn from misses only), at misses none
    reaches wk_mem or wv_mem. At init (W_V, wv_mem zero) a grafted model's logits are bitwise those of the same model
    without grafting; once wv_mem moves, they aren't."""
    import dataclasses
    from chrysalis.model import Engram
    torch.manual_seed(0)
    tok = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tokenizer/tokenizer.json")
    c = Config(vocab=512, d=128, layers=4, d_ff=256, kv_heads=1, attn_every=2, engram_rows=101, engram_layers=(1, 2),
               graft=True, tokenizer=tok)
    e = Engram(c).cuda()
    for p in e.parameters():
        p.data.normal_(0, 0.05)
    e.donor = 1
    plain = Engram(dataclasses.replace(c, graft=False)).cuda()
    plain.load_state_dict(e.state_dict(), strict=False)
    N = 400
    h, idx, seq = torch.randn(N, 128, device="cuda"), torch.randint(1, 512, (N,), device="cuda"), seq_of([N])
    states = torch.randn(N, 2, 512, device="cuda").bfloat16()
    grabbed = {}

    def grab(name):  # a projection's input and output (a hook that returns None leaves the output as it is)
        def hook(mod, i, o):
            o.retain_grad()
            grabbed[name] = (i[0], o)
        return hook

    for name in ("wk", "wv", "wk_mem", "wv_mem"):
        getattr(e, name).register_forward_hook(grab(name))
    outs = {}
    for name, hit in (("miss", torch.zeros(N, dtype=torch.bool)), ("hit", torch.ones(N, dtype=torch.bool)),
                      ("mixed", torch.arange(N) // 50 % 2 == 1)):
        seq.graft = (states, hit.cuda())
        outs[name] = e(h, idx, seq)
        if name == "mixed":
            outs[name].pow(2).sum().backward()
    assert torch.equal(outs["miss"], plain(h, idx, seq)) and not torch.equal(outs["hit"], outs["miss"])
    assert torch.equal(grabbed["wk_mem"][0], F.rms_norm(states[:, 1].float(), (512,), eps=1e-6))
    mixed, hit = outs["mixed"], (torch.arange(N) // 50 % 2 == 1).cuda()
    pure = torch.arange(N) % 50 >= 9  # the window back to t - 9 stays inside one block
    assert torch.equal(mixed[pure & hit.cpu()], outs["hit"][pure & hit.cpu()])
    assert torch.equal(mixed[pure & ~hit.cpu()], outs["miss"][pure & ~hit.cpu()])
    for name, at in (("wk", hit), ("wv", hit), ("wk_mem", ~hit), ("wv_mem", ~hit)):
        g = grabbed[name][1].grad
        assert g[at].abs().max() == 0 and (g[~at].abs().sum(1) > 0).all(), name

    m = Model(c).cuda()
    for n, p in m.named_parameters():  # trained-looking, except the value projections, which start at zero
        if not n.endswith(("engram.wv.weight", "engram.wv_mem.weight")):
            p.data.normal_(0, 0.05)
    bare = Model(dataclasses.replace(c, graft=False)).cuda()
    bare.load_state_dict(m.state_dict(), strict=False)
    idx2, seq2 = torch.randint(1, 512, (500,), device="cuda"), seq_of([300, 200])
    seq2.graft = (torch.randn(500, 2, 512, device="cuda").bfloat16(), torch.rand(500, device="cuda") < 0.8)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        assert torch.equal(m(idx2, seq2), bare(idx2, seq2))
    with torch.no_grad():  # outside autocast, whose cache would keep the old weights' bf16 copies within its region
        for b in m.blocks:
            if b.engram is not None:
                b.engram.wv_mem.weight.normal_(0, 0.05)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        assert not torch.equal(m(idx2, seq2), bare(idx2, seq2))
    print("ok  grafted Engram: no hit = the plain Engram bitwise; hits take wk_mem, wv_mem of their own donor layer's "
          "RMS-normalized state; windows of hits only / misses only equal those passes; no gradient into the hashed "
          "keys and values at hits, none into the grafted ones at misses; at init the logits of the model without it")


def test_graft_paths():
    """A grafted model (Engram at layers 0 and 2, each its own donor layer, trained-looking weights): on CUDA with the
    loader's lookup (Seq.graft) against the Mac's PyTorch path on the CPU doing its own (Model.graft_lookup): logits
    within bf16 noise, far below the graft's own effect; token-superposition bags skip it. Then through a training
    checkpoint after an optimizer step (wk_mem, wv_mem on Muon): weights, Muon and AdamW states exact, and the Mac's
    loader (generate.load), pointed at the table, gives the same logits."""
    import copy
    import shutil
    import tempfile
    from chrysalis.ckpt import Checkpointer
    from chrysalis.data import graft_rows, load_graft
    from chrysalis.generate import load
    torch.manual_seed(0)
    tok = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tokenizer/tokenizer.json")
    c = Config(vocab=512, d=256, layers=4, d_ff=512, attn_every=2, engram_rows=1009, engram_layers=(0, 2), graft=True,
               tokenizer=tok)
    m = Model(c).cuda()
    for p in m.parameters():
        p.data.normal_(0, 0.05)
    x = torch.randint(1, 48, (500,))  # few token kinds: n-grams recur, and hit
    docs = [x[:300].numpy(), x[300:].numpy()]
    out = tempfile.mkdtemp()
    try:
        graft_case(f"{out}/graft", docs)
        m.graft_dir = f"{out}/graft"
        hashes, rows, table = load_graft(m.graft_dir)
        pos = np.concatenate([np.arange(300), np.arange(200)])
        hit = graft_rows(x.numpy(), pos, hashes, rows)
        states = torch.from_numpy(np.where((hit >= 0)[:, None, None], table[hit.clip(min=0)], 0)).view(torch.bfloat16)
        seq = seq_of([300, 200])
        seq.graft = (states.cuda(), torch.from_numpy(hit >= 0).cuda())  # as the loader hands them over
        rel = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm()).item()  # noqa: E731
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            cuda = m(x.cuda(), seq)
            seq.graft = (seq.graft[0], torch.zeros_like(seq.graft[1]))
            effect = rel(m(x.cuda(), seq), cuda)
            bags = torch.cat([x[:-4].view(-1, 4), torch.full((1, 4), -1)]).cuda()  # bags skip the lookup
            m.graft_dir = "/nonexistent"
            m(bags, seq_of([125]))
            m.graft_dir = f"{out}/graft"
        cpu = copy.deepcopy(m).cpu()
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            mac = cpu(x, Seq(seq.cu32.cpu(), seq.cu64.cpu(), seq.pos.cpu(), seq.max_len))
        err = rel(mac, cuda.cpu())
        assert err < 2e-2 < effect / 2, (err, effect)

        muon, adamw = build(m, 0.01)
        on_muon = {id(p) for g in muon.param_groups for p in g["params"]}
        assert all(id(b.engram.wk_mem.weight) in on_muon and id(b.engram.wv_mem.weight) in on_muon
                   for b in m.blocks if b.engram is not None)
        seq.graft = None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            m(x.cuda(), seq, torch.randint(1, 512, (500,), device="cuda")).backward()
        muon.step()
        adamw.step()
        ck = Checkpointer(f"{out}/run")
        ck.save(1, m, muon, adamw, dict(config=vars(c)), blocking=True)
        m2 = Model(c).cuda()
        mu2, ad2 = build(m2, 0.01)
        ck.load(ck.latest(), m2, mu2, ad2)
        p1, p2 = dict(m.named_parameters()), dict(m2.named_parameters())
        assert all(torch.equal(p1[n], p2[n]) for n in p1)
        for opt, opt2 in ((muon, mu2), (adamw, ad2)):
            for n, p in p1.items():
                assert all(torch.equal(torch.as_tensor(v), torch.as_tensor(opt2.state[p2[n]][k]))
                           for k, v in opt.state.get(p, {}).items()), n
        loaded, _ = load(ck.latest(), "cuda")
        loaded.graft_dir = m.graft_dir
        seq.graft = None
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            a = m(x.cuda(), seq)
            seq.graft = None
            assert torch.equal(a, loaded(x.cuda(), seq))
    finally:
        shutil.rmtree(out)
    print(f"ok  grafted model: the Mac's path with its own lookup vs CUDA with the loader's: rel.err {err:.1e}, the "
          f"graft's own effect {effect:.2f}; bags skip it; through a checkpoint weights and Muon/AdamW states exact "
          "(wk_mem, wv_mem on Muon), the Mac's loader the same logits")


def test_kha_identity():
    """Config.kha: the zero-initialized KHA value MLP is the identity, so a model with it computes what the same weights
    without it do: logits bitwise equal on the Mac's PyTorch path (the CPU here) and on CUDA (K10), eagerly and compiled
    as in training (K10 adds no kernel of Inductor's, so the two compilations share the rest, tuned configs included).
    Both its matrices get gradients at init (it can leave the identity), and AdamW trains them with weight decay (toward
    the identity)."""
    import dataclasses
    from chrysalis.model import KHA, compile_blocks
    torch.manual_seed(0)
    c = Config(vocab=512, d=768, layers=4, d_ff=512, attn_every=2, mome_rows=1009)
    off = Model(c)
    for p in off.parameters():  # zero-initialized output projections would hide the attention layers
        p.data.normal_(0, 0.02)
    on = Model(dataclasses.replace(c, kha=True))
    missing, unexpected = on.load_state_dict(off.state_dict(), strict=False)  # KHA's matrices keep their zero init
    assert missing and all(".kha." in k for k in missing) and not unexpected
    kha = [m for m in on.modules() if isinstance(m, KHA)]
    muon, adamw = build(on, 0.01)
    assert {id(p) for m in kha for p in m.parameters()} <= {id(p) for p in adamw.param_groups[0]["params"]}
    assert adamw.param_groups[0]["weight_decay"] > 0
    idx, seq = torch.randint(1, 512, (500,)), seq_of([300, 200])
    host = Seq(seq.cu32.cpu(), seq.cu64.cpu(), seq.pos.cpu(), seq.max_len)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):  # the Mac's PyTorch path
        assert torch.equal(off(idx, host), on(idx, host))
    off, on, idx = off.cuda(), on.cuda(), idx.cuda()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        assert torch.equal(off(idx, seq), on(idx, seq))
        off, on = compile_blocks(off, tune=False), compile_blocks(on, tune=False)
        assert torch.equal(off(idx, seq), on(idx, seq))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        on(idx, seq, torch.randint(1, 512, (500,), device="cuda")).backward()
    assert all(m.up.weight.grad.abs().sum() > 0 and m.down.weight.grad.abs().sum() > 0 for m in kha)
    print("ok  KHA values at init: logits bitwise equal to the same weights without them (CPU; CUDA, eager and "
          "compiled); gradients reach both matrices; AdamW with weight decay")


def test_kha_paths():
    """An attention layer with KHA values (Config.kha, trained-looking weights) and MoME, at rung B's heads (6 query, 2
    KV of 128): the Mac's PyTorch paths (the CPU here; tests/test_metal.py holds the Metal kernels to them) for an
    evaluation pack and for decoding a document a token at a time from a cache agree with CUDA's varlen flash attention,
    eager and compiled as in training, to bf16 precision. KHA itself moves the output by far more."""
    import copy
    from chrysalis.model import Attention
    torch.manual_seed(0)
    m = Attention(Config(vocab=512, d=768, mome_rows=1009, kha=True))
    for p in m.parameters():
        p.data.normal_(0, 0.05)
    x, idx, seq = torch.randn(500, 768), torch.randint(0, 512, (500,)), seq_of([300, 200])
    one = torch.tensor([0, 1])
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        pack = m(x, Seq(seq.cu32.cpu(), seq.cu64.cpu(), seq.pos.cpu(), seq.max_len), idx=idx).float()
        cache = {"cap": 512}
        decode = torch.cat([m(x[t:t + 1], Seq(one.int(), one, torch.tensor([t]), t + 1), cache, idx[t:t + 1])
                            for t in range(300)]).float()
    gpu = copy.deepcopy(m).cuda()
    bare = copy.deepcopy(gpu)
    bare.kha = None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        cuda = [f(x.cuda(), seq, idx=idx.cuda()).detach().float().cpu() for f in (gpu, torch.compile(gpu), bare)]
    rel = lambda a, b: ((a - b).norm() / b.norm()).item()  # noqa: E731
    errs = [rel(pack, cuda[0]), rel(pack, cuda[1]), rel(decode, cuda[0][:300])]
    effect = rel(cuda[2], cuda[0])
    assert max(errs) < 2e-2 < effect, (errs, effect)
    print("ok  KHA values on the Mac's PyTorch paths vs CUDA (pack vs eager, vs compiled; decoding): rel.err "
          + ", ".join(f"{e:.1e}" for e in errs) + f"; KHA's own effect {effect:.2f}")


def test_sink_gradient():
    """Flash attention times the sink factor (chrysalis.model._SinkAttn; packed documents, causal, GQA 6 over 2, D 128)
    against PyTorch autograd of the dense math in fp32, through the log-sum-exp: output and the gradients for q, k, v
    and the sinks, at sinks where sigmoid(lse - s) runs from ~0.1 to ~1. The forward and dv are bitwise the old path's
    (varlen_attn, then the factor), whose dq and dk, without the log-sum-exp's gradient, miss by far more. Then the
    whole layer on CUDA (bf16; eager and compiled) against the same layer on the CPU in fp32 (the Mac's PyTorch path,
    whose autograd runs through the log-sum-exp): the input's gradient and every parameter's."""
    import copy
    from torch.nn.attention.varlen import AuxRequest, varlen_attn
    from chrysalis.model import Attention, _SinkAttn
    rel = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm()).item()  # noqa: E731
    torch.manual_seed(0)
    H, G, D, seq = 6, 2, 128, seq_of([1000, 1, 129, 1500, 300, 1070])
    q = torch.randn(len(seq.pos), H, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k, v = (torch.randn(len(seq.pos), G, D, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(2))
    sink = torch.linspace(2, 8, H, device="cuda").requires_grad_()
    dout = torch.randn(len(seq.pos), H, D, device="cuda")

    def old():
        y, lse = varlen_attn(q, k, v, seq.cu32, seq.cu32, seq.max_len, seq.max_len, window_size=(-1, 0),
                             enable_gqa=True, return_aux=AuxRequest(lse=True))
        return y * torch.sigmoid(lse - sink[:, None]).T[..., None].to(y.dtype)

    def dense(q, k, v, sink):
        out = []
        for a, b in zip(seq.cu64[:-1].tolist(), seq.cu64[1:].tolist()):
            s = torch.einsum("thd,shd->hts", q[a:b], k[a:b].repeat_interleave(H // G, 1)) / D**0.5
            s = s.masked_fill(torch.ones(b - a, b - a, dtype=torch.bool, device="cuda").triu(1), float("-inf"))
            lse = s.logsumexp(-1)
            y = torch.einsum("hts,shd->thd", (s - lse[..., None]).exp(), v[a:b].repeat_interleave(H // G, 1))
            out.append(y * torch.sigmoid(lse - sink[:, None]).T[..., None])
        return torch.cat(out)

    leaves = [t.detach().float().requires_grad_() for t in (q, k, v, sink)]
    ref = dense(*leaves)
    want = [ref, *torch.autograd.grad(ref, leaves, dout)]
    runs, errs = {}, {}
    for name, fn in (("new", lambda: _SinkAttn.apply(q, k, v, sink, seq.cu32, seq.max_len)), ("old", old)):
        out = fn()
        runs[name] = [out, *torch.autograd.grad(out, (q, k, v, sink), dout.bfloat16())]
        errs[name] = {n: rel(a, b) for n, a, b in zip(("out", "dq", "dk", "dv", "dsink"), runs[name], want)}
    assert all(e < 1e-2 for e in errs["new"].values()), errs
    assert torch.equal(runs["new"][0], runs["old"][0]) and torch.equal(runs["new"][3], runs["old"][3])
    assert min(errs["old"]["dq"], errs["old"]["dk"]) > 10 * max(errs["new"]["dq"], errs["new"]["dk"]), errs
    m = Attention(Config(vocab=512, d=768))
    for p in m.parameters():
        p.data.normal_(0, 0.05)
    m.sink.data = torch.linspace(2, 8, H)
    x, dy, lseq = torch.randn(500, 768), torch.randn(500, 768), seq_of([300, 1, 199])
    xc = x.clone().requires_grad_()
    want = torch.autograd.grad(m(xc, Seq(lseq.cu32.cpu(), lseq.cu64.cpu(), lseq.pos.cpu(), lseq.max_len)),
                               [xc, *m.parameters()], dy)
    gpu = copy.deepcopy(m).cuda()
    layer = []
    for f in (gpu, torch.compile(gpu)):
        xg = x.cuda().requires_grad_()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = f(xg, lseq)
        layer.append(max(rel(a.cpu(), b) for a, b in zip(torch.autograd.grad(out, [xg, *gpu.parameters()], dy.cuda()),
                                                         want)))
    assert max(layer) < 3e-2, layer
    print("ok  sink factor's gradient through the log-sum-exp vs fp32 autograd: " + ", ".join(
        f"{n} {e:.1e}" for n, e in errs["new"].items()) + "; forward and dv bitwise the old path's, whose dq, dk were "
        + f"{errs['old']['dq']:.1e}, {errs['old']['dk']:.1e} off; the whole layer on CUDA vs the CPU's in fp32, every "
        + "gradient (eager, compiled): " + ", ".join(f"{e:.1e}" for e in layer))


def test_exo_vres_init():
    """ExoFormer's anchors (Config.exo) and the value residual (Config.value_residual) at their init: each moves the
    logits measurably and finitely (the anchors and the projections start half and half; the later GDN layers' values
    half their own, half the first layer's). Gradients reach every new parameter but ExoMix's W_1, which, behind its
    zero-initialized W_2 (the paper's init), gets one from the second step on; compiled as in training (the first GDN
    layer hands its values on from inside its graph), they match eager ones. The mixing weights train on AdamW without
    weight decay, the anchor projection and the mixer matrices on Muon."""
    import dataclasses
    from chrysalis.model import compile_blocks
    torch.manual_seed(0)
    c = Config(vocab=512, d=768, layers=4, d_ff=512, attn_every=2, mome_rows=1009, kha=True)
    off = Model(c).cuda()
    for p in off.parameters():  # zero-initialized output projections would hide the mixers
        p.data.normal_(0, 0.02)
    idx, tgt, seq = torch.randint(1, 512, (500,), device="cuda"), torch.randint(1, 512, (500,), device="cuda"), seq_of([300, 200])
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        base = off(idx, seq)
    effects = {}
    for name, kw in (("anchors", dict(exo=True)), ("value residual", dict(value_residual=True)),
                     ("both", dict(exo=True, value_residual=True))):
        on = Model(dataclasses.replace(c, **kw)).cuda()
        new, unexpected = on.load_state_dict(off.state_dict(), strict=False)  # the new parameters keep their init
        assert new and not unexpected
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = on(idx, seq)
        effects[name] = ((logits - base).norm() / base.norm()).item()
        assert torch.isfinite(logits).all() and effects[name] > 1e-2, (name, effects[name])
    new = {n: p for n, p in on.named_parameters() if n in new}
    muon, adamw = build(on, 0.01)
    decay = {id(p): g["weight_decay"] for g in adamw.param_groups for p in g["params"]}
    muon_ids = {id(p) for g in muon.param_groups for p in g["params"]}
    for n, p in new.items():
        assert (id(p) in muon_ids) == n.endswith(("proj.weight", "w1.weight", "w2.weight")), n
        assert n.endswith(("proj.weight", "w1.weight", "w2.weight", "anchors.w")) or decay[id(p)] == 0, n
    for step in range(2):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            on(idx, seq, tgt).backward()
        dead = [n for n, p in new.items() if p.grad is None or p.grad.abs().sum() == 0]
        assert dead == ([n for n in new if ".w1." in n] if step == 0 else []), (step, dead)
        muon.step()
        adamw.step()
        on.zero_grad(set_to_none=True)
    grads = []
    for model in (on, compile_blocks(on, tune=False)):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(idx, seq, tgt).backward()
        grads.append([p.grad.flatten() for p in new.values()])
        on.zero_grad(set_to_none=True)
    cos = min(F.cosine_similarity(a, b, dim=0).item() for a, b in zip(*grads))
    assert cos > 0.99, cos
    print("ok  anchors and value residual at init: logits move by " + ", ".join(f"{k} {v:.2f}" for k, v in effects.items())
          + f" (finite); gradients reach all {len(new)} new parameters (W_1 from the second step), compiled as eager "
          f"(cosine >= {cos:.4f}); Muon / AdamW, no decay")


def test_exo_vres_paths():
    """A model with ExoFormer's anchors, the value residual, KHA and MoME, trained-looking weights: the Mac's PyTorch
    paths (the CPU here; tests/test_metal.py holds the Metal kernels to them) for an evaluation pack, for decoding a
    document a token at a time, and for continuing a cached prompt agree with CUDA's, eager and compiled as in
    training, to bf16 precision. The two levers themselves move the logits by far more."""
    import copy
    import dataclasses
    from chrysalis.model import Cache, compile_blocks
    torch.manual_seed(0)
    c = Config(vocab=512, d=768, layers=4, d_ff=512, attn_every=2, mome_rows=1009, kha=True, exo=True, value_residual=True)
    m = Model(c)
    for n, p in m.named_parameters():  # trained-looking: the mixing weights around their init, the rest small
        mix = n.endswith((".lam", ".vres"))
        p.data.normal_(1.0 if n.endswith(".lam") else 0.5 if mix else 0.0, 0.2 if mix else 0.02)
    idx, seq = torch.randint(1, 512, (500,)), seq_of([300, 200])
    one = torch.tensor([0, 100])
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        pack = m(idx, Seq(seq.cu32.cpu(), seq.cu64.cpu(), seq.pos.cpu(), seq.max_len)).float()
        cache = Cache(len(m.blocks))
        decode = torch.cat([m.step(idx[t:t + 1], cache) for t in range(300)]).float()
        prompt = Seq(one.int(), one, torch.arange(100), 100, capture={"n": 100})
        m(idx[:100], prompt)
        del prompt.capture["n"]
        two = torch.tensor([0, 200])
        cont = m(idx[100:300], Seq(two.int(), two, torch.arange(100, 300), 200, parent=[-1], prefix=prompt.capture)).float()
    bare = Model(dataclasses.replace(c, exo=False, value_residual=False))
    bare.load_state_dict(m.state_dict(), strict=False)
    gpu, idx = copy.deepcopy(m).cuda(), idx.cuda()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        eager, without = gpu(idx, seq).float().cpu(), bare.cuda()(idx, seq).float().cpu()
    with torch.autocast("cuda", dtype=torch.bfloat16):  # as in training
        compiled = compile_blocks(gpu, tune=False)(idx, seq).detach().float().cpu()
    rel = lambda a, b: ((a - b).norm() / b.norm()).item()  # noqa: E731
    errs = [rel(pack, eager), rel(pack, compiled), rel(decode, eager[:300]), rel(cont, eager[100:300])]
    effect = rel(without, eager)
    assert max(errs) < 3e-2 < effect / 10, (errs, effect)
    print("ok  anchors and value residual on the Mac's PyTorch paths vs CUDA (pack vs eager, vs compiled; decoding; a "
          "cached prompt's continuation): rel.err " + ", ".join(f"{e:.1e}" for e in errs) + f"; the levers' effect {effect:.2f}")


def test_mimetic_init():
    """Config.mimetic, the speedrun's attention init as merged (modded-nanogpt #214, then 1ee5d10): the full-attention
    layers' Q, K, V and O uniform with std 0.5 / sqrt(d), O no longer zero. The Gated DeltaNet layers (the source is MHA
    only), with their zero O, and every other parameter come out exactly as without it (the default draw is rescaled,
    so the random stream is the same). At that init the attention layers already write into the residual stream, and
    the Mac's PyTorch path (the CPU here) agrees with CUDA's to bf16 precision."""
    import dataclasses
    from chrysalis.model import Attention
    c = Config(vocab=512, d=768, layers=4, d_ff=512, attn_every=2, mome_rows=1009, kha=True, exo=True, value_residual=True)
    torch.manual_seed(0)
    off = Model(c)
    torch.manual_seed(0)
    on = Model(dataclasses.replace(c, mimetic=True))
    std, offp = 0.5 / 768 ** 0.5, dict(off.named_parameters())
    attn = {f"blocks.{i}.mix.{w}.weight" for i, b in enumerate(on.blocks) if isinstance(b.mix, Attention)
            for w in ("qkv", "o")}
    stds = []
    for n, p in on.named_parameters():
        if n in attn:  # uniform: the bound 3^0.5 std is reached, the std is 0.5 / sqrt(d)
            stds.append(p.std().item() / std)
            assert abs(stds[-1] - 1) < 0.01 and 0.999 < p.abs().max() / (3 ** 0.5 * std) <= 1, (n, stds[-1])
        else:
            assert torch.equal(p, offp[n]), n
    assert len(stds) == 4 and all((b.mix.o.weight == 0).all() for b in on.blocks if not isinstance(b.mix, Attention))
    idx, seq = torch.randint(1, 512, (500,)), seq_of([300, 200])
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        cpu = on.trunk(idx, Seq(seq.cu32.cpu(), seq.cu64.cpu(), seq.pos.cpu(), seq.max_len)).float()
        bare = off.trunk(idx, Seq(seq.cu32.cpu(), seq.cu64.cpu(), seq.pos.cpu(), seq.max_len)).float()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        cuda = on.cuda().trunk(idx.cuda(), seq).float().cpu()
    rel = lambda a, b: ((a - b).norm() / b.norm()).item()  # noqa: E731
    err, effect = rel(cpu, cuda), rel(bare, cuda)
    assert err < min(1e-2, effect / 10), (err, effect)
    print(f"ok  mimetic init: full attention's Q, K, V and O at std {min(stds):.3f}-{max(stds):.3f} x 0.5/sqrt(d), "
          f"uniform; GDN layers and all else unchanged; at init the Mac's path vs CUDA {err:.1e} (attention's own effect "
          f"{effect:.2f})")


def test_levers_checkpoint():
    """A model with KHA values, ExoFormer's anchors, the value residual and the mimetic init through a training
    checkpoint (chrysalis/ckpt.py) after an optimizer step: its weights and every optimizer state (Muon momenta, AdamW moments)
    come back exactly, and the Mac's loader (generate.load: the config from meta.json, linear weights in bf16) builds a
    model with the same logits."""
    import shutil
    import tempfile
    from chrysalis.ckpt import Checkpointer
    from chrysalis.generate import load
    c = Config(vocab=512, d=768, layers=4, d_ff=512, attn_every=2, kha=True, exo=True, value_residual=True,
               mimetic=True)
    torch.manual_seed(0)
    m = Model(c).cuda()
    for p in m.parameters():  # zero-initialized output projections would leave KHA without a gradient
        p.data.normal_(0, 0.02)
    muon, adamw = build(m, 0.01)
    idx, seq = torch.randint(1, 512, (500,), device="cuda"), seq_of([300, 200])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        m(idx, seq, torch.randint(1, 512, (500,), device="cuda")).backward()
    muon.step()
    adamw.step()  # KHA's matrices leave zero
    out = tempfile.mkdtemp()
    try:
        ck = Checkpointer(out)
        ck.save(1, m, muon, adamw, dict(config=vars(c)), blocking=True)
        m2 = Model(c).cuda()
        mu2, ad2 = build(m2, 0.01)
        ck.load(ck.latest(), m2, mu2, ad2)
        p1, p2 = dict(m.named_parameters()), dict(m2.named_parameters())
        assert all(torch.equal(p1[n], p2[n]) for n in p1)
        assert all(p1[n].abs().sum() > 0 for n in p1 if ".kha." in n)
        for opt, opt2 in ((muon, mu2), (adamw, ad2)):
            for n, p in p1.items():
                assert all(torch.equal(torch.as_tensor(v), torch.as_tensor(opt2.state[p2[n]][k]))
                           for k, v in opt.state.get(p, {}).items()), n
        mac, _ = load(ck.latest(), "cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            assert torch.equal(m(idx, seq), mac(idx, seq))
    finally:
        shutil.rmtree(out)
    print("ok  KHA, anchors, value residual and mimetic init through a checkpoint: weights, Muon and AdamW states exact; "
          "the Mac's loader gives the same logits")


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
    gsm = json.loads(open(f"{DATA}/eval_bundle/eval_data/symbolic_problem_solving/gsm8k.jsonl").readline())
    assert dirty(filler + gsm["context"] + " " + gsm["chain_of_thought"] + filler)
    print("ok  decontamination: a CORE passage and a GSM8K problem are caught (re-cased too); coqa's instruction and "
          "plain text are not")


def test_tpt():
    """prep.data.tpt with vLLM faked (each thought names its document): thoughts for exactly the training documents
    MiniPLM keeps and for every held-out one, the two sources alternating; a rerun with a larger target resumes after
    the last finished shard."""
    import json
    import tempfile
    import types

    import zstandard
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "prep"))
    import data
    import selection

    class Tok:  # one id per character; the chat template is the bare document
        def apply_chat_template(self, msgs, tokenize, add_generation_prompt):
            return msgs[0]["content"].split("\n## End of the context")[0]

        def __call__(self, texts, add_special_tokens):
            return {"input_ids": [[ord(ch) for ch in t] for t in texts]}

    class LLM:
        def __init__(self, *args, **kwargs):
            pass

        def get_tokenizer(self):
            return Tok()

        def generate(self, prompts, params, use_tqdm):
            return [types.SimpleNamespace(outputs=[types.SimpleNamespace(
                text=f"on {''.join(map(chr, p['prompt_token_ids']))}", stop_reason="</think>", token_ids=[0] * 10)])
                for p in prompts]

    saved = data.DATA, data.dirty, selection.keep
    data.DATA, data.dirty = tempfile.mkdtemp(), lambda t: False
    selection.keep = lambda s: np.arange(0, 10, 2 if s == "math" else 3)  # math 0 2 4 6 8, finephrase_math 0 3 6 9
    sys.modules["vllm"] = types.SimpleNamespace(LLM=LLM, SamplingParams=lambda **kw: kw)
    try:
        for s in ("math", "finephrase_math"):
            os.makedirs(f"{data.DATA}/docs/{s}")
            for split, n in (("val", 600), ("train", 10)):
                path = f"{data.DATA}/docs/{s}/{split}_0.jsonl.zst"
                with zstandard.ZstdCompressor().stream_writer(open(path, "wb")) as f:
                    f.write(b"".join(json.dumps({"t": f"{s} {i}", "u": f"u{i}"}).encode() + b"\n" for i in range(n)))
        data.tpt(1, 0.5, val_tokens=1)  # one shard of each split
        data.tpt(1, 0.5, val_tokens=10_000)  # val: on from document 512, to 1,024 x 10 thought tokens
        val, train = list(data.read_docs("tpt", "val")), list(data.read_docs("tpt"))
        want = [f"{s} {i}" for i in range(512) for s in ("math", "finephrase_math")]
        assert [t for t, _ in val] == [f"{d}\n\non {d}" for d in want], val[:3]
        assert [t.split("\n\n")[0] for t, _ in train] == ["math 0", "finephrase_math 0", "math 2", "finephrase_math 3",
                                                          "math 4", "finephrase_math 6", "math 6", "finephrase_math 9"]
        meta = json.load(open(f"{data.DATA}/docs/tpt/meta.json"))
        assert (meta["val"]["shards"], meta["val"]["seen"], meta["train"]["shards"]) == (2, 1024, 1), meta
    finally:
        data.DATA, data.dirty, selection.keep = saved
        del sys.modules["vllm"]
    print("ok  TPT documents: MiniPLM's kept training documents and every held-out one, sources alternating; a rerun "
          "resumes after the last shard")


def test_canon_recompute():
    """Canon's training path recomputes its taps (shifts of x along each document) in backward instead of keeping them
    (torch.utils.checkpoint; inside a compiled block the partitioner kept the three fp32 taps): the output and the
    gradients of x and the taps' weights equal those of the taps kept, eager and compiled."""
    from chrysalis.model import Canon
    torch.manual_seed(0)
    canon = Canon(768).cuda()
    with torch.no_grad():
        canon.w.normal_(0, 0.1)
    seq, g = seq_of([4096, 3000, 1096, 4096, 4096]), torch.randn(16384, 768, device="cuda")
    for compiled in (False, True):
        fns = (canon, canon._conv) if not compiled else (torch.compile(canon), torch.compile(canon._conv))
        got = []
        for fn, arg in zip(fns, (seq, seq.pos)):
            x = torch.randn(16384, 768, device="cuda", generator=torch.Generator("cuda").manual_seed(1),
                            requires_grad=True)
            canon.w.grad = None
            y = fn(x, arg)
            (y * g).sum().backward()
            got.append((y.detach(), x.grad, canon.w.grad))
        assert all(torch.equal(a, b) for a, b in zip(got[0][:2], got[1][:2])), ("output or input gradient", compiled)
        assert torch.allclose(got[0][2], got[1][2], rtol=1e-5, atol=1e-3), (compiled, (got[0][2] - got[1][2]).abs().max())
    print("ok  Canon's taps recomputed in backward: output and x's gradient bitwise those of the taps kept, the taps' "
          "weights within fp32 sums, eager and compiled")


def test_simreg():
    """chrysalis.model.simreg against a per-position loop of the paper's loss (arXiv 2605.08809 Eq. 3: cosine at
    temperature tau, the position itself in its positive set, softplus) over chunks, with padding (-1) left out; and
    every gradient finite when a chunk's targets are all equal (no negatives) or padded."""
    from chrysalis.model import simreg

    torch.manual_seed(0)
    h = torch.randn(40, 16, requires_grad=True)
    y = torch.randint(0, 5, (40,))
    y[35:] = -1
    got = simreg(h, y, tau=0.1, chunk=16)
    hn, total, count = F.normalize(h.detach(), dim=-1), 0.0, 0
    for start in range(0, 40, 16):
        rows = [i for i in range(start, min(start + 16, 40)) if y[i] >= 0]
        for i in rows:
            sim = lambda js: torch.stack([hn[i] @ hn[j] / 0.1 for j in js]).logsumexp(0)  # noqa: E731
            neg = [j for j in rows if y[j] != y[i]]
            total += F.softplus(sim(neg) - sim([j for j in rows if y[j] == y[i]])) if neg else 0.0
            count += 1
    assert abs(got.item() - total / count) < 1e-5, (got.item(), total / count)
    got.backward()
    same = torch.randn(20, 16, requires_grad=True)
    simreg(same, torch.tensor([3] * 18 + [-1, -1]), tau=0.01, chunk=8).backward()
    assert torch.isfinite(h.grad).all() and torch.isfinite(same.grad).all()
    print(f"ok  SimReg vs a per-position loop of Eq. 3: {got.item():.6f} vs {total / count:.6f}; gradients finite with "
          f"no negatives and padding")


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


def test_cplm():
    """Config.cplm: from the same final states, the model's loss with the copy-pointer mixture on CUDA (K9 + K1) equals
    the CPU's (the PyTorch references a Mac runs), and so do the gradients of the states, the head and the pointer.
    With the mixture off (bags of tokens; the Dyck phase's "mixture": False) the pointer gets no gradient, nor does
    <copy>'s row: the loss is the cross-entropy over the real vocabulary. The validation loss (K1's mixture NLL, as
    train.py's evaluate takes it) equals the scorer's (Model.predict's mixture over the whole vocabulary). The whole
    model trains a step. The pointer gets Adam's betas (0.9, 0.99), decay 0.005 lr on its projections, none on its sink
    and gain."""
    import copy
    from chrysalis.model import COPY
    from kernels.reference import linear_softcap_ce as ce_reference

    def head_only(m, h):  # the model from its final states on
        m.trunk = lambda idx, seq: h
        return m

    torch.manual_seed(0)
    c = Config(vocab=512, d=256, layers=4, d_ff=512, cplm=True)
    m = Model(c).cuda()
    with torch.no_grad():
        m.head.weight.normal_(0, 0.05)
    lengths = [300, 1, 200, 523]
    n, seq = sum(lengths), seq_of(lengths)
    cpu_seq = Seq(seq.cu32.cpu(), seq.cu64.cpu(), seq.pos.cpu(), seq.max_len)
    idx = torch.randint(16, 80, (n,), device="cuda")  # 64 ids: plenty of earlier copies
    y = torch.cat([idx[1:], idx[:1]])
    y[::9] = -1
    u = F.normalize(torch.randn(256, device="cuda"), dim=0)
    with torch.no_grad():  # <copy>'s mass from ~0 to ~0.9 over the rows; bf16 values, which K1 reads unrounded
        m.head.weight[COPY] = u * 2
        m.head.weight.copy_(m.head.weight.bfloat16())
    h = (F.rms_norm(torch.randn(n, 256, device="cuda"), (256,)) + torch.rand(n, 1, device="cuda") * 6 * u).bfloat16().float()
    runs = []
    for dev in ("cuda", "cpu"):
        mm = copy.deepcopy(m).to(dev)
        hd = h.detach().to(dev).requires_grad_()
        head_only(mm, hd)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            loss = mm(idx.to(dev), seq if dev == "cuda" else cpu_seq, y.to(dev))
        loss.backward()
        runs.append([loss.detach().cpu(), hd.grad.cpu()] + [p.grad.cpu() for p in (mm.head.weight, *mm.pointer.parameters())])
    errs = [((a - b).norm() / b.norm()).item() for a, b in zip(*runs)]
    assert errs[0] < 1e-3 and max(errs) < 2e-2, errs  # K1 rounds the logits to bf16
    bags, ybags = torch.randint(16, 80, (n, 3), device="cuda"), torch.randint(16, 80, (n, 3), device="cuda")
    head_only(m, h)
    for x, t, ids in ((bags, ybags, ybags), (idx, dict(ids=y, y=y, mixture=False), y)):
        m.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            a = m(x, seq, t)
        a.backward()
        want = ce_reference(h, m.head.weight.detach(), ids, c.softcap, copy=COPY)
        assert abs(a.item() - want.item()) / want.item() < 1e-3, (a.item(), want.item())
        assert m.head.weight.grad[COPY].abs().max() == 0 and all(p.grad is None for p in m.pointer.parameters())
    m.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        val, lp = m(idx, seq, y), m(idx, seq)
    dense = -lp.gather(1, y.clamp(min=0)[:, None])[y >= 0].sum() / n  # K1's mean is over every row
    assert abs(val.item() - dense.item()) / dense.item() < 1e-4, (val.item(), dense.item())
    full = Model(c).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = full(idx, seq, y)
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad.abs().sum() > 0 for p in full.pointer.parameters())
    groups = [g for g in build(full, 0.01)[1].param_groups if any(p is full.pointer.sink for p in g["params"])
              or any(p is full.pointer.qk for p in g["params"])]
    assert [(g["betas"], g["weight_decay"], len(g["params"])) for g in groups] == [((0.9, 0.99), 0.005 * 0.01, 1),
                                                                                    ((0.9, 0.99), 0.0, 2)], groups
    print(f"ok  CPLM wiring: CUDA (K9 + K1) vs the CPU references from the same states: loss {errs[0]:.1e}, gradients "
          "(states, head, pointer) " + ", ".join(f"{e:.1e}" for e in errs[1:]) + "; mixture off (bags, Dyck): the real "
          f"vocabulary's softmax, <copy> and the pointer untouched; validation loss {val.item():.5f} = the scorer's "
          f"mixture {dense.item():.5f}; the whole model trains; pointer param groups")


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
    print("ok  FLA chunk indices from the loader: no host sync in a GDN layer's forward and backward, same outputs")


def poison_free_memory():
    """Fill every cached free block of the caching allocator with 0xFF bytes (NaN in bf16 and fp32), so that a kernel
    reading memory no kernel of this pass wrote gives NaN instead of passing stale values on."""
    torch.cuda.synchronize()
    sizes = sorted((b["size"] for s in torch.cuda.memory_snapshot() for b in s["blocks"] if b["state"] == "inactive"),
                   reverse=True)
    held = [torch.empty(s, dtype=torch.uint8, device="cuda").fill_(255) for s in sizes]  # best fit: each takes its block
    torch.cuda.synchronize()
    del held


def test_compiled_levers():
    """Every lever at once (ExoFormer, KHA, value residual, CPLM, LIFT, MoME, the bigram table, learnable multipliers
    and PC, mimetic init, DAR; MoE with PolyNorm), blocks compiled as train.py compiles them, after an optimizer step.
    Gradients, on the same weights and after the compiled model has run another pack, against an fp32 reference (the
    CPU path). Compiled is held to the spread of two independent bf16 implementations, CUDA eager and the CPU path in
    bf16: per matrix within 4x the larger of their errors, and over all parameters a median error ratio to eager's of at
    most 1.25 (seeds 0-4: 0.93-0.98) and a 90th percentile of at most 2 (1.04-1.41). Scalars and small vectors (biases,
    gains, multiplier vectors) carry no per-parameter bound: their gradients are sums over tokens that nearly cancel, so
    any bf16 implementation lands 1e-4 to 1 from fp32 on them, the CPU path as far from CUDA eager as compiled is.
    The routed experts have no CPU gradient (the portable path reads the bf16 copies): compiled within 10% of eager
    (2.4-5.4%: top-3 routing flips on bf16 noise). Comparing models after each took its own first optimizer step instead
    measures nothing: Adam's sign-like first step and Muon's orthogonalization turn a 0.6% gradient difference into
    10-20% at the next step, eager against eager with 0.6% noise as much as compiled against eager.
    Validation as train.py runs it: packs from Loader.fixed_batches, so all of them sit in FLA's chunk-index cache, each
    scored with every freed block filled with NaN first: finite, and as eager's. Before Seq.chunks, the compiled short
    convolution read FLA's cache at the position its first trace hit, so later packs ran on another pack's chunk
    indices: chunks left unwritten, boundaries read past the pack's end (NaN at a smoke run's step 0; here, before the
    fix, an illegal memory access)."""
    import copy
    import shutil
    import tempfile
    from chrysalis.model import Lift, compile_blocks, mults, power_iters, pull_backs
    V = 512
    c = Config(vocab=V, d=256, layers=4, d_ff=512, attn_every=2, act="polynorm", residual="dar", moe_experts=8,
               moe_every=2, exo=True, kha=True, value_residual=True, cplm=True, lift=True, mome_rows=1009, bigram=True,
               mimetic=True, mult=True, pc=True)
    drop, Lift.DROP = Lift.DROP, 0.0  # no prefix state dropout: its masks would come from each device's own generator
    try:
        def grads(model, idx, lengths, states, dev="cuda", amp=True):
            s = seq_of(lengths)
            model.zero_grad(set_to_none=True)
            seq = Seq(s.cu32.to(dev), s.cu64.to(dev), s.pos.to(dev), s.max_len)
            seq.lift = tuple(t.to(dev) for t in states)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=amp):
                model(idx.to(dev), seq, idx.roll(-1).to(dev)).backward()
            pull_backs(mults(model))
            return {n.replace("._orig_mod", ""): p.grad.float().cpu() for n, p in model.named_parameters()
                    if p.grad is not None}

        torch.manual_seed(0)
        m = Model(c).cuda()
        muon, adamw = build(m, 0.01)
        power_iters(mults(m))
        grads(m, torch.randint(2, V, (1024,), device="cuda"), [700, 324], kd_states(1024, V))
        muon.step()  # no output layer left at zero
        adamw.step()
        power_iters(mults(m))
        idx, states = torch.randint(2, V, (1024,), device="cuda"), kd_states(1024, V)
        eager, compiled = copy.deepcopy(m), compile_blocks(copy.deepcopy(m), tune=False)
        g_e = grads(eager, idx, [700, 324], states)
        grads(compiled, torch.randint(2, V, (1024,), device="cuda"), [100, 600, 324], kd_states(1024, V))
        g_c = grads(compiled, idx, [700, 324], states)
        g_b = grads(copy.deepcopy(m).cpu(), idx, [700, 324], states, "cpu")
        g_r = grads(copy.deepcopy(m).cpu(), idx, [700, 324], states, "cpu", amp=False)
        live = [n for n, g in g_r.items() if g.norm() > 0]
        err = lambda g, n: rel(g[n], g_r[n])  # noqa: E731
        ratio = sorted(err(g_c, n) / max(err(g_e, n), 1e-12) for n in live)
        mats = sorted((err(g_c, n) / (max(err(g_e, n), err(g_b, n)) + 1e-3), n) for n in live if g_r[n].dim() >= 2)
        experts = max(rel(g_c[n], g_e[n]) for n in g_e if n.endswith(("mlp.w_gu", "mlp.w_down")))
        med, p90 = ratio[len(ratio) // 2], ratio[int(0.9 * len(ratio))]
        assert med <= 1.25 and p90 <= 2 and mats[-1][0] <= 4 and experts <= 0.1, (med, p90, mats[-3:], experts)

        root = tempfile.mkdtemp()  # three packs of different documents, through the loader as train.py builds them
        try:
            os.makedirs(f"{root}/tokens/syn")
            rng = np.random.default_rng(0)
            toks = rng.integers(2, V, 3 * 1025).astype(np.uint16)
            toks[rng.choice(3 * 1025, 40, replace=False)] = BOS
            toks.tofile(f"{root}/tokens/syn/val_000.bin")
            packs = Loader(root, {"syn": 1}, seq_len=1024, rows=1, split="val").fixed_batches(3)
        finally:
            shutil.rmtree(root)
        val = []
        for model in (eager, compiled):
            model.eval()
            val.append([])
            for x, y, seq in packs:
                if model is compiled:
                    poison_free_memory()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    model.refine(x, seq)  # as train.py's evaluate
                    val[-1].append(model(x, seq, y).item())
        assert np.isfinite(val[1]).all() and np.allclose(val[1], val[0], rtol=2e-3), val
    finally:
        Lift.DROP = drop
    print(f"ok  every lever, compiled: gradients vs fp32 at the bf16 spread (error ratio to eager's: median {med:.2f}, "
          f"90th {p90:.2f}; worst matrix {mats[-1][1]} {mats[-1][0]:.2f}x the larger of eager's and the CPU bf16 path's; "
          f"routed experts {experts:.1e} from eager); validation on 3 loader packs over NaN-filled free memory finite "
          f"and as eager's (" + ", ".join(f"{a:.4f}" for a in val[1]) + ")")


LEVERS = dict(vocab=512, d=256, layers=4, d_ff=512, attn_every=2, act="polynorm", residual="dar", moe_experts=8,
              moe_every=2, exo=True, kha=True, value_residual=True, cplm=True, lift=True, mome_rows=1009, bigram=True,
              gdn_h0=True, canon=True, mimetic=True, mult=True, pc=True)  # every lever, small


def loader_pack(lengths, seed, vocab=512):
    """A pack of random documents of these lengths as train.py gets it: Loader.cpu_batch's tensors (segments padded,
    FLA's chunk indices) through Loader.to_device, which puts the indices in FLA's cache; LIFT's states attached."""
    from chrysalis.data import chunk_indices, padded
    g = torch.Generator().manual_seed(seed)
    n = sum(lengths)
    cu = padded(np.cumsum([0] + lengths))
    b = dict(x=torch.randint(2, vocab, (n,), generator=g), cu32=torch.from_numpy(cu.astype(np.int32)),
             cu64=torch.from_numpy(cu), pos=torch.cat([torch.arange(k) for k in lengths]),
             chunks=torch.from_numpy(chunk_indices(cu)))
    b["y"] = b["x"].roll(-1)
    ld = Loader.__new__(Loader)
    ld.device, ld.seq_len = "cuda", n  # one row: the segments' fixed bound
    x, y, seq = ld.to_device({k: v.pin_memory() for k, v in b.items()})
    seq.lift = tuple(t.cuda() for t in (torch.randint(0, vocab, (n, 12), generator=g),
                                       torch.randint(0, 4, (n, 12), generator=g).float()))
    return x, y, seq


def lever_model(compiled=False, graphs=False, **over):
    """LEVERS's model (with `over`) after one optimizer step (no output layer left at zero), its optimizers, and
    micro(lengths, seed): the loss and backward of one micro-batch of documents of those lengths, as train.py's loader
    hands them over (segments padded, chunk indices for FLA; LIFT's states)."""
    from chrysalis.model import compile_blocks, mults, power_iters, pull_backs
    torch.manual_seed(0)
    m = Model(Config(**{**LEVERS, **over})).cuda()
    muon, adamw = build(m, 0.01)
    power_iters(mults(m))

    def micro(lengths, seed):
        x, y, seq = loader_pack(lengths, seed)
        torch.compiler.cudagraph_mark_step_begin()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = m(x, seq, y)
        loss.backward()
        return loss.detach()

    micro([700, 324], 99)
    pull_backs(mults(m))
    muon.step()
    adamw.step()
    m.zero_grad(set_to_none=True)
    power_iters(mults(m))
    if compiled:
        compile_blocks(m, tune=False, graphs=graphs)
    return m, (muon, adamw), micro


def test_padded_segments():
    """Empty segments at a pack's end (chrysalis/data.padded: a few segment counts, so a few CUDA-graph recordings in
    train.py) change nothing: every lever's model, training forward and backward on CUDA (varlen attention, FLA's
    delta rule and short convolutions, CPLM's pointer over the segments), on a pack with and without them. The loss
    bit for bit; every gradient within the atomic adds' noise (within_noise). LIFT's prefix state dropout off: it
    draws a number per segment."""
    from chrysalis.data import padded
    from chrysalis.model import Lift
    drop, Lift.DROP = Lift.DROP, 0.0
    try:
        m, _, _ = lever_model()
        idx, cu = torch.randint(2, 512, (1024,), device="cuda"), np.array([0, 300, 301, 700, 1024])
        pos = torch.cat([torch.arange(n) for n in np.diff(cu)]).cuda()
        states = kd_states(1024, 512)
        runs = []
        for c in (cu, padded(cu)):
            t = torch.from_numpy(c)
            seq = Seq(t.int().cuda(), t.cuda(), pos, 1024, cu_cpu=t)
            seq.lift = states
            m.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = m(idx, seq, idx.roll(-1))
            loss.backward()
            runs.append((loss.detach(), {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}))
        (l1, g1), (lp, gp) = runs
        assert len(padded(cu)) == 65 and torch.equal(l1, lp) and g1.keys() == gp.keys()
        exact = within_noise(gp, g1)
    finally:
        Lift.DROP = drop
    print(f"ok  empty segments padded to 64 change nothing: loss bitwise, {exact} of {len(g1)} gradients bitwise, the "
          f"rest within the atomic adds' noise")


def within_noise(got, want):
    """Asserts gradients `got` are `want` up to the noise of atomic adds' order (the backward kernels of table reads,
    as the embedding's, MoME's and the bigram's, and PolyNorm's add atomically): 3% of each gradient, or 1e-6 of the
    largest (a sum that cancels to ~0). Measured on every lever's model, the noise reaches 0.4% of a gradient and comes and goes: runs
    often agree bit for bit, so no spread of reference runs bounds it. A fault (a stale input, a lost or overwritten
    sum) is O(1). Returns how many are bit for bit equal."""
    top = max(g.norm() for g in want.values())
    for n, g in want.items():
        assert (got[n] - g).norm() <= 3e-2 * g.norm() + 1e-6 * top, (n, (got[n] - g).norm(), g.norm())
    return sum(torch.equal(got[n], g) for n, g in want.items())


def test_cuda_graphs():
    """train.py's CUDA graphs (compile_blocks graphs=True: Inductor's CUDA Graph Trees) against the same compiled
    kernels run outside them (force_cudagraphs_warmup), every lever on. Two steps through train.py's loop in graphs
    first: MetaStep (its hold() leaves zeroed gradients, so autograd adds into them), SmallGrads (which copies the
    graph outputs it keeps), optimizer steps (new weights, multipliers' W_eff and the experts' copies under the
    graphs) and zero_grads, on packs of different segment counts. Then one step's gradients summed over three packs:
    within the atomic adds' noise of those without graphs (within_noise); a pack's loss bitwise; no graph fell back to
    eager or recorded again (the two steps recorded both of a part's variants: its gradient outputs become .grad in a
    step's first micro-batch, alive while the next part runs, and are added in later)."""
    from torch._inductor import config as icfg
    from torch._inductor import cudagraph_trees as ct
    from chrysalis.model import Lift, MoE, mults, power_iters, pull_backs
    from chrysalis.optim import MetaStep, SmallGrads, zero_grads
    drop, Lift.DROP = Lift.DROP, 0.0
    packs = [([700, 324], 1), ([100, 600, 324], 2), ([1024], 3)]
    try:
        m, opts, micro = lever_model(compiled=True, graphs=True, d_ff=2816)  # dense MLPs of 2^20+: held by MetaStep
        moes = [b for b in m.modules() if isinstance(b, MoE)]
        moved = [p for n, p in m.named_parameters() if n.endswith(("w_gu", "w_down")) or (  # as train.py's meta_params
            ".mlp." in n and ".shared." not in n and n.endswith(("up.weight", "down.weight")) and p.numel() >= 2**20)]
        assert any(p.dim() == 2 for p in moved)
        for _ in range(2):
            small, pairs = SmallGrads(m), mults(m)
            meta = MetaStep(moved, 0.3, pairs, moes)
            for i, (lengths, seed) in enumerate(packs):
                if i == 1:
                    meta.shift()
                micro(lengths, seed)
                small.collect()
            small.release()
            pull_backs(pairs)
            meta.restore()
            for o in opts:
                o.step()
            zero_grads(m)
            power_iters(pairs)

        def accumulate(force):
            icfg.triton.force_cudagraphs_warmup = force
            small, losses = SmallGrads(m), []
            for lengths, seed in packs:
                losses.append(micro(lengths, seed))
                small.collect()
            small.release()
            out = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
            zero_grads(m)
            return losses, out

        mgr = ct.get_manager(create_if_none_exists=False)
        rerecords = lambda: sum(v for d in mgr.num_rerecord.values() for v in d.values())  # noqa: E731
        settled = rerecords()
        (lg, g), (lw, w) = accumulate(False), accumulate(True)
        assert g.keys() == w.keys()
        exact = within_noise(g, w)
        fallbacks = sum(v for d in mgr.non_cudagraph_managed_mutation_hint.values() for v in d.values())
        assert all(torch.equal(a, b) for a, b in zip(lg, lw)) and fallbacks == 0 and rerecords() == settled, (
            fallbacks, rerecords() - settled)
        graphed = len(mgr.ids_to_funcs)
    finally:
        Lift.DROP = drop
        icfg.triton.force_cudagraphs_warmup = False
        torch._dynamo.reset()  # frees the graphs' memory pool
    print(f"ok  CUDA graphs ({graphed} compiled parts) after two steps with MetaStep, SmallGrads and optimizer "
          f"updates: losses bitwise, {exact} of {len(w)} gradients bitwise, the rest within the atomic adds' noise; no "
          f"eager fallback or re-record")


def test_no_host_sync():
    """A training micro-batch of every lever (the bigram table, LIFT, CPLM with sampled candidates, MoE, MoME, DAR, the
    multipliers and PC) runs its forward and backward without a host sync (set_sync_debug_mode "error"), on a pack as
    train.py's loader hands it over: the host keeps queueing kernels while the GPU runs. (The bigram's and LIFT's
    shifts once copied their fill value to the GPU, and K1 indexed with a 0-d tensor: four syncs a micro-batch.)"""
    from chrysalis.model import Lift, mults, pull_backs
    from kernels.linear_ce import sampled_candidates
    m, _, _ = lever_model()
    for check in (False, True):  # the first call compiles and autotunes, which syncs
        x, y, seq = loader_pack([300, 1, 399, 324], int(check))
        labels = torch.cat([y.cpu(), torch.tensor([1])])  # and <copy>: CPLM's column is among the candidates
        targets = dict(ids=y, y=y, candidates=sampled_candidates(labels, 512, 256, 0).cuda())
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error" if check else 0)
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = m(x, seq, targets)
            loss.backward()
        finally:
            torch.cuda.set_sync_debug_mode(0)
        pull_backs(mults(m))
        m.zero_grad(set_to_none=True)
    assert Lift.DROP > 0  # prefix state dropout on, as in training
    print("ok  a training micro-batch of every lever, forward and backward, without a host sync")


TOK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tokenizer/tokenizer.json")
STACK = dict(vocab=512, d=256, layers=4, d_ff=512, attn_every=2, tokenizer=TOK, residual="attnres", attnres_blocks=2,
             engram_rows=1009, engram_layers=(0, 2), moe_experts=8)  # the leakage test's full stack


def kd_states(n, vocab, slots=12):
    """Synthetic teacher samples as Packed hands them over (kd_ids, kd_cnt [n, slots]): counts 0-3 per slot (0: an unused
    slot), and a tenth of the positions without any."""
    ids, cnt = torch.randint(0, vocab, (n, slots), device="cuda"), torch.randint(0, 4, (n, slots), device="cuda").float()
    cnt[torch.rand(n, device="cuda") < 0.1] = 0
    return ids, cnt


def test_lift_states():
    """LIFT's state input from the KD cache on disk: a toy pack in Packed's format (<phase>.bin rows, <phase>.kd.bin each
    position's sampled ids then counts) through Packed and train.py's wiring, against a loop over the raw bytes: each
    position reads the samples stored at the position before it in its document (the teacher's distribution over this
    position's token), weighted by their share of the counts, unused slots skipped, through the input embedding; a
    document's or a row's first position reads `first`; a position whose predecessor has no samples, or no target
    (metadata, padding: whatever samples are stored there), reads `blank`, as does every later position without states.
    Prefix state dropout (training): per segment, the dropped positions are 1..m-1, with m uniform on 0..length for half
    the segments; the counts over 3,000 segments match Eq. 8's."""
    import tempfile

    from chrysalis.data import META_CLOSE, META_OPEN, PAD, Packed
    from chrysalis.model import Lift
    seq_len, rows, slots, vocab, d = 16, 3, 4, 300, 8
    rng = np.random.default_rng(0)
    tokens = rng.integers(5, vocab, (rows, seq_len + 1)).astype(np.uint16)
    tokens[0, [0, 6, 7]] = BOS  # documents of 6 and 1 tokens, then one that continues into the next row
    tokens[2, 3:8] = [BOS, META_OPEN, 9, 10, META_CLOSE]  # a document with a metadata prefix
    tokens[2, 12], tokens[2, 15:] = BOS, PAD  # and a short one, the row's tail padded
    kd = np.concatenate([rng.integers(0, vocab, (rows, seq_len + 1, slots)).astype("<u2").view(np.uint8),
                         rng.integers(0, 4, (rows, seq_len + 1, slots)).astype(np.uint8)], 2)
    kd[0, 2, 2 * slots:] = kd[1, 9, 2 * slots:] = 0  # positions without samples
    with tempfile.TemporaryDirectory() as root:
        os.makedirs(f"{root}/c6/web")
        tokens.tofile(f"{root}/c6/web/tok.bin")
        kd.tofile(f"{root}/c6/web/tok.kd.bin")
        x, y, seq, extra = Packed(root, [(0, "tok", {"web": 1.0})], seq_len, rows, kd=slots).batch()
    seq.lift = (extra["kd_ids"], extra["kd_cnt"])  # as train.py passes them
    torch.manual_seed(0)
    E, lift = torch.randn(vocab, d, device="cuda"), Lift(d).cuda()
    with torch.no_grad():
        got, want = lift.states(seq, E), []
        ids, cnt = kd[..., :2 * slots].copy().view("<u2"), kd[..., 2 * slots:]
        target = (y >= 0).view(rows, seq_len).cpu().numpy()
        for r in range(rows):
            start = 0
            for i in range(seq_len):
                start = i if tokens[r, i] == BOS else start
                c = cnt[r, i - 1].astype(np.float32) * target[r, i - 1]
                want.append(lift.first if i == start else lift.blank if c.sum() == 0 else
                            sum(float(c[j] / c.sum()) * E[int(ids[r, i - 1, j])] for j in range(slots) if c[j] > 0))
        want = torch.stack(want)
        assert x.tolist() == tokens[:, :-1].reshape(-1).tolist() and (~target).sum() == 6  # 4 metadata + 2 padding targets
        assert torch.allclose(got, want, atol=1e-6), (got - want).abs().max()
        seq.lift = None
        none = lift.states(seq, E)
        assert torch.equal(none, torch.where((seq.pos == 0)[:, None], lift.first, lift.blank))
        n = 3000  # Eq. 8: with p = 0.5, m ~ U{0..5}; the dropped count max(m - 1, 0) is 0 w.p. 2/3, each of 1..4 w.p. 1/12
        seq = seq_of([5] * n)
        seq.lift = (torch.zeros(5 * n, slots, dtype=torch.long, device="cuda"), torch.ones(5 * n, slots, device="cuda"))
        dropped = (lift.states(seq, E, training=True) == lift.blank).all(1).view(n, 5).cpu()
    k = dropped.sum(1)
    assert torch.equal(dropped, (torch.arange(5) >= 1) & (torch.arange(5) <= k[:, None])), "not a prefix of 1..m-1"
    freq = (torch.bincount(k, minlength=5) / n).tolist()
    assert abs(freq[0] - 2 / 3) < 0.04 and all(abs(f - 1 / 12) < 0.025 for f in freq[1:]), freq
    print(f"ok  LIFT states from Packed's KD cache vs the raw bytes: max |diff| {(got - want).abs().max().item():.1e}; "
          f"first/blank at starts and without samples; prefix state dropout counts "
          + " ".join(f"{f:.3f}" for f in freq) + " (2/3, then 1/12 each)")


def test_lift_zero_init():
    """LIFT starts as the model without it (its W_d is zero): the full stack, given the teacher's states and with prefix
    state dropout (training), gives the loss of the same weights with LIFT off and every shared parameter's gradient
    bitwise; of LIFT's own parameters only W_d gets a gradient. (With deterministic algorithms: flash attention's
    backward otherwise sums dq with atomics, and reruns of the same model differ in 4 of 7, measured.)"""
    import dataclasses
    torch.manual_seed(0)
    off = Model(Config(**STACK)).cuda()
    for p in off.parameters():  # zero-initialized output projections and head would make the loss trivially equal
        p.data.normal_(0, 0.05)
    on = Model(dataclasses.replace(off.c, lift=True)).cuda()
    missing, _ = on.load_state_dict(off.state_dict(), strict=False)
    assert missing and all(k.startswith("lift.") for k in missing), missing
    idx, tgt = torch.randint(1, 512, (500,), device="cuda"), torch.randint(1, 512, (500,), device="cuda")
    states = kd_states(500, 512)
    losses = []
    torch.use_deterministic_algorithms(True)
    try:
        for m in (off, on):
            seq = seq_of([300, 200])
            seq.lift = states
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = m(idx, seq, tgt)
            loss.backward()
            losses.append(loss.detach())
    finally:
        torch.use_deterministic_algorithms(False)
    assert torch.equal(*losses), losses
    grads = dict(on.named_parameters())
    for name, p in off.named_parameters():
        g = grads[name].grad
        assert (p.grad is None and g is None) or torch.equal(p.grad, g), name
    live = [n for n, p in on.named_parameters() if n.startswith("lift.") and p.grad is not None and p.grad.any()]
    assert live == ["lift.down.weight"], live
    print(f"ok  LIFT at init: the full stack's loss with LIFT on and off bitwise equal ({losses[0].item():.6f}), every "
          f"shared gradient bitwise; only W_d's moves")


def test_lift_boundaries():
    """LIFT's states enter one position after the teacher's prediction and never cross a document: in the full stack
    with LIFT's fusion live (every weight random), changing the teacher's samples at position p of document A changes
    the logits from p + 1 on and none before (the samples at p are its prediction of the token at p + 1, the target at
    p), nor any of document B's; changing A's last samples changes nothing. Bitwise."""
    torch.manual_seed(0)
    m = Model(Config(**STACK, lift=True)).cuda().eval()
    for p in m.parameters():
        p.data.normal_(0, 0.05)
    idx = torch.randint(1, 512, (500,), device="cuda")
    ids, cnt = kd_states(500, 512)

    def logits(ids, cnt):
        seq = seq_of([300, 200])
        seq.lift = (ids, cnt)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return m(idx, seq)

    base = logits(ids, cnt)
    for p in (100, 299):
        ids2, cnt2 = ids.clone(), cnt.clone()
        ids2[p], cnt2[p] = torch.randint(0, 512, (12,), device="cuda"), 2.0
        out = logits(ids2, cnt2)
        assert torch.equal(out[:p + 1], base[:p + 1]) and torch.equal(out[300:], base[300:]), p
        assert torch.equal(out, base) if p == 299 else not torch.equal(out[p + 1], base[p + 1]), p
    print("ok  LIFT states: the samples at p reach the logits from p + 1 on, never before and never another document "
          "(bitwise)")


def test_lift_checkpoint():
    """A LIFT model's checkpoint round trip: after an optimizer step, saved as train.py saves (chrysalis/ckpt.py) and
    loaded into a fresh model and optimizers as a resume does, every weight and optimizer moment (LIFT's included) and
    the loss with states come back bitwise; generate.load (the Mac's scorer and server) rebuilds it from the
    checkpoint's config with the same logits, with and without states."""
    import tempfile

    from chrysalis.ckpt import Checkpointer
    from chrysalis.generate import load
    cfg = Config(vocab=512, d=256, layers=4, d_ff=512, attn_every=2, tokenizer=TOK, lift=True)
    idx, tgt = torch.randint(1, 512, (500,), device="cuda"), torch.randint(1, 512, (500,), device="cuda")
    states = kd_states(500, 512)

    def run(m, targets=None, lift=True):
        seq = seq_of([300, 200])
        seq.lift = states if lift else None
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return m(idx, seq, targets)

    models = []
    for seed in (0, 1):  # the second starts from other weights: the load must replace them all
        torch.manual_seed(seed)
        m = Model(cfg).cuda()
        models.append((m, *build(m, 0.01)))
    m, muon, adamw = models[0]
    seq = seq_of([300, 200])
    seq.lift = states
    with torch.autocast("cuda", dtype=torch.bfloat16):
        m(idx, seq, tgt).backward()
    muon.step()
    adamw.step()
    m.eval()
    with tempfile.TemporaryDirectory() as root:
        ck = Checkpointer(root)
        ck.save(1, m, muon, adamw, dict(config=vars(cfg)), blocking=True)
        m2, muon2, adamw2 = models[1]
        ck.load(ck.latest(), m2, muon2, adamw2)
        mac, _ = load(ck.latest(), "cuda")
    m2.eval()
    assert all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), m2.state_dict().values()))
    names = {id(p): n for n, p in m.named_parameters()}
    names2 = {n: p for n, p in m2.named_parameters()}
    for o, o2 in ((muon, muon2), (adamw, adamw2)):
        assert len(o.state) == len(o2.state)
        for p, st in o.state.items():
            st2 = o2.state[names2[names[id(p)]]]
            assert all(torch.equal(torch.as_tensor(v), torch.as_tensor(st2[k])) for k, v in st.items()), names[id(p)]
    assert any(n.startswith("lift.") for n in (names[id(p)] for p in adamw.state)) and torch.equal(run(m, tgt), run(m2, tgt))
    assert torch.equal(run(m), run(mac)) and torch.equal(run(m, lift=False), run(mac, lift=False))
    print("ok  LIFT checkpoint round trip: weights, Muon/AdamW moments and the loss bitwise after a resume's load; "
          "generate.load's logits bitwise, with and without states")


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def w_eff(w, r, c, u, v):
    """W_eff = diag(1 + r) PC(W) diag(1 + c) built by autograd ops, as a per-forward implementation would (PC with u None:
    off; r None: no multipliers)."""
    from chrysalis.model import pc
    core = w if u is None else pc(w, u, v)
    return core if r is None else (1 + r)[..., :, None] * core * (1 + c)[..., None, :]


def test_pc_layer():
    """pc() against the PC layer's definition by SVD (Prop. 1: each singular value σ of W / s becomes g(σ), then times
    s) in float64, on a tall, a wide and a stacked matrix: within bf16's rounding, as g's matmuls run in bf16. On a zero
    matrix (a zero-initialized output projection) the power iteration keeps its vectors, finite, PC(0) = 0, and the
    gradient there is finite: g's slope at 0 (2.083, bf16-rounded) times the incoming one."""
    from chrysalis.model import PC_COEFFS, Mult, pc, power_iter, power_iters, pull_backs
    torch.manual_seed(0)
    a0, a1, a2 = PC_COEFFS
    errs = []
    for shape in ((96, 64), (64, 96), (3, 80, 48)):
        w = torch.randn(shape, dtype=torch.float64) * 0.05
        u, v = power_iter(w, F.normalize(torch.randn(shape[:-1], dtype=torch.float64), dim=-1),
                          F.normalize(torch.randn(*shape[:-2], shape[-1], dtype=torch.float64), dim=-1))
        s = (u[..., None, :] @ w @ v[..., :, None])[..., 0, 0] + 1e-7
        U, S, Vh = torch.linalg.svd(w / s[..., None, None], full_matrices=False)
        ref = s[..., None, None] * (U * (S * (a0 + a1 * S**2 + a2 * S**4))[..., None, :] @ Vh)
        errs.append(((pc(w, u, v) - ref).norm() / ref.norm()).item())
        assert errs[-1] < 1e-2, (shape, errs[-1])
    mu = Mult("weight", (3, 64, 96), False, True)
    u, v = mu.u.clone(), mu.v.clone()
    w = torch.nn.Parameter(torch.zeros(3, 64, 96))
    power_iters([(w, mu)])
    assert torch.equal(mu.u, u) and torch.equal(mu.v, v) and torch.isfinite(mu.u).all() and torch.isfinite(mu.v).all()
    assert torch.equal(mu.effective(w), torch.zeros(3, 64, 96))
    g = torch.randn(3, 64, 96)
    w.grad = g.clone()
    pull_backs([(w, mu)])
    assert torch.isfinite(w.grad).all() and rel(w.grad, a0 * g) < 1e-2
    print(f"ok  PC layer (bf16 matmuls) vs its SVD definition in float64: max rel.err {max(errs):.1e}; zero matrix: "
          f"vectors kept, PC(0) = 0, gradient {rel(w.grad, a0 * g):.1e} from {a0} x the incoming one")


def test_mult_pull_back():
    """pull_backs (W.grad = ∂L/∂W_eff → ∂L/∂W, ∂L/∂r, ∂L/∂c: TII Eq. 4, then one VJP through PC) equals autograd through
    W_eff, for multipliers alone, PC alone and both; on a tall and a wide matrix (PC's two Gram branches), three matrices
    of one shape pulled back as one stack, and a stack of experts taken in three chunks; Mult.effective equals that
    W_eff. With both, W's gradient to bf16 precision: PC's bf16 VJP rounds its cotangent, which the two multiply by r and
    c in another order."""
    from chrysalis.model import Mult, power_iters, pull_backs
    torch.manual_seed(0)
    worst = 0.0
    for mult, pc in ((True, False), (False, True), (True, True)):
        for shape, count in (((96, 64), 3), ((64, 96), 3), ((5, 48, 80), 1)):
            pairs, wants = [], []
            for _ in range(count):
                mu = Mult("weight", shape, mult, pc)
                mu.CHUNK = 2 * shape[-2] * shape[-1]  # experts: 2 + 2 + 1
                w = torch.nn.Parameter(torch.randn(shape) * 0.05)
                with torch.no_grad():
                    for p in (mu.r, mu.c) if mult else ():
                        p.normal_(0, 0.3)
                power_iters([(w, mu)])
                g = torch.randn(shape)
                leaves = [t.detach().clone().requires_grad_() for t in (w, mu.r, mu.c) if t is not None]
                eff = w_eff(leaves[0], *(leaves[1:] if mult else (None, None)), mu.u, mu.v)
                wants.append(torch.autograd.grad((eff * g).sum(), leaves))
                assert rel(mu.effective(w), eff) < 1e-6
                w.grad = g.clone()
                pairs.append((w, mu))
            pull_backs(pairs)
            for (w, mu), want in zip(pairs, wants):
                errs = [rel(t.grad, b) for t, b in zip([t for t in (w, mu.r, mu.c) if t is not None], want)]
                assert max(errs) < (2e-3 if mult and pc else 1e-5), (mult, pc, shape, errs)
                worst = max(worst, *errs)
    print(f"ok  pull_backs vs autograd through W_eff (multipliers, PC, both; tall, wide, 3 of a shape stacked, 5 experts in "
          f"chunks): max rel.err {worst:.1e}")


def test_mult_micro_batches():
    """Once-per-step W_eff over a 2-micro-batch step: each micro-batch's ∂L/∂W_eff accumulates in W.grad (autograd, the
    embedding's row adds, K6's in-place adds) and one pull_backs maps the sum. Against building W_eff by autograd in every
    forward: the same gradients of W, r and c for a Linear with multipliers and PC (fp32; W's to bf16 precision, as PC's
    bf16 VJP of the sum rounds differently from the sum of the VJPs), the embedding and PolyNorm experts (K6 in bf16,
    against the per-token fp32 reference) with multipliers, as Model places them."""
    from chrysalis.model import Embedding, Linear, MoE, Mult, polynorm, power_iters, pull_backs
    torch.manual_seed(0)
    lin, emb = Linear(256, 192, bias=False).cuda(), Embedding(500, 64).cuda()
    moe = MoE(Config(d=256, d_ff=1024, moe_experts=8, moe_topk=3, act="polynorm", moe_scale=2.5)).cuda()
    lin.mult = Mult("weight", lin.weight.shape, True, True).cuda()
    emb.mult = Mult("weight", emb.weight.shape, True, False).cuda()
    moe.mult_gu, moe.mult_down = (Mult(n, getattr(moe, n).shape, True, False).cuda() for n in ("w_gu", "w_down"))
    pairs = [(lin.weight, lin.mult), (emb.weight, emb.mult), (moe.w_gu, moe.mult_gu), (moe.w_down, moe.mult_down)]
    with torch.no_grad():
        moe.w_down.normal_(0, 0.05)
        moe.bias.normal_(0, 0.1)
        moe.poly_a.uniform_(0.1, 0.6)
        for _, mu in pairs:
            mu.r.normal_(0, 0.3)
            mu.c.normal_(0, 0.3)
    power_iters(pairs)
    batches = [(torch.randn(300, 256, device="cuda"), torch.randint(0, 50, (300,), device="cuda"),
                torch.randn(300, 192, device="cuda"), torch.randn(300, 64, device="cuda"), torch.randn(300, 256, device="cuda"))
               for _ in range(2)]
    names = [(k, w, mu) for (w, mu), k in zip(pairs, ("lin", "emb", "gu", "down"))]
    leaves = {}
    for k, w, mu in names:
        for name, t in ((k, w), (k + ".r", mu.r), (k + ".c", mu.c)):
            leaves[name] = t.detach().clone().requires_grad_()
    eff = lambda k, mu: w_eff(leaves[k], leaves[k + ".r"], leaves[k + ".c"], mu.u, mu.v)  # noqa: E731
    for x, idx, gl, ge, gm in batches:  # per-forward autograd
        gu, down = eff("gu", moe.mult_gu), eff("down", moe.mult_down)
        scores = torch.sqrt(F.softplus(moe.router(x)))
        top = (scores + moe.bias).topk(3, -1).indices
        rows = []
        for t in range(300):
            wt = scores[t, top[t]] / scores[t, top[t]].sum() * 2.5
            rows.append(sum(wt[j] * (down[e] @ polynorm(gu[e] @ x[t], moe.poly_a[e], moe.poly_b[e]))
                            for j, e in enumerate(top[t].tolist())))
        loss = ((F.linear(x, eff("lin", lin.mult)) * gl).sum() + (F.embedding(idx, eff("emb", emb.mult)) * ge).sum()
                + (torch.stack(rows) * gm).sum())
        loss.backward()
    for x, idx, gl, ge, gm in batches:  # once per step: the caches, then one pull_back
        for layer in (lin, emb):
            layer.mult.sync(layer.weight)
        ((lin(x) * gl).sum() + (emb(idx) * ge).sum() + (moe(x) * gm).sum()).backward()  # + the shared expert: no matter
    pull_backs(pairs)
    errs = {}
    for k, w, mu in names:
        for name, t in ((k, w), (k + ".r", mu.r), (k + ".c", mu.c)):
            errs[name] = rel(t.grad, leaves[name].grad)
    tol = {k: 1e-2 if k == "lin" else 1e-5 if k.startswith(("lin", "emb")) else 2e-2 for k in errs}  # experts: bf16 on K6
    assert all(errs[k] < tol[k] for k in errs), errs
    print("ok  2 micro-batches, once-per-step W_eff + pull_back vs per-forward autograd: "
          + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))


def test_mult_meta_step():
    """MetaStep with multipliers and PC (implementation notes §3.4): the first half's ∂L/∂W_eff is pulled back at W
    before the move, which follows the resulting ∂L/∂W; PC's vectors are fitted to the moved weights, and the second
    half's is pulled back there before restore(). Without PC (the experts' multipliers) no first-half gradient is set
    aside: both halves' ∂L/∂W_eff sum in W.grad, and ∂L/∂r, ∂L/∂c get the first half's share at W from shift(). The sums
    equal autograd's with W_eff built per forward at the weights and vectors each half ran at (to bf16 precision: PC's
    VJP and the move it steers run in bf16); restore() brings W back. From a random W, and from a zero-initialized one,
    which the move takes off zero: PC(W') then stays within its range (‖PC(W')‖₂ ≤ 1.01 ‖W'‖₂ by g's maximum, plus
    bf16's rounding) where unfitted, random vectors blew W' / s up (a smoke run's gradient norm: 3008 against 8.4)."""
    from chrysalis.model import Linear, Mult, pc, power_iter, power_iters, pull_backs
    from chrysalis.optim import MetaStep
    for with_pc, init in ((True, "random"), (True, "zero"), (False, "random"), (False, "zero")):
        torch.manual_seed(0)
        lin = Linear(256, 192, bias=False).cuda()
        mu = lin.mult = Mult("weight", lin.weight.shape, True, with_pc).cuda()
        with torch.no_grad():
            if init == "random":
                lin.weight.normal_(0, 0.05)
            else:
                lin.weight.zero_()
            mu.r.normal_(0, 0.3)
            mu.c.normal_(0, 0.3)
        power_iters([(lin.weight, mu)])
        halves = [(torch.randn(300, 256, device="cuda"), torch.randn(300, 192, device="cuda")) for _ in range(2)]
        w0, eta = lin.weight.detach().clone(), 0.3
        w, r, c = (t.detach().clone().requires_grad_() for t in (lin.weight, mu.r, mu.c))
        (x, g), (x2, g2) = halves
        first = torch.autograd.grad((F.linear(x, w_eff(w, r, c, mu.u, mu.v)) * g).sum(), (w, r, c))
        moved = (w.detach() - (first[0] * (eta / first[0].norm())).bfloat16().float()).requires_grad_()
        u2, v2 = power_iter(moved.detach(), mu.u, mu.v) if with_pc else (None, None)
        second = torch.autograd.grad((F.linear(x2, w_eff(moved, r, c, u2, v2)) * g2).sum(), (moved, r, c))
        meta = MetaStep([lin.weight], eta, [(lin.weight, mu)])
        grow = 1.0
        for i, (x, g) in enumerate(halves):
            if i == 1:
                meta.shift()
                assert with_pc == bool(mu.first), "only a PC layer's first-half gradients are set aside"
                if with_pc:
                    grow = (torch.linalg.matrix_norm(pc(lin.weight.detach(), mu.u, mu.v), 2)
                            / torch.linalg.matrix_norm(lin.weight.detach(), 2)).item()
            mu.sync(lin.weight)  # as Model.trunk: W_eff at the moved weights for the second half
            (lin(x) * g).sum().backward()
        pull_backs([(lin.weight, mu)])
        meta.restore()
        errs = [rel(t.grad, a + b) for t, a, b in zip((lin.weight, mu.r, mu.c), first, second)]
        assert max(errs) < 2e-3 and grow < 1.02 and (lin.weight - w0).abs().max() < 1e-6, (init, errs, grow)
        how = "and PC, each half pulled back at its weights and vectors" if with_pc else "without PC, no gradient held"
        print(f"ok  MetaStep with multipliers {how}, from a {init} W: W, r, c gradients rel.err "
              + ", ".join(f"{e:.1e}" for e in errs) + (f"; ‖PC(W')‖₂ / ‖W'‖₂ {grow:.3f}" if with_pc else ""))


def test_meta_step_experts():
    """MetaStep on routed experts in MXFP8 with multipliers (no PC): the second half runs on the kernels' copies of the
    moved experts (MoE.cache) while W stays bitwise untouched and no move is kept; W's gradient equals, bit for bit, the
    one a move of W itself gives (∂L/∂W reads no W), and the multipliers' differ by the second half's Σ d (1 + c)
    ∂L/∂W_eff, about |d| / |W| of them (here ~1e-3, rung B's ~5e-4); restore() has the copies remade from W."""
    from chrysalis.model import MoE, Mult, pull_backs
    from chrysalis.optim import MetaStep
    torch.manual_seed(0)
    moe = MoE(Config(d=256, d_ff=384, moe_experts=8, moe_topk=2, act="polynorm")).cuda()  # experts [8, 192, 256]
    moe.mult_gu, moe.mult_down = (Mult(n, getattr(moe, n).shape, True, False).cuda() for n in ("w_gu", "w_down"))
    with torch.no_grad():
        moe.w_down.normal_(0, 0.036)  # zero-initialized: as trained, it carries a gradient into w_gu
        for mu in (moe.mult_gu, moe.mult_down):
            mu.r.normal_(0, 0.3)
            mu.c.normal_(0, 0.3)
    moe.use_fp8(mx=True)
    pairs = [(moe.w_gu, moe.mult_gu), (moe.w_down, moe.mult_down)]
    w0 = [moe.w_gu.detach().clone(), moe.w_down.detach().clone()]
    halves = [(torch.randn(512, 256, device="cuda"), torch.randn(512, 256, device="cuda")) for _ in range(2)]

    def step(cached):
        for p in (moe.w_gu, moe.w_down, *moe.mult_gu.parameters(), *moe.mult_down.parameters()):
            p.grad = None
        meta = MetaStep([moe.w_gu, moe.w_down], 0.03, pairs, [moe] if cached else ())
        for i, (x, g) in enumerate(halves):
            if i == 1:
                meta.shift()
                kept = len(meta.moves)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                (moe(x).float() * g).sum().backward()  # its sync, as Model.trunk's, keeps the moved copies
        pull_backs(pairs)
        meta.restore()
        return [p.grad.clone() for p in (moe.w_gu, moe.w_down, moe.mult_gu.r, moe.mult_gu.c, moe.mult_down.r,
                                         moe.mult_down.c)], kept

    cached, kept = step(True)
    untouched = all(torch.equal(p, w) for p, w in zip((moe.w_gu, moe.w_down), w0))
    moe.sync()  # restore() dropped the key: the copies remade from W
    remade = moe.w8_gu.clone()
    moe._synced = None
    moe.sync()  # and once more, forced
    fresh = torch.equal(remade, moe.w8_gu)
    moved, _ = step(False)  # the move of W itself (as for a dense matrix), whose W comes back within fp32 rounding
    assert kept == 0 and untouched and fresh, (kept, untouched, fresh)
    assert all(torch.equal(a, b) for a, b in zip(cached[:2], moved[:2])), "W's gradient differs"
    errs = [rel(a, b) for a, b in zip(cached[2:], moved[2:])]
    assert max(errs) < 5e-3, errs
    print("ok  MetaStep on MXFP8 experts moved in their kernels' copies only: W bitwise untouched, no move kept, the "
          "copies remade from W after restore; W's gradient bitwise a real move's, the multipliers' rel.err "
          + ", ".join(f"{e:.1e}" for e in errs))


def test_mult_checkpoint():
    """A checkpoint round trip with learnable multipliers and PC, after a training step: weights, multipliers, the power
    iteration's vectors and the multipliers' AdamW moments come back exactly, and the restored model's logits equal the
    original's bit for bit. The multipliers train in an AdamW group of their own (decay 2e-3)."""
    import tempfile

    from chrysalis.ckpt import Checkpointer
    from chrysalis.model import mult_ids, mults, power_iters, pull_backs
    cfg = Config(vocab=512, d=256, layers=4, d_ff=512, attn_every=2, moe_experts=8, act="polynorm", mult=True, pc=True)
    torch.manual_seed(0)
    m = Model(cfg).cuda()
    muon, adamw = build(m, 0.01)
    assert {id(p) for p in adamw.param_groups[-1]["params"]} == mult_ids(m) and adamw.param_groups[-1]["weight_decay"] == 2e-3
    idx, tgt = torch.randint(1, 512, (500,), device="cuda"), torch.randint(1, 512, (500,), device="cuda")
    power_iters(mults(m))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        m(idx, seq_of([300, 200]), tgt).backward()
    pull_backs(mults(m))
    muon.step()
    adamw.step()
    m.zero_grad(set_to_none=True)
    power_iters(mults(m))
    with tempfile.TemporaryDirectory() as d:
        ck = Checkpointer(d)
        ck.save(1, m, muon, adamw, dict(config=vars(cfg)), blocking=True)
        torch.manual_seed(1)
        m2 = Model(cfg).cuda()
        muon2, adamw2 = build(m2, 0.01)
        ck.load(ck.latest(), m2, muon2, adamw2)
    a, b = m.state_dict(), m2.state_dict()
    kinds = {k.rsplit(".", 1)[1] for k in a if ".mult" in k}
    assert kinds == {"r", "c", "u", "v"} and a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a), kinds
    for p, q in zip(adamw.param_groups[-1]["params"], adamw2.param_groups[-1]["params"]):
        assert all(torch.equal(adamw.state[p][k], adamw2.state[q][k]) for k in ("exp_avg", "exp_avg_sq"))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        assert torch.equal(m.eval()(idx, seq_of([300, 200])), m2.eval()(idx, seq_of([300, 200])))
    print(f"ok  checkpoint round trip with multipliers and PC ({len([k for k in a if '.mult' in k])} tensors): state, "
          f"AdamW moments and logits bit-identical")


def test_mult_mac_path():
    """The Mac scores and generates through chrysalis.generate.load (eval/core.load the same), which merges each W_eff
    into its matrix; with every lever whose matrices carry multipliers (ExoFormer, LIFT, CPLM, MoME, Engram), and KHA
    and the value residual beside them. On one device the merged model's logits equal the unmerged model's bit for bit, experts included,
    both under bf16 autocast (inside which the unmerged model builds its caches: PC's numerics must not follow it).
    Across devices, the Mac's path on the CPU (bf16 matmuls under autocast) gives the training model's logits on CUDA
    within bf16 tolerance, where the raw matrices would be far off: on a dense model, as with experts bf16 noise flips
    near-tie top-k picks (6% overall at 8 experts, before or after a merge)."""
    import json
    import tempfile

    from safetensors.torch import save_file
    from chrysalis.generate import load
    from chrysalis.model import mults, power_iters
    tok = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tokenizer/tokenizer.json")
    idx = torch.randint(2, 512, (300,))
    cu = torch.tensor([0, 180, 300])
    seq = Seq(cu.int(), cu, torch.cat([torch.arange(180), torch.arange(120)]), 180)
    for experts in (8, 0):
        cfg = Config(vocab=512, d=256, layers=4, d_ff=512, attn_every=2, moe_experts=experts, act="polynorm",
                     residual="attnres", attnres_blocks=2, engram_rows=1009, mome_rows=97, tokenizer=tok, kha=True,
                     exo=True, value_residual=True, lift=True, cplm=True, mult=True, pc=True)
        torch.manual_seed(0)
        m = Model(cfg).cuda()
        with torch.no_grad():
            for p in m.parameters():  # zero-initialized output projections would hide most of the computation
                p.normal_(0, 0.05)
            for _, mu in mults(m):
                mu.r.normal_(0, 0.3)
                mu.c.normal_(0, 0.3)
        power_iters(mults(m))
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            want = m.eval()(idx.cuda(), seq_of([180, 120])).float().cpu()
        state = {k: v.contiguous().cpu() for k, v in m.state_dict().items()}
        with tempfile.TemporaryDirectory() as d:
            save_file(state, f"{d}/model.safetensors")
            json.dump(dict(config=vars(cfg)), open(f"{d}/meta.json", "w"))
            mac, _ = load(d, torch.device("cpu"))
        unmerged, raw = Model(cfg), Model(Config(**{**vars(cfg), "mult": False, "pc": False}))
        unmerged.load_state_dict(state)
        raw.load_state_dict({k: v for k, v in state.items() if ".mult" not in k})
        assert not any(".mult" in k for k in mac.state_dict())
        centred = lambda t: t - t.mean(-1, keepdim=True)  # noqa: E731  (CPLM's log-probabilities sit near -log V)
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            got = mac(idx, seq)
            assert torch.equal(got, unmerged.eval()(idx, seq)), experts
            err, off = rel(centred(got), centred(want)), rel(centred(raw.eval()(idx, seq)), centred(want))
        if not experts:
            assert err < 3e-2 and off > 0.1, (err, off)
            print(f"ok  Mac path (generate.load merges W_eff; every lever with multipliers): merged = unmerged bit for bit "
                  f"(8 experts; dense); on the CPU vs the training model on CUDA, dense: rel.err {err:.1e} (the raw "
                  f"matrices: {off:.2f})")



def width_pair(arch, dev="cuda", **kw):
    """A narrow model (d, FFN and expert widths half the final ones, the final model's heads) with trained-looking
    weights, and the model width growth makes of it at the same depth: every state tensor through chrysalis/model.widen,
    as train.py's grow() maps them. arch "chrysalis6": every lever of the merged stack (DAR, PolyNorm experts in every
    other layer, Canon, GDN h0, KHA, ExoFormer, the value residual, the mimetic init, MoME in pairs, the bigram table,
    CPLM, LIFT, learnable multipliers and PC, NITP, SimReg, grafted Engram); "chrysalis": Chrysalis 4's (AttnRes,
    SwiGLU experts, hashed Engram)."""
    import dataclasses
    from chrysalis.model import ARCHS, mults, power_iters, widen
    c = Config(**{**ARCHS[arch], **dict(vocab=512, d=256, layers=4, d_ff=512, attn_every=2, tokenizer=TOK, moe_experts=8,
                                         engram_rows=101, engram_layers=(1, 2)), **kw})
    torch.manual_seed(0)
    small = Model(dataclasses.replace(c, d=c.d // 2, d_ff=c.d_ff // 2)).to(dev)
    with torch.no_grad():
        for p in small.parameters():  # trained-looking: the zero-initialized matrices too, every other one off its init
            p.add_(torch.randn_like(p), alpha=0.05)
        for mo in small.moes:
            mo.bias.normal_(0, 0.01)
        for mo in small.momes:  # MoME's slots picked with clear margins: random gates leave many near-ties (24 slots)
            mo.gate.bias.normal_(0, 4.0)
    power_iters(mults(small))  # PC's vectors fitted to the weights, as train.py fits them before the first step
    wide = Model(c).to(dev)
    with torch.no_grad():
        old = small.state_dict()
        for k, v in wide.state_dict().items():
            v.copy_(widen(k, old[k], v.shape, c))
    assert small.c.heads == wide.c.heads == 2 and small.blocks[1].mix.qkv.weight.shape[1] == 128
    return small, wide


def width_seq(dev="cuda", n=600):
    """A pack of two documents, with Memory Grafting's donor states and LIFT's teacher samples (the same every call)."""
    torch.manual_seed(2)
    cu = torch.tensor([0, 350, n], device=dev)
    seq = Seq(cu.int(), cu, torch.cat([torch.arange(350), torch.arange(n - 350)]).to(dev), 350, cu_cpu=cu.cpu())
    seq.graft = (torch.randn(n, 2, 512).bfloat16().to(dev), (torch.rand(n) < 0.5).to(dev))
    seq.lift = tuple(t.to(dev) for t in kd_states(n, 512))
    return seq


def test_width_growth():
    """Width growth (train.py --grow-width, chrysalis/model.widen) keeps the function, so every activation keeps its RMS:
    a narrow model with trained-looking weights and its widened copy, every lever of chrysalis6 on, and Chrysalis 4's
    stack (AttnRes, SwiGLU experts in two blocks, hashed Engram). Every module's output in a forward pass keeps its RMS,
    and so do the LM head's logits, the model's output (CPLM's mixture) and the training loss (NITP, SimReg and LIFT's
    state dropout included), within bf16. On the CPU in fp32 (the PyTorch paths; the PC layer off, whose matmuls run in
    bf16) every output also equals the narrow model's, as [x, x] where a width doubled (both halves), within the bf16
    roundings those paths share with the kernels (the delta rule's inputs, the experts' matmuls), at all but the few
    tokens where those roundings flip a near-tie top-k pick of the experts. On CUDA under bf16 autocast (the training
    kernels, PC on) such flips are many more. Engram's key norm is the narrow one's / sqrt(2) by design: its gain absorbs
    the gate's d^-1/2."""
    import contextlib
    for dev in ("cpu", "cuda"):
        torch.manual_seed(0)
        idx, tgt = torch.randint(2, 512, (600,)).to(dev), torch.randint(2, 512, (600,)).to(dev)
        for arch, kw in (("chrysalis6", dict(mome_rows=256, pc=dev == "cuda")), ("chrysalis", dict(attnres_blocks=2))):
            small, wide = width_pair(arch, dev, **kw)
            acts = []
            for m in (small, wide):
                got, hooks = {}, []
                for name, mod in m.named_modules():
                    hooks.append(mod.register_forward_hook(
                        lambda mod, i, o, name=name: got.setdefault(name, []).append(o.float()) if torch.is_tensor(o) else None))
                with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16) if dev == "cuda" else contextlib.nullcontext():
                    m.eval()(idx, width_seq(dev))
                    seq = width_seq(dev)
                    torch.manual_seed(1)  # LIFT's state dropout draws
                    got["loss"] = [m.train()(idx, seq, tgt).float()[None]]
                for h in hooks:
                    h.remove()
                acts.append(got)
            assert acts[0].keys() == acts[1].keys()
            rms_err, off, worst, n = 0.0, 0.0, "", 0
            for name, outs in acts[0].items():
                for x, y in zip(outs, acts[1][name]):
                    if y.shape != x.shape:  # a doubled width: [x, x]
                        assert y.shape[:-1] == x.shape[:-1] and y.shape[-1] == 2 * x.shape[-1], (name, x.shape, y.shape)
                    y = y * 2**0.5 if name.endswith("engram.kn") else y
                    r = (y.pow(2).mean().sqrt() / x.pow(2).mean().sqrt() - 1).abs().item()
                    rms_err, n = max(rms_err, r), n + 1
                    if x.dim() > 1:  # tokens (rows) off by more than 1e-2 of the mean row's norm, in either half
                        rows = x.flatten(1).norm(dim=1).mean()
                        f = max(((h - x).flatten(1).norm(dim=1) > 1e-2 * rows).float().mean().item()
                                for h in y.unflatten(-1, (-1, x.shape[-1])).unbind(-2))
                        off, worst = max((off, worst), (f, name))
            head, loss = rel(acts[1]["head"][0], acts[0]["head"][0]), abs(acts[1]["loss"][0] / acts[0]["loss"][0] - 1).item()
            print(f"    {dev} {arch}: {n} activations: RMS within {rms_err:.1e}; logits {head:.1e}, loss {loss:.1e} (at "
                  f"{acts[0]['loss'][0].item():.4f})" + (f"; tokens off by over 1e-2: at most {off:.1%} ({worst})"
                                                         if dev == "cpu" else ""))
            if dev == "cpu":
                assert rms_err < 1e-3 and head < 1e-2 and loss < 1e-4 and off < 0.03, (arch, rms_err, head, loss, off, worst)
            else:
                assert rms_err < 1e-2 and head < 6e-2 and loss < 1e-3, (arch, rms_err, head, loss)
    print("ok  width growth keeps the function: every activation's RMS, the logits and the loss within bf16, every "
          "chrysalis6 lever on and in Chrysalis 4's stack; on the CPU in fp32, every activation's values ([x, x] where a "
          "width doubled) at all but a few near-tie expert picks")


def test_width_optimizer():
    """Width growth's optimizer handling (SPARKLING §4.2-4.3): grow()'s map of the narrow model's states after a step
    (chrysalis/model.widen_state) keeps every moment of the old entries, in place, and zeroes the copies' (Muon's
    momentum, Muon-VS's variance, the lookahead's EMA, AdamW's moments); step counts and the bigram table's per-row
    moment, which the copies share with their rows, carry over. Then, with Parameter.widened set as train.py's make()
    sets it, set_lr's `widened` = 1.3 moves every copy 1.3 times as far as `widened` = 1 does (Muon, fused AdamW and the
    bigram table's lean Adam; weight decay off), and every old entry exactly as far."""
    from chrysalis.model import mults, pull_backs, widen_state, widened_views, width_axes
    from chrysalis.optim import set_lr
    small, wide = width_pair("chrysalis6", mome_rows=256)
    c = wide.c
    idx, tgt = torch.randint(2, 512, (600,), device="cuda"), torch.randint(2, 512, (600,), device="cuda")

    def grads(m):
        m.zero_grad(set_to_none=True)
        seq = width_seq()
        torch.manual_seed(1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            m.train()(idx, seq, tgt).backward()
        pull_backs(mults(m))

    narrow = build(small, 0.01, muon_vs=True, lookahead=0.99)
    grads(small)
    for o in narrow:
        o.step()
    opts = build(wide, 0.01, muon_vs=True, lookahead=0.99)
    old = dict(small.named_parameters())
    kinds = set()
    for n, p in wide.named_parameters():
        q = old[n]
        if q.shape != p.shape:
            p.widened = [(a, b) for a, b, _ in width_axes(n, q.shape, p.shape, c)]
        for o, w in zip(narrow, opts):
            if q in o.state:
                w.state[p] = widen_state(o.state[q], n, q.shape, p.shape, c)
                for k, v in w.state[p].items():
                    if hasattr(p, "widened") and torch.is_tensor(v) and v.shape == p.shape:
                        keep = torch.ones_like(v, dtype=torch.bool)
                        for view in widened_views(keep, p.widened):
                            view.fill_(False)
                        assert torch.equal(v[keep], o.state[q][k].flatten()) and not v[~keep].any(), (n, k)
                        kinds.add(k)
                    else:
                        assert torch.equal(torch.as_tensor(v), torch.as_tensor(o.state[q][k])), (n, k)
    assert kinds == {"m", "v", "la", "exp_avg", "exp_avg_sq"}, kinds
    for o in opts:
        for g in o.param_groups:
            g["weight_decay"] = 0.0
    grads(wide)
    g0 = {p: p.grad for p in wide.parameters() if p.grad is not None}
    p0 = {p: p.detach().clone() for p in wide.parameters()}
    s0 = [{p: {k: v.clone() if torch.is_tensor(v) else v for k, v in st.items()} for p, st in o.state.items()} for o in opts]
    moved = []
    for rate in (1.0, 1.3):
        with torch.no_grad():
            for p in wide.parameters():
                p.copy_(p0[p])
                p.grad = g0[p].clone() if p in g0 else None
        for o, s in zip(opts, s0):
            o.state.clear()
            o.state.update({p: {k: v.clone() if torch.is_tensor(v) else v for k, v in st.items()} for p, st in s.items()})
        set_lr(opts, 1.0, rate)
        for o in opts:
            o.step()
        moved.append({p: p.detach() - p0[p] for p in wide.parameters()})
    errs, n_wide = {}, 0
    rows = [p for g in opts[1].param_groups if g.get("rows") for p in g["params"]]
    for n, p in wide.named_parameters():
        a, b = moved[0][p], moved[1][p]
        if not hasattr(p, "widened"):
            assert torch.equal(a, b), n
            continue
        n_wide += 1
        keep = torch.ones_like(p, dtype=torch.bool)
        for view in widened_views(keep, p.widened):
            view.fill_(False)
        assert torch.equal(a[keep], b[keep]), n
        kind = "Muon" if p in opts[0].state else "lean Adam" if any(p is r for r in rows) else "AdamW"
        e = max(((vb - 1.3 * va).abs().max() / va.abs().max().clamp(min=1e-30)).item()
                for va, vb in zip(widened_views(a, p.widened), widened_views(b, p.widened)))
        errs[kind] = max(errs.get(kind, 0.0), e)
    # the bigram table is bf16 (record #360's): a move between two bf16 values resolves to half an ulp of the row at
    # each end, ~1e-2 of one step here
    assert set(errs) == {"Muon", "AdamW", "lean Adam"} and errs["lean Adam"] < 2e-2, errs
    assert max(errs["Muon"], errs["AdamW"]) < 5e-3, errs
    print(f"ok  width growth's optimizer state: old entries' moments kept in place, the copies' zero ({sorted(kinds)}); "
          f"set_lr's widened = 1.3 moves the copies of {n_wide} widened parameters 1.3x as far (max rel. dev. "
          + ", ".join(f"{k} {v:.1e}" for k, v in sorted(errs.items())) + "), the old entries bit for bit as far")


if __name__ == "__main__":
    test_width_growth()
    test_width_optimizer()
    test_pc_layer()
    test_mult_pull_back()
    test_mult_micro_batches()
    test_mult_meta_step()
    test_meta_step_experts()
    test_mult_checkpoint()
    test_mult_mac_path()
    test_cplm()
    test_fla_chunks()
    test_compiled_levers()
    test_padded_segments()
    test_cuda_graphs()
    test_no_host_sync()
    test_small_grads()
    test_dyck()
    test_pieces()
    test_packed_phases()
    test_bags()
    test_embedding_grad()
    test_attnres_trunk()
    test_dar_reduces_to_attnres()
    test_dar_gradients()
    test_dar_checkpoint()
    test_mome_bags()
    test_mome_table_grad()
    test_mome_rows()
    test_mome_groups()
    test_mome_checkpoint()
    test_mome_adam()
    test_bigram_hash()
    test_bigram_rows()
    test_bigram_paths()
    test_bigram_adam()
    test_graft_lookup()
    test_graft_engram()
    test_graft_paths()
    test_kha_identity()
    test_kha_paths()
    test_sink_gradient()
    test_exo_vres_init()
    test_exo_vres_paths()
    test_mimetic_init()
    test_levers_checkpoint()
    test_global_balance()
    test_decontamination()
    test_tpt()
    test_canon_recompute()
    test_simreg()
    test_moe_matches_naive()
    test_moe_polynorm()
    test_moe_gradients()
    test_moe_matches_copies()
    test_quantile_balancing()
    test_orthogonalize()
    test_param_groups()
    test_fp8_weight_cache()
    test_loader()
    test_no_cross_document_leakage()
    test_lift_states()
    test_lift_zero_init()
    test_lift_boundaries()
    test_lift_checkpoint()
