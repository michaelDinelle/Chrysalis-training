"""Custom-kernel checks against PyTorch references, plus speed/memory vs the unfused path. GPU box:
python tests/test_kernels.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench"))
from kernels.depth_attn import depth_attn, merge as depth_merge, reference as depth_reference  # noqa: E402
from kernels.grouped_gemm import (grouped_linear, grouped_linear_fp8, quantize_weight,  # noqa: E402
                                  reference as gmm_reference, tile_map)
from kernels.linear_ce import linear_softcap_ce, reference, sampled_candidates  # noqa: E402
from kernels.moe_balance import quantile_balance, reference as balance_reference  # noqa: E402
from kernels.muon import (muon_post, muon_pre, newton_schulz, newton_schulz_cublas, post_reference,  # noqa: E402
                          pre_reference, reference as ns_reference)
from chrysalis.optim import NS_STEPS  # noqa: E402
from timing import timed  # noqa: E402


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def stacked(r):
    """(out [NQ, N, D], lse [NQ, N]) from depth_attn's per-query outputs (or the reference's stacked ones)."""
    return torch.stack(list(r[0])), torch.stack(list(r[1]))


def test_linear_ce_numerics():
    torch.manual_seed(0)
    n, d, V, cap = 3000, 256, 65536, 15.0  # n not a multiple of the chunk: exercises the tail
    h = (torch.randn(n, d, device="cuda") * 2).bfloat16().requires_grad_()
    w = (torch.randn(V, d, device="cuda") * 0.05).requires_grad_()
    t = torch.randint(0, V, (n,), device="cuda")
    loss = linear_softcap_ce(h, w, t, cap, chunk=1024)
    (loss * 0.5).backward()  # two micro-batches at half weight (backward scales its saved gradients in place)
    (linear_softcap_ce(h, w, t, cap, chunk=1024) * 0.5).backward()
    gh, gw = h.grad, w.grad
    h32 = h.detach().float().requires_grad_()
    w32 = w.detach().bfloat16().float().requires_grad_()  # same bf16-rounded weights the kernel multiplies
    ref = reference(h32, w32, t, cap)
    rh, rw = torch.autograd.grad(ref, (h32, w32))
    errs = dict(loss=abs(loss.item() - ref.item()) / ref.item(), dh=rel(gh, rh), dw=rel(gw, rw))
    assert all(e < 1e-2 for e in errs.values()), errs
    assert gw.dtype == torch.float32
    with torch.no_grad():  # the eval path skips gradient work and must give the same loss
        assert abs(linear_softcap_ce(h, w, t, cap, chunk=1024).item() - loss.item()) < 1e-5
    print("ok  fused LM head + softcap + loss vs fp32 reference: " + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))


def test_linear_ce_multilabel():
    """[N, S] targets (token superposition): each row's loss is the mean CE of its labels, -1 empty, a row with none
    zero; loss and both gradients match the fp32 reference."""
    torch.manual_seed(0)
    n, d, V, cap, S = 3000, 256, 65536, 15.0, 6
    h = (torch.randn(n, d, device="cuda") * 2).bfloat16().requires_grad_()
    w = (torch.randn(V, d, device="cuda") * 0.05).requires_grad_()
    t = torch.randint(0, V, (n, S), device="cuda")
    t[torch.rand(n, S, device="cuda") < 0.2] = -1  # empty slots
    t[:7] = -1  # rows with no label at all
    loss = linear_softcap_ce(h, w, t, cap, chunk=1024)
    gh, gw = torch.autograd.grad(loss, (h, w))
    h32, w32 = h.detach().float().requires_grad_(), w.detach().bfloat16().float().requires_grad_()
    ref = reference(h32, w32, t, cap)
    rh, rw = torch.autograd.grad(ref, (h32, w32))
    errs = dict(loss=abs(loss.item() - ref.item()) / ref.item(), dh=rel(gh, rh), dw=rel(gw, rw))
    assert all(e < 1e-2 for e in errs.values()), errs
    assert gh[:7].abs().max() == 0, "rows without labels must get no gradient"
    one = linear_softcap_ce(h.detach(), w.detach(), t[:, :1].clamp(min=0), cap)  # S = 1 equals the [N] path
    assert abs(one.item() - linear_softcap_ce(h.detach(), w.detach(), t[:, 0].clamp(min=0), cap).item()) < 1e-6
    print("ok  fused LM head + loss with 6 labels per row vs fp32 reference: " + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))


def test_linear_ce_accumulate():
    """accumulate=True adds the weight gradient (times the upstream gradient) straight into weight.grad, across two
    backward passes, and leaves the input gradient as autograd computes it."""
    torch.manual_seed(0)
    n, d, V, cap = 3000, 256, 65536, 15.0
    h = (torch.randn(n, d, device="cuda") * 2).bfloat16().requires_grad_()
    w = (torch.randn(V, d, device="cuda") * 0.05).requires_grad_()
    t = torch.randint(0, V, (n,), device="cuda")
    for _ in range(2):
        (linear_softcap_ce(h, w, t, cap, chunk=1024, accumulate=True) / 4).backward()
    gh, gw = torch.autograd.grad(linear_softcap_ce(h, w, t, cap, chunk=1024) / 4, (h, w))
    errs = dict(dh=rel(h.grad, 2 * gh), dw=rel(w.grad, 2 * gw))
    assert all(e < 1e-5 for e in errs.values()) and w.grad.dtype == torch.float32, errs
    print("ok  fused LM head + loss, weight gradient accumulated in place: " + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))


def test_linear_ce_weighted():
    """Weighted labels (distillation's soft targets, with empty slots and rows without labels), row weights (some
    zero), MiLe's entropy weighting at gamma 1, all three at once, and all three normalized by the mean factor
    (gamma_norm): loss and both gradients match the fp32 reference, the per-row factors match (1 + H)^gamma from fp32
    logits, rows with nothing to learn get no gradient, and gamma_norm in accumulate mode scales the weight gradient
    before adding it (bitwise the autograd one). Without the options (or with row weights all one) the loss and
    gradients are bitwise those taken before any option ran."""
    torch.manual_seed(0)
    n, d, V, cap, S = 1500, 256, 50000, 15.0, 6  # V not a multiple of the kernel's 4096-column block: padded columns
    h = (torch.randn(n, d, device="cuda") * 2).bfloat16().requires_grad_()
    w = (torch.randn(V, d, device="cuda") * 0.05).requires_grad_()
    t = torch.randint(0, V, (n, S), device="cuda")
    t[torch.rand(n, S, device="cuda") < 0.2] = -1  # empty slots
    t[:7] = -1  # rows with no label at all
    lw = torch.rand(n, S, device="cuda") * (t >= 0)
    lw = lw / lw.sum(1, keepdim=True).clamp(min=1e-9)  # soft targets: each row's weights sum to 1
    rw = torch.rand(n, device="cuda") * 2
    rw[::5] = 0  # masked rows

    def run(**kw):
        loss = linear_softcap_ce(h, w, t, cap, chunk=512, **kw)
        return (loss, *torch.autograd.grad(loss, (h, w)))

    base = run()
    h32, w32 = h.detach().float().requires_grad_(), w.detach().bfloat16().float().requires_grad_()
    with torch.no_grad():
        lp = (cap * torch.tanh(h32 @ w32.T / cap)).log_softmax(-1)
        ent = 1 - (lp.exp() * lp).sum(1)  # 1 + H
        del lp
    worst = {}
    every = dict(weights=lw, row_weights=rw, gamma=1.0)
    for kw in (dict(weights=lw), dict(row_weights=rw), dict(gamma=1.0), every, dict(every, gamma_norm=True)):
        factors = torch.empty(n, device="cuda")
        loss, gh, gw = run(**kw, factor_out=factors)
        ref = reference(h32, w32, t, cap, **kw)
        rh, rgw = torch.autograd.grad(ref, (h32, w32))
        errs = dict(loss=abs(loss.item() - ref.item()) / ref.item(), dh=rel(gh, rh), dw=rel(gw, rgw),
                    factor=rel(factors, ent ** kw.get("gamma", 0.0)))  # ones when gamma is 0
        assert all(e < 1e-2 for e in errs.values()), (kw.keys(), errs)
        dead = (t < 0).all(1) | ((rw == 0) & ("row_weights" in kw))
        assert gh[dead].abs().max() == 0, "rows with no labels or zero weight must get no gradient"
        worst = {k: max(v, worst.get(k, 0.0)) for k, v in errs.items()}
    linear_softcap_ce(h, w, t, cap, chunk=512, accumulate=True, gamma_norm=True, **every).backward()
    _, gh, gw = run(gamma_norm=True, **every)
    assert torch.equal(h.grad, gh) and torch.equal(w.grad, gw), "gamma_norm in accumulate mode"
    h.grad = w.grad = None
    for kw in (dict(weights=None, row_weights=None, gamma=0.0), dict(row_weights=torch.ones(n, device="cuda"))):
        assert all(torch.equal(a, b) for a, b in zip(run(**kw), base)), kw
    print("ok  fused LM head + loss with weighted labels, row weights, entropy weighting (gamma 1), all three, and "
          "normalized by the mean factor vs fp32 reference, worst: "
          + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()) + "; options off bitwise unchanged")


def test_linear_ce_sampled():
    """Sampled softmax: with every id a candidate, the loss and gradients are bitwise the full softmax's. Over
    sampled_candidates' subset (empty slots, rows without labels), alone and with weighted labels, row weights and
    gamma 1, the loss, both gradients and the entropy factors match the fp32 reference, and the weight's gradient is
    exactly zero off the candidates. Accumulate mode adds the candidates' rows into weight.grad: two half-weight passes
    are bitwise the autograd gradient."""
    torch.manual_seed(0)
    n, d, V, cap, S = 1500, 256, 50000, 15.0, 6
    h = (torch.randn(n, d, device="cuda") * 2).bfloat16().requires_grad_()
    w = (torch.randn(V, d, device="cuda") * 0.05).requires_grad_()
    t = torch.randint(0, V, (n, S), device="cuda")
    t[torch.rand(n, S, device="cuda") < 0.2] = -1  # empty slots
    t[:7] = -1  # rows with no label at all
    lw = torch.rand(n, S, device="cuda") * (t >= 0)
    lw = lw / lw.sum(1, keepdim=True).clamp(min=1e-9)  # soft targets: each row's weights sum to 1
    rw = torch.rand(n, device="cuda") * 2

    def run(**kw):
        loss = linear_softcap_ce(h, w, t, cap, chunk=512, **kw)
        return (loss, *torch.autograd.grad(loss, (h, w)))

    every = run(candidates=torch.arange(V, device="cuda"))
    assert all(torch.equal(a, b) for a, b in zip(every, run())), "every id a candidate must be the full softmax"
    cand = sampled_candidates(t.cpu(), V, 8192, step=7).cuda()
    off = torch.ones(V, dtype=torch.bool, device="cuda")
    off[cand] = False
    h32, w32 = h.detach().float().requires_grad_(), w.detach().bfloat16().float().requires_grad_()
    with torch.no_grad():
        lp = (cap * torch.tanh(h32 @ w32[cand].T / cap)).log_softmax(-1)
        ent = 1 - (lp.exp() * lp).sum(1)  # 1 + H, over the candidates
    worst = {}
    for kw in (dict(), dict(weights=lw, row_weights=rw, gamma=1.0)):
        factors = torch.empty(n, device="cuda")
        loss, gh, gw = run(candidates=cand, factor_out=factors, **kw)
        ref = reference(h32, w32, t, cap, candidates=cand, **kw)
        rh, rgw = torch.autograd.grad(ref, (h32, w32))
        errs = dict(loss=abs(loss.item() - ref.item()) / ref.item(), dh=rel(gh, rh), dw=rel(gw, rgw),
                    factor=rel(factors, ent ** kw.get("gamma", 0.0)))
        assert all(e < 1e-2 for e in errs.values()) and gw[off].abs().max() == 0, (kw.keys(), errs)
        worst = {k: max(v, worst.get(k, 0.0)) for k, v in errs.items()}
    for _ in range(2):
        (linear_softcap_ce(h, w, t, cap, chunk=512, candidates=cand, accumulate=True) * 0.5).backward()
    _, gh, gw = run(candidates=cand)
    assert torch.equal(h.grad, gh) and torch.equal(w.grad, gw), "accumulated gradients"
    h.grad = w.grad = None
    print(f"ok  sampled softmax: every id a candidate bitwise the full softmax; {len(cand)} of {V} candidates (alone, "
          "and with weighted labels, row weights and gamma 1) vs fp32 reference, worst: "
          + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()) + "; zero weight gradient off them; accumulates bitwise")


def test_sampled_candidates():
    """sampled_candidates: sorted and unique, every label in, exactly count ids while the labels leave the sweep its
    quarter (else the labels plus count // 4, rounded up to a multiple of 4096), the same set again for the same step,
    and every vocabulary id a candidate within ceil(vocab / (count // 4)) consecutive steps, from any step."""
    torch.manual_seed(0)
    V, count = 65536, 8192
    steps = -(-V // (count // 4))
    seen = torch.zeros(V, dtype=torch.bool)
    for step in range(1000, 1000 + steps):
        t = torch.randint(0, V, (2000, 3))  # ~4.6k distinct labels
        t[torch.rand(t.shape) < 0.2] = -1
        c = sampled_candidates(t, V, count, step)
        assert len(c) == count and torch.equal(c, c.unique()) and torch.isin(t[t >= 0], c).all(), step
        assert torch.equal(c, sampled_candidates(t, V, count, step))
        seen[c] = True
    assert seen.all()
    t = torch.randint(0, V, (16384,))  # ~14k distinct labels: more than count - count // 4
    c = sampled_candidates(t, V, count, 0)
    assert len(c) == -(-(len(t.unique()) + count // 4) // 4096) * 4096 and torch.isin(t, c).all()
    assert torch.equal(c, c.unique())
    print(f"ok  sampled_candidates: sorted, every label in, {count} ids ({len(c)} for 16k random labels), the same "
          f"for the same step, all {V} ids covered within {steps} steps")


def test_linear_ce_fp8():
    """FP8 head against the bf16 path (the same call without fp8), on rows whose target logit is raised by U(0, 14)
    (so its probability runs from ~0 to ~1): loss within 1e-3, dh and dw within 7% (e5m2's two mantissa bits: 4-6%),
    alone and with weighted labels, row weights and gamma 1 (which the static dlogits bound covers, so nothing
    saturates). A weight quantized once and passed in gives the same bits as quantizing in the call, and accumulate
    mode adds the fp32 weight gradient."""
    from kernels.fp8 import _quantize_weight
    torch.manual_seed(0)
    n, d, V, cap, S = 4096, 768, 65536, 15.0, 2
    w = (torch.randn(V, d, device="cuda") * 0.05).requires_grad_()
    t = torch.randint(0, V, (n, S), device="cuda")
    t[:, 1][torch.rand(n, device="cuda") < 0.5] = -1  # empty slots
    up = w.detach()[t[:, 0]]
    up = up / up.pow(2).sum(1, keepdim=True)  # adds 1 to the target's logit
    h = (torch.randn(n, d, device="cuda") * 2 + torch.rand(n, 1, device="cuda") * 14 * up).bfloat16().requires_grad_()
    lw = torch.rand(n, S, device="cuda") * (t >= 0)
    lw = lw / lw.sum(1, keepdim=True)
    rw = torch.rand(n, device="cuda") * 2

    def run(**kw):
        loss = linear_softcap_ce(h, w, t, cap, chunk=1024, **kw)
        return (loss, *torch.autograd.grad(loss, (h, w)))

    worst = {}
    for kw in (dict(), dict(weights=lw, row_weights=rw, gamma=1.0)):
        (loss8, gh8, gw8), (loss, gh, gw) = run(fp8=True, **kw), run(**kw)
        errs = dict(loss=abs(loss8.item() - loss.item()) / loss.item(), dh=rel(gh8, gh), dw=rel(gw8, gw))
        assert errs["loss"] < 1e-3 and errs["dh"] < 7e-2 and errs["dw"] < 7e-2 and gw8.dtype == torch.float32, errs
        worst = {k: max(v, worst.get(k, 0.0)) for k, v in errs.items()}
    cached = run(fp8=True, fp8_weight=_quantize_weight(w.detach()))
    assert all(torch.equal(a, b) for a, b in zip(cached, run(fp8=True))), "cached weight quantization"
    linear_softcap_ce(h, w, t, cap, chunk=1024, fp8=True, accumulate=True).backward()
    assert torch.equal(w.grad, cached[2]) and w.grad.dtype == torch.float32, "FP8 head in accumulate mode"
    h.grad = w.grad = None
    print("ok  FP8 head (e4m3 h and weight, e5m2 dlogits, fp32 weight gradient) vs the bf16 path, alone and with "
          "weighted labels, row weights and gamma 1, worst: " + ", ".join(f"{k} {v:.1e}" for k, v in worst.items())
          + "; cached weight bitwise; accumulates")


def test_copy_pointer():
    """K9, CPLM's copy pointer, against the fp32 reference on segments of 1 to 2,000 tokens (N not a multiple of the
    64-row tile), many repeated tokens and rows without a target: p_copy and a_sink, and the gradients of q, k and the
    sink (through its score) for a random loss on both, under autocast. A loss on one segment's rows sends exactly zero
    gradient into the others."""
    from kernels.copy import copy_pointer, reference as pointer_reference
    torch.manual_seed(0)
    lengths, D = [1, 700, 64, 2000, 3, 1333, 900], 128
    n = sum(lengths)
    cu = torch.tensor([0] + lengths, device="cuda").cumsum(0).int()
    q, k = (torch.nn.functional.rms_norm(torch.randn(n, D, device="cuda"), (D,)) * g for g in (1.5, 1.0))
    q, k = q.bfloat16().requires_grad_(), k.bfloat16().requires_grad_()
    sink = (torch.randn(D, device="cuda") * D ** -0.5).requires_grad_()
    tok = torch.randint(0, 50, (n,), device="cuda")  # 50 ids: every target has earlier copies, or none (50-59)
    tgt = torch.randint(0, 60, (n,), device="cuda")
    tgt[::7] = -1
    gp, ga = torch.randn(n, device="cuda"), torch.randn(n, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):  # as the model runs it
        p, a = copy_pointer(q, k, sink, tok, tgt, cu)
    got = torch.autograd.grad((p * gp + a * ga).sum(), (q, k, sink), retain_graph=True)
    q32, k32, s32 = (x.detach().float().requires_grad_() for x in (q, k, sink))
    rp, ra = pointer_reference(q32, k32, s32, tok, tgt, cu)
    want = torch.autograd.grad((rp * gp + ra * ga).sum(), (q32, k32, s32))
    errs = dict(p_copy=rel(p, rp), a_sink=rel(a, ra), dq=rel(got[0], want[0]), dk=rel(got[1], want[1]),
                dsink=rel(got[2], want[2]))
    assert errs["p_copy"] < 1e-4 and errs["a_sink"] < 1e-4 and max(errs.values()) < 1e-2, errs
    assert (a[cu[:-1].long()] == 1).all() and (p[cu[:-1].long()] == 0).all(), "a document's first row: all sink"
    inside = torch.zeros(n, dtype=torch.bool, device="cuda")
    inside[cu[3]:cu[4]] = True
    gq, gk = torch.autograd.grad(((p + a) * inside).sum(), (q, k))
    assert gq[~inside].abs().max() == 0 and gk[~inside].abs().max() == 0 and gk[inside].abs().max() > 0
    print("ok  copy pointer (K9) vs fp32 reference, 7 segments of 1-2000 tokens: " + ", ".join(
        f"{k} {v:.1e}" for k, v in errs.items()) + "; no gradient across segments")


def test_linear_ce_copy():
    """CPLM in K1 against the fp32 reference (slot 0 by kernels.reference.copy_mix, the other slots over the real
    vocabulary) with <copy>'s mass alpha from ~0 to ~0.9: plain next tokens; distillation's slots (slot 0, teacher
    samples, the prefix token, with empty slots and rows without labels) with row weights and gamma 1, normalized; and
    a sampled softmax holding <copy>. Loss, dh, dw and the pointer's gradients (d p_copy, d a_sink). The mixture off
    (copy without the pointer: bags, the Dyck phase), every label over the real vocabulary, mean and weighted. With
    every slot 0 empty or the mixture off, <copy>'s row gets exactly zero gradient: nothing pushes the gate shut. The
    FP8 head with the mixture:
    loss, dh and dw against the bf16 path, the pointer's gradients against the reference on its e4m3 operands. And
    copy_mix sums to 1 over the real vocabulary for any pointer distribution."""
    from chrysalis.model import COPY
    from kernels.fp8 import E4M3, _quantize_weight, cast as fp8_cast, scale as fp8_scale
    from kernels.reference import copy_mix
    torch.manual_seed(0)
    n, d, V, cap, S = 1024, 256, 50000, 15.0, 6
    u = torch.nn.functional.normalize(torch.randn(d, device="cuda"), dim=0)
    w = (torch.randn(V, d, device="cuda") * 0.05).requires_grad_()
    with torch.no_grad():
        w[COPY] = u  # <copy>'s logit: the raise below, from 0 to 14 (alpha ~0 to ~0.9)
    h = (torch.randn(n, d, device="cuda") * 2 + torch.rand(n, 1, device="cuda") * 14 * u).bfloat16().requires_grad_()
    t = torch.randint(0, V, (n, S), device="cuda")
    t[t == COPY] = COPY + 1  # never a label
    t[:, 1:][torch.rand(n, S - 1, device="cuda") < 0.2] = -1  # empty slots
    t[:5] = -1  # rows with no label at all
    lw = torch.rand(n, S, device="cuda") * (t >= 0)
    lw = lw / lw.sum(1, keepdim=True).clamp(min=1e-9)
    rw = torch.rand(n, device="cuda") * 2
    a_sink = torch.rand(n, device="cuda")
    p_copy = torch.rand(n, device="cuda") * (1 - a_sink) * (torch.rand(n, device="cuda") < 0.7)  # 30%: no earlier copy
    a_sink, p_copy = a_sink.requires_grad_(), p_copy.requires_grad_()

    def run(t, **kw):
        loss = linear_softcap_ce(h, w, t, cap, chunk=512, copy=COPY, p_copy=p_copy, a_sink=a_sink, **kw)
        return (loss, *torch.autograd.grad(loss, (h, w, p_copy, a_sink)))

    h32, w32 = h.detach().float().requires_grad_(), w.detach().bfloat16().float().requires_grad_()
    cand = sampled_candidates(torch.cat([t.flatten(), torch.tensor([COPY], device="cuda")]).cpu(), V, 8192, 7).cuda()
    worst = {}
    for tt, kw in ((t[:, 0], {}), (t, dict(weights=lw, row_weights=rw, gamma=1.0, gamma_norm=True)),
                   (t, dict(weights=lw, candidates=cand))):
        loss, gh, gw, gpc, gas = run(tt, **kw)
        ref = reference(h32, w32, tt, cap, copy=COPY, p_copy=p_copy, a_sink=a_sink, **kw)
        want = torch.autograd.grad(ref, (h32, w32, p_copy, a_sink))
        errs = dict(loss=abs(loss.item() - ref.item()) / ref.item(), dh=rel(gh, want[0]), dw=rel(gw, want[1]),
                    d_copy=rel(gpc, want[2]), d_sink=rel(gas, want[3]))
        assert all(e < 1e-2 for e in errs.values()), (kw.keys(), errs)
        worst = {k: max(v, worst.get(k, 0.0)) for k, v in errs.items()}
    off = torch.ones(V, dtype=torch.bool, device="cuda")
    off[cand] = False
    assert gw[off].abs().max() == 0, "the sampled softmax's weight gradient off the candidates"
    no0 = t.clone()
    no0[:, 0] = -1
    _, _, gw, gpc, gas = run(no0, weights=lw)
    assert gw[COPY].abs().max() == 0 and gpc.abs().max() == 0 and gas.abs().max() == 0, "the other slots push <copy>"
    off_worst = {}
    for kw in (dict(), dict(weights=lw)):  # the mixture off
        loss = linear_softcap_ce(h, w, t, cap, chunk=512, copy=COPY, **kw)
        gh, gw = torch.autograd.grad(loss, (h, w))
        ref = reference(h32, w32, t, cap, copy=COPY, **kw)
        want = torch.autograd.grad(ref, (h32, w32))
        errs = dict(loss=abs(loss.item() - ref.item()) / ref.item(), dh=rel(gh, want[0]), dw=rel(gw, want[1]))
        assert all(e < 1e-2 for e in errs.values()) and gw[COPY].abs().max() == 0, (kw.keys(), errs)
        off_worst = {k: max(v, off_worst.get(k, 0.0)) for k, v in errs.items()}
    t2 = t[:, :2].contiguous()  # the FP8 head (N and chunk multiples of 16)
    (l8, gh8, gw8, gpc8, gas8), (l16, gh16, gw16) = run(t2, fp8=True), run(t2)[:3]
    # the pointer's gradients scale with alpha = e^(z_copy - lse), which e4m3 moves by ~10%: against the reference on
    # FP8's own operands (to ~1%: the bf16 logits round z_copy, up to 14 here, by up to 0.03)
    s8 = fp8_scale(h.detach(), E4M3)
    w8, _, w_inv = _quantize_weight(w.detach())
    ref = reference(fp8_cast(h.detach(), s8, E4M3).float() * s8.reciprocal(), w8.float() * w_inv, t2, cap, copy=COPY,
                    p_copy=p_copy, a_sink=a_sink)
    want = torch.autograd.grad(ref, (p_copy, a_sink))
    fp8 = dict(loss=abs(l8.item() - l16.item()) / l16.item(), dh=rel(gh8, gh16), dw=rel(gw8, gw16),
               d_copy=rel(gpc8, want[0]), d_sink=rel(gas8, want[1]))
    assert fp8["loss"] < 1e-3 and max(fp8["dh"], fp8["dw"]) < 7e-2 and max(fp8["d_copy"], fp8["d_sink"]) < 2e-2, fp8
    p_lm = torch.softmax(torch.randn(4, 100, device="cuda") * 3, -1)
    pc = torch.softmax(torch.randn(4, 100, device="cuda"), -1) * (torch.arange(100, device="cuda") != 7)
    asink = torch.rand(4, 1, device="cuda")
    mix = copy_mix(p_lm, p_lm[:, 7:8], pc / pc.sum(1, keepdim=True) * (1 - asink), asink)
    assert torch.allclose(mix.sum(1) - mix[:, 7], torch.ones(4, device="cuda"), atol=1e-5)
    print("ok  copy-pointer mixture in K1 vs fp32 reference (plain; KD and prefix slots with row weights and gamma 1, "
          "normalized; sampled), worst: " + ", ".join(f"{k} {v:.1e}" for k, v in worst.items())
          + "; the mixture off: " + ", ".join(f"{k} {v:.1e}" for k, v in off_worst.items())
          + "; <copy> untouched but by the mixture; FP8 (pointer gradients vs its e4m3 operands): "
          + ", ".join(f"{k} {v:.1e}" for k, v in fp8.items())
          + "; the mixture sums to 1")


def bench_copy(n=16384, d=768, V=65536, cap=15.0, rounds=5):
    """CPLM's cost per micro-batch at rung B: K9 forward+backward over 4 rows of one 4,096-token document each (its
    worst case) and over ~400-token documents, and K1 (accumulate mode) with the mixture against without; best of
    interleaved rounds (the GPU is shared)."""
    from chrysalis.model import COPY
    from kernels.copy import copy_pointer
    q, k = (torch.randn(n, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(2))
    sink = torch.randn(128, device="cuda", requires_grad=True)
    tok, tgt = torch.randint(0, 2000, (n,), device="cuda"), torch.randint(0, 2000, (n,), device="cuda")
    long_docs = torch.arange(0, n + 1, 4096, device="cuda").int()
    short_docs = torch.cat([torch.arange(0, n, 4096), torch.randint(1, n, (40,)), torch.tensor([n])]).unique().int().cuda()
    h = torch.randn(n, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(V, d, device="cuda", requires_grad=True)
    t = torch.randint(0, V, (n,), device="cuda")
    pc, asink = torch.rand(n, device="cuda", requires_grad=True), torch.rand(n, device="cuda")

    def pointer(cu):
        return lambda: torch.autograd.grad(torch.cat(copy_pointer(q, k, sink, tok, tgt, cu)).sum(), (q, k, sink))

    runs = {"K9, 4 x 4096-token documents": pointer(long_docs),
            f"K9, {len(short_docs) - 1} documents": pointer(short_docs),
            "K1 without the mixture": lambda: linear_softcap_ce(h, w, t, cap, accumulate=True).backward(),
            "K1 with the mixture": lambda: linear_softcap_ce(h, w, t, cap, accumulate=True, copy=COPY, p_copy=pc,
                                                             a_sink=asink).backward()}
    best = {}
    for _ in range(rounds):
        for name, fn in runs.items():
            best[name] = min(best.get(name, 1e9), 1e3 * timed(fn, iters=10, warmup=2))
    for name, ms in best.items():
        print(f"    {name:<30} {ms:6.2f} ms fwd+bwd")


def bench_head(n=16384, d=768, V=65536, P=8192, cap=15.0):
    """K1 forward+backward (accumulate mode, as training runs it) over the full vocabulary in bf16 and in FP8 (the
    weight quantized beforehand, as once per optimizer step), and over P sampled candidates; the FP8 weight
    quantization, and sampled_candidates' host time for Zipfian labels (~3k distinct)."""
    import time
    from kernels.fp8 import _quantize_weight
    h = torch.randn(n, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(V, d, device="cuda", requires_grad=True)
    t = torch.multinomial(torch.arange(1.0, V + 1) ** -1.2, n, replacement=True)
    host = []
    for step in range(5):
        start = time.perf_counter()
        cand = sampled_candidates(t, V, P, step)
        host.append(time.perf_counter() - start)
    t, cand = t.cuda(), cand.cuda()
    w8 = _quantize_weight(w.detach())
    for name, kw in (("full softmax", {}), ("full softmax, FP8", dict(fp8=True, fp8_weight=w8)),
                     (f"{len(cand)} candidates", dict(candidates=cand))):
        ms = 1e3 * timed(lambda: linear_softcap_ce(h, w, t, cap, accumulate=True, **kw).backward(), iters=10, warmup=3)
        print(f"    {name:<18} n={n} d={d} V={V}: {ms:6.2f} ms fwd+bwd")
    ms = 1e3 * timed(lambda: _quantize_weight(w.detach()))
    print(f"    FP8 weight quantization (once per optimizer step): {ms:.2f} ms")
    print(f"    sampled_candidates on the host ({len(t.unique())} distinct labels): {1e3 * min(host):.1f} ms")


def bench_linear_ce(n=16384, d=1024, V=65536, cap=15.0):
    h = torch.randn(n, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(V, d, device="cuda", requires_grad=True)
    t = torch.randint(0, V, (n,), device="cuda")

    def unfused():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = torch.nn.functional.linear(h, w).float()
            loss = torch.nn.functional.cross_entropy(cap * torch.tanh(z / cap), t)
        torch.autograd.grad(loss, (h, w))

    def fused():
        torch.autograd.grad(linear_softcap_ce(h, w, t, cap), (h, w))

    for name, fn in (("unfused", unfused), ("K1 fused", fused)):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        try:
            ms = 1e3 * timed(fn, iters=5, warmup=2)
            peak = (torch.cuda.max_memory_allocated() - base) / 1e9
            print(f"    {name:<9} n={n} d={d}: {ms:6.1f} ms fwd+bwd, {peak:5.1f} GB extra peak memory")
        except torch.OutOfMemoryError:
            print(f"    {name:<9} n={n} d={d}: out of memory")


def test_grouped_gemm():
    """K6 grouped GEMM: forward, dX and dW against per-expert fp32 matmuls, with uneven and empty experts."""
    torch.manual_seed(0)
    E, K, N = 8, 512, 352
    counts = torch.tensor([700, 0, 129, 1, 1500, 64, 333, 900], device="cuda")
    M = int(counts.sum())
    offs = torch.nn.functional.pad(counts.cumsum(0), (1, 0)).to(torch.int32)
    tiles = tile_map(counts, M)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = (torch.randn(E, N, K, device="cuda") / K**0.5).requires_grad_()
    gy = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
    w.grad = torch.zeros_like(w)
    for _ in range(2):  # the weight gradient accumulates in place across backward passes (micro-batches)
        y = grouped_linear(x, w, offs, tiles, gacc=w.grad)
        y.backward(gy)
    gx, gw = x.grad / 2, w.grad / 2
    x.grad, w.grad, gw_inplace = None, None, w.grad
    for _ in range(2):  # returned instead: autograd adds it up, bitwise the same
        grouped_linear(x, w, offs, tiles).backward(gy)
    assert torch.equal(w.grad, gw_inplace)
    x32, w32 = x.detach().float().requires_grad_(), w.detach().bfloat16().float().requires_grad_()
    ref = gmm_reference(x32, w32, offs)
    rx, rw = torch.autograd.grad(ref, (x32, w32), gy.float())
    errs = dict(y=rel(y, ref), dx=rel(gx, rx), dw=rel(gw, rw))
    assert all(e < 1e-2 for e in errs.values()), errs
    assert gw.dtype == torch.float32 and gw[1].abs().max() == 0  # the empty expert gets no gradient
    print("ok  MoE grouped matmul vs per-expert fp32 matmuls (uneven + empty experts, gradient accumulated twice): "
          + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))


def test_grouped_gemm_rows():
    """K6 reading token rows by index (x_rows) and writing token-major (y_rows), as the MoE runs it: output and both
    gradients bitwise equal to permuting copies around the plain matmul, and the output matches fp32."""
    torch.manual_seed(0)
    T, k, E, K, N = 1500, 3, 8, 512, 352
    e = torch.randint(0, E, (T * k,), device="cuda")
    e[e == 1] = 2  # an empty expert
    order = torch.argsort(e, stable=True)
    inv = torch.empty_like(order).scatter_(0, order, torch.arange(T * k, device="cuda"))
    counts = torch.bincount(e, minlength=E)
    offs = torch.nn.functional.pad(counts.cumsum(0), (1, 0)).to(torch.int32)
    tiles = tile_map(counts, T * k)
    x = torch.randn(T, K, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = (torch.randn(E, N, K, device="cuda") / K**0.5).requires_grad_()
    gy = torch.randn(T * k, N, device="cuda", dtype=torch.bfloat16)
    y = grouped_linear(x, w, offs, tiles, x_rows=(order // k).int(), inv=inv, y_rows=order.int())
    gx, gw = torch.autograd.grad(y, (x, w), gy)
    xs = x.unsqueeze(1).expand(T, k, K).reshape(T * k, K)[order]  # copies: autograd scatters them back
    want = grouped_linear(xs, w, offs, tiles)[inv]
    wx, ww = torch.autograd.grad(want, (x, w), gy)
    assert torch.equal(y, want) and torch.equal(gx, wx) and torch.equal(gw, ww)
    ref = gmm_reference(xs.detach().float(), w.detach().bfloat16().float(), offs)[inv]
    assert rel(y, ref) < 1e-2 and gw[1].abs().max() == 0
    print(f"ok  MoE grouped matmul on token rows by index, token-major out: bitwise equal to permuted copies; "
          f"vs fp32 {rel(y, ref):.1e}")


def test_gdn_configs():
    """FLA's Gated DeltaNet under kernels/gdn.py's launch configs (warps, pipeline stages, value block) on packed
    documents: output and every gradient bitwise equal to FLA's own configs, whichever config each kernel runs."""
    import triton
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from kernels import gdn
    torch.manual_seed(0)
    T, H, D = 4096, 2, 128
    cu = torch.tensor([0, 1000, 1001, 2900, 4096])
    q, k = (torch.nn.functional.normalize(torch.randn(1, T, H, D, device="cuda"), dim=-1).bfloat16().requires_grad_()
            for _ in range(2))
    v = torch.randn(1, T, H, D, device="cuda").bfloat16().requires_grad_()
    g = (-torch.rand(1, T, H, device="cuda") * 0.3).bfloat16().requires_grad_()
    beta = torch.rand(1, T, H, device="cuda").bfloat16().requires_grad_()
    do = torch.randn_like(v)
    runs = []
    try:  # FLA's first choices, then configs from WIDE (those this GPU's shared memory can't hold are skipped)
        for configs in ([gdn.FLA_CONFIGS[0][:1], gdn.FLA_CONFIGS[1][:1]],
                        *([[triton.Config({"BV": bv}, num_warps=w, num_stages=s)]] * 2
                          for bv, w, s in ((32, 4, 3), (32, 4, 2), (64, 2, 1), (32, 8, 1), (64, 4, 2)))):
            gdn.use(configs)
            try:
                o, _ = chunk_gated_delta_rule(q, k, v, g, beta, cu_seqlens=cu.cuda(), cu_seqlens_cpu=cu)
                runs.append([o, *torch.autograd.grad(o, (q, k, v, g, beta), do)])
            except Exception as ex:
                if type(ex).__name__ != "OutOfResources":
                    raise
    finally:
        gdn.use([gdn.WIDE, gdn.WIDE])
    assert len(runs) >= 3 and all(torch.equal(a, b) for run in runs[1:] for a, b in zip(runs[0], run)), len(runs)
    print(f"ok  Gated DeltaNet under {len(runs) - 1} other launch configs: output and all gradients bitwise equal to FLA's")


def config_bits(tuner, call):
    """(configs whose output is bitwise the tuner's own choice's, configs that differ, configs this GPU can't run) for
    a Triton autotuner: call() run with each of its configs alone. Restores the autotuner."""
    configs, cache = tuner.configs, dict(tuner.cache)
    ref, same, differ, fail = call(), [], [], []
    try:
        for c in configs:
            tuner.configs, tuner.cache = [c], {}
            try:
                (same if torch.equal(call(), ref) else differ).append(c)
            except Exception as ex:
                if type(ex).__name__ != "OutOfResources":
                    raise
                fail.append(c)
    finally:
        tuner.configs, tuner.cache = configs, cache
    return same, differ, fail


def test_autotune_bits():
    """Every autotuned kernel of the training forward computes the same bits whichever config its autotuning picks, so
    a session that times them afresh (a resume on a new box or after a cache was pruned, on a busy GPU) computes the
    forward the uninterrupted run did: FLA's kernels for the Gated DeltaNet layer (short convolution, cumsum, the
    recurrent state, the WY representation, the KKT solve, the output, which kernels/gdn.py runs at one config: its
    other configs round differently) at Chrysalis 6's 6 heads over 16,384 packed tokens, and K6's grouped GEMM over 128
    experts (bf16 at the narrow model's 384 x 384, its rows gathered and scattered; MXFP8 at 768 x 768) and its weight
    gradient."""
    import torch.nn.functional as F
    from triton.runtime.autotuner import Autotuner
    from fla.modules import ShortConvolution
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from kernels import gdn  # noqa: F401  (the configs training runs FLA's kernels with)
    from kernels import grouped_gemm as gg
    torch.manual_seed(0)
    T, H, D = 16384, 6, 128
    cu = torch.tensor([0, 1000, 1001, 2900, 4096, 7000, 7100, 12000, T])
    conv = ShortConvolution(3 * H * D, kernel_size=4, activation="silu").cuda()
    u = torch.randn(1, T, 3 * H * D, device="cuda").bfloat16()
    graw, braw = torch.randn(T, H, device="cuda"), torch.randn(T, H, device="cuda")

    def gdn_forward():  # as chrysalis.model.LinearAttention calls FLA
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            qkv, _ = conv(u, cu_seqlens=cu.cuda(), cu_seqlens_cpu=cu)
            q, k, v = qkv.view(1, T, 3, H, D).unbind(2)
            q, k = (F.normalize(t.float(), dim=-1).bfloat16() for t in (q, k))
            g = (-F.softplus(graw) * 0.5)[None].bfloat16()
            beta = torch.sigmoid(braw)[None].bfloat16()
            o, _ = chunk_gated_delta_rule(q, k, v.bfloat16(), g, beta, cu_seqlens=cu.cuda(), cu_seqlens_cpu=cu)
            return torch.cat([qkv.flatten(), o.flatten()])

    tuners = {}
    for name, mod in list(sys.modules.items()):  # FLA's autotuners; those the layer's forward tunes are tested
        for obj in vars(mod).values() if name.startswith("fla.") else ():
            while obj is not None and not isinstance(obj, Autotuner):
                obj = getattr(obj, "fn", None)
            if obj is not None:
                tuners[id(obj)] = obj
                obj.cache = {}
    gdn_forward()
    report = []
    for t in tuners.values():
        if t.cache:
            same, differ, fail = config_bits(t, gdn_forward)
            assert not differ and same, (t.base_fn.__name__, differ)
            report.append(f"{t.base_fn.__name__} {len(same)}")
    E, n, k = 128, 16384, 3
    e = torch.randint(0, E, (n * k,), device="cuda")
    order = torch.argsort(e, stable=True)
    counts = torch.bincount(e, minlength=E)
    offs, tiles = F.pad(counts.cumsum(0), (1, 0)).to(torch.int32), gg.tile_map(counts, n * k)
    x_rows, y_rows = (order // k).int(), order.int()
    calls = {}
    for d in (384, 768):
        x, w = torch.randn(n, d, device="cuda").bfloat16(), torch.randn(E, d, d, device="cuda") * 0.05
        if d == 384:
            calls["K6 bf16 gathered"] = lambda x=x, w=w.bfloat16(): gg._gmm(x, w, offs, tiles, True, a_rows=x_rows)
            h = torch.randn(n * k, d, device="cuda").bfloat16()
            calls["K6 bf16 scattered"] = lambda h=h, w=w.bfloat16(): gg._gmm(h, w, offs, tiles, True, c_rows=y_rows)
            xg = torch.randn(n * k, d, device="cuda").bfloat16()
            calls["K6 weight gradient"] = lambda h=h, xg=xg: gg._wgrad(h, xg, offs, E)
        else:
            x8, xs, _, _ = gg.mx_cast(x, rowwise=True)
            w8, ws, _, _ = gg.quantize_weight_mx(w)
            calls["K6 MXFP8"] = lambda: gg._gmm(x8, w8, offs, tiles, True, scales=(xs, ws), a_rows=x_rows, mx=True)
    for name, call in calls.items():
        same, differ, fail = config_bits(gg._wgrad_kernel if "gradient" in name else gg._gmm_kernel, call)
        assert not differ and same, (name, differ)
        report.append(f"{name} {len(same)}")
    print("ok  every autotuned kernel of the forward, bitwise the same under each config it can pick (configs run): "
          + ", ".join(report))


def test_grouped_gemm_fp8():
    """FP8 expert matmuls (e4m3, tensorwise): forward, dX and accumulated dW against fp32, within FP8 precision."""
    torch.manual_seed(0)
    E, K, N = 8, 512, 352
    counts = torch.tensor([700, 0, 129, 1, 1500, 64, 333, 900], device="cuda")
    M = int(counts.sum())
    offs = torch.nn.functional.pad(counts.cumsum(0), (1, 0)).to(torch.int32)
    tiles = tile_map(counts, M)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = (torch.randn(E, N, K, device="cuda") / K**0.5).requires_grad_()
    gy = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
    w8, w8t, amax = quantize_weight(w)
    w.grad = torch.zeros_like(w)
    for _ in range(2):  # the weight gradient accumulates in place
        y = grouped_linear_fp8(x, w, w8, w8t, amax, offs, tiles, gacc=w.grad)
        y.backward(gy)
    gx_fused, gw_fused = x.grad.clone(), w.grad.clone()
    x.grad, w.grad = None, None
    for _ in range(2):  # returned instead: autograd adds it up, bitwise the same
        grouped_linear_fp8(x, w, w8, w8t, amax, offs, tiles).backward(gy)
    assert torch.equal(x.grad, gx_fused) and torch.equal(w.grad, gw_fused)
    x32, w32 = x.detach().float().requires_grad_(), w.detach().float().requires_grad_()
    ref = gmm_reference(x32, w32, offs)
    rx, rw = torch.autograd.grad(ref, (x32, w32), gy.float())
    errs = dict(y=rel(y, ref), dx=rel(x.grad / 2, rx), dw=rel(w.grad / 2, rw))
    assert all(e < 6e-2 for e in errs.values()), errs
    assert w.grad[1].abs().max() == 0
    print("ok  FP8 MoE grouped matmul vs fp32 (e4m3 precision, gradient accumulated twice): "
          + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))


def mx_dequantize(q, s, dim=-1):
    """fp32 values of kernels/reference.mx_quantize's output."""
    blocks = q.float().movedim(dim, -1).unflatten(-1, (-1, 32))
    return (blocks * torch.exp2(s.float() - 127).movedim(dim, -1)[..., None]).flatten(-2).movedim(-1, dim)


def test_grouped_gemm_mx():
    """MXFP8 expert matmuls (e4m3, an e8m0 scale per 32): the casts bitwise equal to kernels/reference.mx_quantize; the
    forward, dX and dW equal to fp32 matmuls of the dequantized operands (dW's row blocks straddle experts) to output
    rounding; against the bf16 path within e4m3's precision (three mantissa bits: ~3.7% on Gaussian operands); the
    MoE's token-row gathers and token-major writes bitwise equal to permuted copies; dW accumulated in place bitwise
    equal to autograd's sum; the empty expert gets no gradient."""
    from kernels.grouped_gemm import grouped_linear_mx, mx_cast, mx_quantize, quantize_weight_mx
    torch.manual_seed(0)
    T, k, E, K, N = 1500, 3, 8, 512, 352
    x = (torch.randn(T, K, device="cuda") * torch.logspace(-4, 4, K, device="cuda")).bfloat16()
    x[7, 64:96] = 0  # an all-zero block
    rows = torch.randperm(T, device="cuda")[:1111].int()  # 1111 rows: the last row block is partial
    q, s, qt, st = mx_cast(x, rows, rowwise=True, colwise=True)
    rq, rs = mx_quantize(x[rows.long()])
    cq, cs = mx_quantize(torch.nn.functional.pad(x[rows.long()], (0, 0, 0, 1120 - 1111)), dim=0)
    assert torch.equal(q.view(torch.uint8), rq.view(torch.uint8)) and torch.equal(s, rs)
    assert torch.equal(qt.view(torch.uint8), cq.t().contiguous().view(torch.uint8)) and torch.equal(st, cs.t())

    e = torch.randint(0, E, (T * k,), device="cuda")
    e[e == 1] = 2  # an empty expert
    order = torch.argsort(e, stable=True)
    inv = torch.empty_like(order).scatter_(0, order, torch.arange(T * k, device="cuda"))
    counts = torch.bincount(e, minlength=E)
    offs = torch.nn.functional.pad(counts.cumsum(0), (1, 0)).to(torch.int32)
    tiles = tile_map(counts, T * k)
    x = torch.randn(T, K, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = (torch.randn(E, N, K, device="cuda") / K**0.5).requires_grad_()
    gy = torch.randn(T * k, N, device="cuda", dtype=torch.bfloat16)
    wq = quantize_weight_mx(w.detach())
    xs = x.unsqueeze(1).expand(T, k, K).reshape(T * k, K)[order]  # copies: autograd scatters them back
    y = grouped_linear_mx(xs, w, wq, offs, tiles)
    gx, gw = torch.autograd.grad(y, (xs, w), gy)

    deq = lambda t, dim=-1: mx_dequantize(*mx_quantize(t, dim), dim)  # noqa: E731
    pad = lambda t: torch.nn.functional.pad(t, (0, 0, 0, -t.shape[0] % 32))  # noqa: E731
    gyc, xsc = deq(pad(gy), 0), deq(pad(xs.detach()), 0)  # scales along the rows, in blocks of 32 from row 0
    want = dict(y=gmm_reference(deq(xs.detach()), deq(w.detach()), offs),
                dx=gmm_reference(deq(gy), deq(w.detach(), 1).transpose(1, 2), offs),
                dw=torch.stack([gyc[a:b].T @ xsc[a:b] for a, b in zip(offs[:-1], offs[1:])]))
    exact = {name: rel(got, want[name]) for name, got in (("y", y), ("dx", gx), ("dw", gw))}
    assert exact["y"] < 4e-3 and exact["dx"] < 4e-3 and exact["dw"] < 1e-5, exact  # bf16 outputs; dW in fp32

    y16 = grouped_linear(xs, w, offs, tiles)
    want16 = dict(zip(("y", "dx", "dw"), (y16, *torch.autograd.grad(y16, (xs, w), gy))))
    errs = {name: rel(got, want16[name]) for name, got in (("y", y), ("dx", gx), ("dw", gw))}
    assert all(v < 5e-2 for v in errs.values()), errs

    yr = grouped_linear_mx(x, w, wq, offs, tiles, x_rows=(order // k).int(), inv=inv, y_rows=order.int())
    want_r = grouped_linear_mx(xs, w, wq, offs, tiles)[inv]
    assert torch.equal(yr, want_r)
    assert all(torch.equal(a, b) for a, b in zip(torch.autograd.grad(yr, (x, w), gy),
                                                 torch.autograd.grad(want_r, (x, w), gy)))
    w.grad = torch.zeros_like(w)
    for _ in range(2):  # the weight gradient accumulates in place across backward passes (micro-batches)
        grouped_linear_mx(xs, w, wq, offs, tiles, gacc=w.grad).backward(gy, inputs=[w])
    assert torch.equal(w.grad, gw + gw) and gw[1].abs().max() == 0
    print("ok  MXFP8 grouped matmul: casts bitwise; vs dequantized fp32 "
          + ", ".join(f"{k} {v:.1e}" for k, v in exact.items())
          + "; vs bf16 " + ", ".join(f"{k} {v:.1e}" for k, v in errs.items())
          + "; token rows by index bitwise; accumulates in place")


def test_fp8_linear():
    """kernels/fp8.py under torch.compile, as training runs it: bitwise the outputs and gradients of torchao's
    tensorwise Float8Linear, for an fp32 input under autocast (a norm's output), at three shapes, before and after
    an in-place weight update (an optimizer step: sync() refreshes the cached e4m3 weights); within FP8 precision
    of fp32."""
    import copy
    import torch.nn.functional as F
    from torchao.float8 import Float8LinearConfig
    from torchao.float8.float8_linear import Float8Linear
    from kernels import fp8
    torch.manual_seed(0)
    M = 4096
    for K, N in ((768, 2304), (768, 768), (2048, 768)):
        lin = torch.nn.Linear(K, N, bias=False, device="cuda")
        ref = Float8Linear.from_float(copy.deepcopy(lin), Float8LinearConfig.from_recipe_name("tensorwise"))
        new = fp8.Linear.from_linear(lin)
        g = torch.randn(K, device="cuda")
        x, gy = torch.randn(M, K, device="cuda") * 3, torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
        fns = [torch.compile(lambda x, m=m: m(F.rms_norm(x, (K,)) * (1 + g))) for m in (ref, new)]
        for step in range(2):
            if step:
                with torch.no_grad():
                    for mod in (ref, new):
                        mod.weight.mul_(0.5).add_(0.01)
            new.sync()
            got = []
            for mod, fn in zip((ref, new), fns):
                xi = x.clone().requires_grad_()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y = fn(xi)
                y.backward(gy)
                got.append((y.detach(), xi.grad, mod.weight.grad))
                mod.weight.grad = None
            for a, b in zip(*got):
                assert torch.equal(a, b), (K, N, step, rel(a, b), (a != b).float().mean().item())
        torch._dynamo.reset()
    x32, w32 = x.clone().requires_grad_(), new.weight.detach().clone().requires_grad_()
    want = F.rms_norm(x32, (K,)) * (1 + g) @ w32.T
    rx, rw = torch.autograd.grad(want, (x32, w32), gy.float())
    errs = dict(y=rel(got[1][0], want), dx=rel(got[1][1], rx), dw=rel(got[1][2], rw))
    assert all(e < 8e-2 for e in errs.values()), errs  # e5m2 gradients: ~6%
    print("ok  FP8 linear, compiled = torchao tensorwise Float8Linear bitwise (3 shapes, forward, dX, dW, after a "
          "weight update); vs fp32: " + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))


def test_tuned_gemms():
    """chrysalis.model.tune_gemms: TunableOp keeps only algorithms whose output matches cuBLAS's default, so every GEMM
    gives the same bits tuned or not: GatedNorm's rank-96 shapes (which it speeds up), the LM head's and the shared
    experts', and a batched Newton-Schulz product."""
    from chrysalis.model import tune_gemms
    torch.manual_seed(0)
    B = torch.bfloat16
    pairs = [(torch.randn(16384, 96, device="cuda", dtype=B), torch.randn(768, 96, device="cuda", dtype=B).T),
             (torch.randn(16384, 96, device="cuda", dtype=B), torch.randn(96, 768, device="cuda", dtype=B)),
             (torch.randn(16384, 768, device="cuda", dtype=B), torch.randn(96, 768, device="cuda", dtype=B).T),
             (torch.randn(4096, 65536, device="cuda", dtype=B) * 1e-3, torch.randn(65536, 768, device="cuda", dtype=B)),
             (torch.randn(16384, 768, device="cuda", dtype=B), torch.randn(512, 768, device="cuda", dtype=B).T),
             (torch.randn(64, 128, 768, device="cuda", dtype=B), torch.randn(64, 768, 128, device="cuda", dtype=B))]
    want = [a @ b for a, b in pairs]
    tune_gemms()
    got = [a @ b for a, b in pairs]  # tuned on first use
    again = [a @ b for a, b in pairs]
    torch.cuda.tunable.enable(False)
    for w, g, h in zip(want, got, again):
        assert torch.equal(w, g) and torch.equal(w, h), (w - g).abs().max().item()
    print(f"ok  tuned GEMMs bitwise equal to cuBLAS's default ({len(pairs)} shapes)")


def test_quantile_balance():
    """Quantile Balancing kernels vs the PyTorch top-k / k-th value version: same bias, including skewed routers."""
    torch.manual_seed(0)
    worst = 0.0
    for E, k in ((32, 3), (16, 3), (8, 2)):
        scores = torch.sqrt(torch.nn.functional.softplus(torch.randn(16384, E, device="cuda") * 2 + torch.arange(E, device="cuda") * 0.1))
        bias = torch.randn(E, device="cuda") * 0.1
        bias -= bias.mean()
        got, want = quantile_balance(scores, bias, k), balance_reference(scores, bias, k)
        worst = max(worst, (got - want).abs().max().item())
    assert worst < 1e-5, worst
    print(f"ok  Quantile Balancing kernels vs PyTorch reference (8-32 experts): max abs diff {worst:.1e}")


def test_depth_attn():
    """K7 fused AttnRes depth attention, one and two queries: outputs, log-sum-exp and every gradient (including
    through the log-sum-exp) against the fp32 PyTorch math; merge() must equal attending over one more source."""
    torch.manual_seed(0)
    for S, D, NQ in ((1, 512, 1), (4, 384, 2), (11, 640, 2), (3, 512, 1)):
        srcs = [(torch.randn(1000, D, device="cuda") * (1 + j)).requires_grad_() for j in range(S)]
        qs = (torch.randn(NQ, D, device="cuda") * 0.3).requires_grad_()
        dout, dlse = torch.randn(NQ, 1000, D, device="cuda"), torch.randn(NQ, 1000, device="cuda")
        loss = lambda o, l: (o * dout).sum() + (l * dlse).sum()
        out, lse = stacked(depth_attn(srcs, qs))
        got = torch.autograd.grad(loss(out, lse), [*srcs, qs])
        rout, rlse = depth_reference(srcs, qs)
        want = torch.autograd.grad(loss(rout, rlse), [*srcs, qs])
        errs = dict(out=rel(out, rout), lse=rel(lse, rlse), dsrc=max(rel(a, b) for a, b in zip(got[:-1], want[:-1])),
                    dq=rel(got[-1], want[-1]))
        assert all(e < 1e-4 for e in errs.values()), (S, D, NQ, errs)
    srcs16 = [s.detach().bfloat16().requires_grad_() for s in srcs]  # bf16 sources: same math on the rounded values
    out16, lse16 = stacked(depth_attn(srcs16, qs))
    got16 = torch.autograd.grad(loss(out16, lse16), srcs16)
    ref16 = [s.detach().float().requires_grad_() for s in srcs16]
    want16 = torch.autograd.grad(loss(*depth_reference(ref16, qs)), ref16)
    errs["bf16 out"] = rel(out16, depth_reference(ref16, qs)[0])
    errs["bf16 dsrc"] = max(rel(a, b) for a, b in zip(got16, want16))
    assert errs["bf16 out"] < 1e-5 and errs["bf16 dsrc"] < 1e-2 and got16[0].dtype == torch.bfloat16, errs
    partial = torch.randn(1000, D, device="cuda")
    merged = depth_merge(out[-1], lse[-1], partial, qs[-1])
    direct = depth_reference([*srcs, partial], qs[-1:])[0][0]
    errs["merge"] = rel(merged, direct)
    assert errs["merge"] < 1e-5, errs
    print("ok  fused Attention Residuals vs fp32 reference (1-11 sources, 1-2 queries, D up to 640; merge exact): "
          + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))


def test_depth_attn_chain():
    """Calls chained as Model.trunk chains them (each takes the previous call's passed-through sources and adds one):
    each source's gradient, summed in the kernel over every call that reads it, matches autograd summing the PyTorch
    math's. bf16 sources: the kernel rounds as autograd's bf16 adds do."""
    torch.manual_seed(0)
    N, D, calls = 1000, 384, 5
    base = [torch.randn(N, D, device="cuda") * (1 + j) for j in range(calls)]
    qs = [(torch.randn(2 if i < calls - 1 else 1, D, device="cuda") * 0.3) for i in range(calls)]
    douts = [(torch.randn(q.shape[0], N, D, device="cuda"), torch.randn(q.shape[0], N, device="cuda")) for q in qs]
    errs = {}
    for dt, tol in ((torch.float32, 1e-4), (torch.bfloat16, 1e-2)):
        grads = []
        for chained in (True, False):
            leaves = [b.to(dt).requires_grad_() for b in base]
            qleaves = [q.clone().requires_grad_() for q in qs]
            sources, loss = [], 0
            for i in range(calls):
                sources = sources + [leaves[i]] if i < calls - 1 else sources
                if chained:
                    out, lse, sources = depth_attn(sources, qleaves[i])
                    out, lse = torch.stack(out), torch.stack(lse)
                else:
                    out, lse = depth_reference(sources, qleaves[i])
                loss = loss + (out * douts[i][0]).sum() + (lse * douts[i][1]).sum()
            grads.append(torch.autograd.grad(loss, leaves[:-1] + qleaves))
        errs[f"{dt} dsrc"] = max(rel(a, b) for a, b in zip(grads[0][:calls - 1], grads[1][:calls - 1]))
        errs[f"{dt} dq"] = max(rel(a, b) for a, b in zip(grads[0][calls - 1:], grads[1][calls - 1:]))
        assert errs[f"{dt} dsrc"] < tol and errs[f"{dt} dq"] < tol and grads[0][0].dtype == dt, errs
    print("ok  chained Attention Residuals (5 calls, gradients summed in the kernel) vs autograd over the reference: "
          + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))


def test_dar_kernels():
    """Dual Attention Residuals' kernels (kernels/depth_attn.py) against the fp32 PyTorch math (kernels/reference.py),
    every output and gradient: dar_attn for one and two query pairs over 1-12 sources, D up to 768 (384 among them:
    Chrysalis 6 before its width growth); dar_layer, with the mixer's read fused in; dar_read2 (the mixer's write, the
    merge, the MLP's read and the keep) and dar_write (the layer's output pair) at D 384 and 768, in fp32 and as the
    block runs them (bf16); then bf16 sources (the math on the rounded values)."""
    from kernels.depth_attn import dar_attn, dar_layer, dar_read2, dar_write
    from kernels import reference as ref
    torch.manual_seed(0)
    N, errs = 1001, {}  # (no multiple of the rows a program step takes)
    rnd = lambda *shape, s=1.0: (torch.randn(*shape, device="cuda") * s).requires_grad_()  # noqa: E731
    grad = lambda outs, ws, leaves: torch.autograd.grad(sum((o * w).sum() for o, w in zip(outs, ws)), leaves)  # noqa: E731
    for S, D, NQ in ((1, 512, 1), (4, 384, 2), (12, 384, 2), (12, 768, 2), (3, 640, 1)):
        srcs = [rnd(N, 2, D, s=1.0 + j) for j in range(S)]
        qs = rnd(NQ, 2, D, s=0.3)
        out, lse, _ = dar_attn(srcs, qs)
        ro, rl = ref.dar_attn(srcs, qs)
        ws = [torch.randn_like(t) for t in (*out, *lse)]
        got, want = grad([*out, *lse], ws, [*srcs, qs]), grad([*ro, *rl], ws, [*srcs, qs])
        e = [rel(a, b) for a, b in zip((*out, *lse), (*ro, *rl))] + [rel(a, b) for a, b in zip(got, want)]
        errs["dar_attn"] = max(errs.get("dar_attn", 0), *e)
        if NQ == 2:  # the same sources through dar_layer: the mixer's read on the first pair
            w, bias, scale = rnd(4, 2 * D, s=0.05), rnd(4, s=0.5), rnd(2, s=0.5)
            x, beta, o1, l1, _ = dar_layer(srcs, qs, w, bias, scale, torch.float32)
            r = ref.dar_layer(srcs, qs, w, bias, scale, torch.float32)
            ws = [torch.randn_like(t) for t in r]
            leaves = [*srcs, qs, w, bias, scale]
            got, want = grad([x, beta, o1, l1], ws, leaves), grad(r, ws, leaves)
            e = [rel(a, b) for a, b in zip((x, beta, o1, l1), r)] + [rel(a, b) for a, b in zip(got, want)]
            errs["dar_layer"] = max(errs.get("dar_layer", 0), *e)
    for D, dt, engram in ((768, torch.float32, True), (384, torch.float32, True), (768, torch.bfloat16, False),
                          (384, torch.bfloat16, True)):  # dar_read2: the mixer's output and Engram's in fp32 and as
        # the block makes them (bf16), at Chrysalis 6's widths
        out, lse, q = rnd(N, 2, D), rnd(N, 2, s=2.0), rnd(2, D, s=0.3)
        u, y = (torch.randn(N, D, device="cuda").to(dt).requires_grad_() for _ in range(2))
        beta = (torch.rand(N, 2, device="cuda") * 2).requires_grad_()
        w, bias, scale, kw = rnd(4, 2 * D, s=0.05), rnd(4, s=0.5), rnd(2, s=0.5), rnd(2 * D, s=0.05)
        kbias, kscale = rnd((), s=1.0), rnd((), s=0.5)
        leaves = [out, lse, u, beta, y if engram else None, q, w, bias, scale, kw, kbias, kscale]
        got_o, want_o = dar_read2(*leaves), ref.dar_read2(*leaves)
        ws = [torch.randn_like(t) for t in want_o]
        leaves = [t for t in leaves if t is not None]
        got, want = grad(got_o, ws, leaves), grad(want_o, ws, leaves)
        e = [rel(a, b) for a, b in zip(got_o, want_o)] + [rel(a, b) for a, b in zip(got, want)]
        errs[f"dar_read2 {str(dt)[6:]}{' Engram' if engram else ''}"] = max(e)
        assert got[2].dtype == dt
        m = torch.randn(N, D, device="cuda").to(dt).requires_grad_()
        rho, b2 = torch.rand(N, device="cuda").requires_grad_(), (torch.rand(N, 2, device="cuda") * 2).requires_grad_()
        leaves = [u, beta, y if engram else None, rho, b2, m]  # dar_write, on the same mixer's write
        got_o, want_o = dar_write(*leaves, dt), ref.dar_write(*leaves, dt)
        ws = [torch.randn_like(want_o)]
        leaves = [t for t in leaves if t is not None]
        got, want = grad([got_o], ws, leaves), grad([want_o], ws, leaves)
        e = [rel(got_o, want_o)] + [rel(a, b) for a, b in zip(got, want)]
        errs[f"dar_write {str(dt)[6:]}{' Engram' if engram else ''}"] = max(e)
    assert all(v < 1e-4 for k, v in errs.items() if "bfloat16" not in k), errs
    # bf16: the reference's p is a bf16 tensor, so autograd rounds its gradient to bf16 before u's, y's and beta's; the
    # kernel keeps it fp32. beta's gradient, a sum over the row that nearly cancels, moves most (~1e-2).
    assert all(v < 3e-2 for k, v in errs.items() if "bfloat16" in k), errs
    srcs16 = [s.detach().bfloat16().requires_grad_() for s in srcs]  # bf16 sources: the math on the rounded values
    ref16 = [s.detach().float().requires_grad_() for s in srcs16]
    out16, lse16, _ = dar_attn(srcs16, qs)
    ro, rl = ref.dar_attn(ref16, qs)
    ws = [torch.randn_like(t) for t in (*ro, *rl)]
    got, want = grad([*out16, *lse16], ws, srcs16), grad([*ro, *rl], ws, ref16)
    errs["bf16 out"], errs["bf16 dsrc"] = max(rel(a, b) for a, b in zip((*out16, *lse16), (*ro, *rl))), max(
        rel(a, b) for a, b in zip(got, want))
    assert errs["bf16 out"] < 1e-5 and errs["bf16 dsrc"] < 1e-2 and got[0].dtype == torch.bfloat16, errs
    print("ok  DAR kernels vs the fp32 reference, every output and gradient (max rel. error): "
          + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))


def test_dar_attn_chain():
    """DAR's kernels chained as Model.trunk chains them: per block dar_layer over the passed-through sources plus one
    (the block's output), then dar_read2 on its MLP pair, and dar_attn for the output; every source's gradient summed in
    the kernels over the calls that read it, and every query pair's and read's, against autograd over the reference.
    bf16 sources: the sums round as autograd's bf16 adds do."""
    from kernels.depth_attn import dar_attn, dar_layer, dar_read2, dar_write
    from kernels import reference as ref
    torch.manual_seed(0)
    N, D, blocks = 1000, 384, 4
    base = [torch.randn(N, 2, D, device="cuda") * (1 + j) for j in range(blocks + 1)]
    params = [[torch.randn(2, 2, D, device="cuda") * 0.3, torch.randn(4, 2 * D, device="cuda") * 0.05,
               torch.randn(4, device="cuda") * 0.5, torch.randn(2, device="cuda") * 0.5] for _ in range(blocks)]
    keep = [[torch.randn(2 * D, device="cuda") * 0.05, torch.randn((), device="cuda"), torch.randn((), device="cuda")]
            for _ in range(blocks)]
    qf = torch.randn(1, 2, D, device="cuda") * 0.3
    errs = {}
    for dt, tol in ((torch.float32, 1e-4), (torch.bfloat16, 1e-2)):
        runs = []
        for layer, read2, write, attn in ((dar_layer, dar_read2, dar_write, dar_attn),
                                          (lambda s, *a: (*ref.dar_layer(s, *a), s), ref.dar_read2, ref.dar_write,
                                           lambda s, q: (*ref.dar_attn(s, q), s))):
            torch.manual_seed(1)
            leaves = [b.to(dt).requires_grad_() for b in base]
            ps = [[t.clone().requires_grad_() for t in b] for b in params]
            ks = [[t.clone().requires_grad_() for t in b] for b in keep]
            qfl = qf.clone().requires_grad_()
            sources, loss, outs = [leaves[0]], 0, []
            for i in range(blocks):
                x, beta, o1, l1, sources = layer(sources, *ps[i], dt)  # (bf16: as under autocast)
                u = (x + leaves[i + 1][:, 0].float()).to(dt)  # a mixer's output
                y = leaves[i + 1][:, 1] if i == 1 else None  # Engram's, in one block
                x2, beta2, rho = read2(o1, l1, u, beta, y, ps[i][0][1], *ps[i][1:], *ks[i])
                outs += [x, beta, x2, beta2, rho]
                loss = loss + sum((t.float() * torch.randn_like(t.float())).sum() for t in (x, beta, x2, beta2, rho))
                sources = sources + [write(u, beta, y, rho, beta2, (x2 * 0.5).to(dt), dt)]  # the layer's output
            o, l, _ = attn(sources, qfl)
            outs += [o[0], l[0]]
            loss = loss + (o[0] * torch.randn_like(o[0])).sum() + (l[0] * torch.randn_like(l[0])).sum()
            runs.append((outs, torch.autograd.grad(loss, leaves + [t for b in ps + ks for t in b] + [qfl])))
        (o1, g1), (o2, g2) = runs
        name = str(dt)[6:]
        errs[f"{name} out"] = max(rel(a, b) for a, b in zip(o1, o2))
        errs[f"{name} dsrc"] = max(rel(a, b) for a, b in zip(g1[:blocks + 1], g2[:blocks + 1]))
        flat = lambda g: torch.cat([t.float().flatten() for t in g[blocks + 1:]])  # noqa: E731  (some sums cancel)
        errs[f"{name} dparams"] = rel(flat(g1), flat(g2))
        assert all(e < tol for k, e in errs.items() if k.startswith(name)) and g1[0].dtype == dt, errs
    print("ok  DAR kernels chained as the trunk chains them (4 blocks, sources passed through) vs autograd over the "
          "reference: " + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))


def test_kha():
    """K10, the fused KHA value MLP, on values that are a strided view of the attention's projection (as Attention hands
    them over) with a ragged last tile: the output and every gradient (the values', both weights') against the PyTorch
    math under bf16 autocast (kernels/reference.kha, what the module ran), and both against fp32 math, where K10 is at
    least as close; compiled, the same output; zero weights (KHA's init) give the values back bit for bit."""
    from kernels.kha import kha, reference as kha_reference
    torch.manual_seed(0)
    qkv = torch.randn(1000, 10, 128, device="cuda").bfloat16().requires_grad_()
    w_up, w_down = ((torch.randn(n, 128, device="cuda") * 0.05).requires_grad_() for n in (256, 128))
    dout = torch.randn(1000, 2, 128, device="cuda").bfloat16()

    def run(f, x=qkv, cast=True):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cast):
            out = f(x[:, 8:], w_up, w_down)
        return [out] + list(torch.autograd.grad(out, (x, w_up, w_down), dout.to(out.dtype)))

    fused, compiled, ref = run(kha), run(torch.compile(kha)), run(kha_reference)
    exact = run(kha_reference, qkv.detach().float().requires_grad_(), cast=False)
    names = ("out", "dv", "dw_up", "dw_down")
    errs = {n: rel(a, b) for n, a, b in zip(names, fused, ref)}
    assert all(e < 1e-2 for e in errs.values()), errs
    assert all(rel(a, c) <= 1.1 * rel(b, c) for a, b, c in zip(fused, ref, exact)), [
        (rel(a, c), rel(b, c)) for a, b, c in zip(fused, ref, exact)]
    assert torch.equal(compiled[0], fused[0])
    with torch.no_grad():
        v = qkv[:, 8:]
        assert torch.equal(kha(v, torch.zeros_like(w_up), torch.zeros_like(w_down)), v)
    print("ok  K10 fused KHA vs the PyTorch math under autocast: " + ", ".join(f"{k} {v:.1e}" for k, v in errs.items())
          + "; vs fp32 at least as close; compiled bitwise; zero weights give the values back bit for bit")


def bench_kha(n=16384, steps=400):
    """KHA at rung B (16,384 tokens x 2 KV heads of 128, a view of the projection as Attention hands it over), forward
    + backward: K10 against the PyTorch math compiled (what training ran before), less a null op (the harness's own
    cost). Each step is timed alone, the three interleaved step by step: on a time-sliced GPU (another process at 100%)
    a short kernel that straddles a context switch takes the other's whole slice, so averages over runs of steps
    mislead (they put KHA at 0.84 ms per layer) and the minimum and 10th percentile stand for uninterrupted steps."""
    from kernels.kha import kha, reference as kha_reference
    qkv = torch.randn(n, 10, 128, device="cuda").bfloat16().requires_grad_()
    w_up, w_down = ((torch.randn(m, 128, device="cuda") * 0.02).requires_grad_() for m in (256, 128))
    dout = torch.randn(n, 2, 128, device="cuda").bfloat16()

    def step(f):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = f(qkv[:, 8:], w_up, w_down)
        out.backward(dout)

    runs = {"null": lambda v, a, b: v * 1, "K10 fused": kha, "compiled PyTorch math": torch.compile(kha_reference)}
    for f in runs.values():
        for _ in range(5):
            step(f)
    events = {k: [] for k in runs}
    for _ in range(steps):
        for k, f in runs.items():
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            step(f)
            b.record()
            events[k].append((a, b))
    torch.cuda.synchronize()
    t = {k: sorted(a.elapsed_time(b) for a, b in ev) for k, ev in events.items()}
    for k in list(runs)[1:]:
        p10 = t[k][steps // 10] - t["null"][steps // 10]
        print(f"    {k:<24} {t[k][0] - t['null'][0]:.3f} ms fwd+bwd (min), {p10:.3f} (10th percentile), KHA on [{n}, 2, 128]")


def bench_depth_attn(n=16384, d=512, S=9):
    srcs = [torch.randn(n, d, device="cuda", requires_grad=True) for _ in range(S)]
    qs = torch.randn(2, d, device="cuda", requires_grad=True)
    ref = torch.compile(depth_reference)
    for name, fn in (("torch.compile reference", ref), ("K7 fused", depth_attn)):
        ms = 1e3 * timed(lambda: sum(t.sum() for t in stacked(fn(srcs, qs))).backward(), iters=20, warmup=3)
        print(f"    {name:<24} {ms:6.2f} ms fwd+bwd, 2 queries over {S} sources of [{n}, {d}]")


def bench_grouped_gemm(E=32, n=16384, k=3, d=512, f=352):
    """MoE expert matmuls (gate+up, down; fwd+bwd): K6 vs padded cuBLAS batched GEMM."""
    M = n * k
    counts = torch.full((E,), M // E, device="cuda")
    counts[0] += M - int(counts.sum())
    offs = torch.nn.functional.pad(counts.cumsum(0), (1, 0)).to(torch.int32)
    tiles = tile_map(counts, M)
    x = torch.randn(M, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    wgu = torch.randn(E, 2 * f, d, device="cuda", requires_grad=True)
    wd = torch.randn(E, d, f, device="cuda", requires_grad=True)
    buf = torch.randn(E, (M // E + 127) // 128 * 128, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    wgu_b, wd_b = wgu.detach().bfloat16(), wd.detach().bfloat16()

    def k6():
        h = grouped_linear(x, wgu, offs, tiles, wgu_b)[:, :f].contiguous()
        grouped_linear(h, wd, offs, tiles, wd_b).float().sum().backward()

    def bmm():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = torch.bmm(buf, wgu.mT)[..., :f]
            torch.bmm(h, wd.mT).float().sum().backward()

    flops = 3 * 2 * M * d * (2 * f + f)
    for name, fn in (("cuBLAS bmm (padded)", bmm), ("K6 grouped GEMM", k6)):
        ms = 1e3 * timed(fn, iters=10, warmup=3)
        print(f"    {name:<20} {ms:6.2f} ms fwd+bwd, {flops / ms / 1e9:5.0f} TFLOPS")


def bench_moe_fp8(rounds=30, steps=5):
    """The MoE layer forward + backward, compiled as in training, at Chrysalis 6's expert shapes (d 768, 16k tokens,
    top 3: 128 experts 512 wide with SwiGLU, 32 experts 768 wide with PolyNorm): bf16 experts vs tensorwise FP8 vs
    MXFP8, in shuffled rounds of `steps` steps (the GPU is shared: the median round, and the best); each path's memory
    beyond the resident weights, and its weight refresh, once per optimizer step."""
    import copy
    import random
    from chrysalis.model import Config, MoE
    for E, act in ((128, "swiglu"), (32, "polynorm")):
        torch.manual_seed(0)
        base = MoE(Config(d=768, d_ff=2048, moe_experts=E, moe_topk=3, act=act)).cuda()
        with torch.no_grad():
            base.w_down.normal_(0, 0.02)
        x = torch.randn(16384, 768, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        gy = torch.randn_like(x)
        runs, refresh, mem = {}, {}, {}
        for name in ("bf16", "tensorwise", "mxfp8"):
            m = copy.deepcopy(base)
            if name != "bf16":
                m.use_fp8(mx=name == "mxfp8")
            mc = torch.compile(m)

            def step(m=m, mc=mc):
                m.sync(True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    mc(x).backward(gy)

            def resync(m=m):
                m._synced = None
                m.sync()
            step()  # compiles and autotunes
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            step()
            runs[name], refresh[name], mem[name] = step, resync, (torch.cuda.max_memory_allocated() - before) / 2**30
        ms = {name: [] for name in runs}
        for _ in range(rounds):
            for name in random.sample(list(runs), len(runs)):
                ms[name].append(1e3 * timed(runs[name], iters=steps, warmup=0))
        med = {name: sorted(v)[len(v) // 2] for name, v in ms.items()}
        sync_ms = {name: 1e3 * timed(f, iters=5) for name, f in refresh.items()}
        print(f"    MoE layer, {E} experts {base.hid} wide ({act}), compiled fwd+bwd: "
              + ", ".join(f"{k} {v:.2f} ms (best {min(ms[k]):.2f}, +{mem[k]:.2f} GB)" for k, v in med.items())
              + f"; MXFP8 / bf16 {med['mxfp8'] / med['bf16']:.2f}, / tensorwise {med['mxfp8'] / med['tensorwise']:.2f}"
              + "; weight refresh per optimizer step: " + ", ".join(f"{k} {v:.2f} ms" for k, v in sync_ms.items()))


def ns_float64(x):
    tall = x.size(-2) > x.size(-1)
    x = x.double().mT if tall else x.double()
    for a, b, c in NS_STEPS:
        s = x @ x.mT
        x = a * x + (b * s + c * s @ s) @ x
    return x.mT if tall else x


def chrysalis4_update(self, params, shape, lr, mom, decay):
    """Muon._update as Chrysalis 1-4 trained with it (chrysalis/optim.py before K2)."""
    bufs = [self.state[p].setdefault("m", torch.zeros_like(p, dtype=torch.bfloat16)) for p in params]
    grads = [p.grad for p in params]
    torch._foreach_lerp_(bufs, [g.bfloat16() for g in grads], 1 - mom)
    updates = torch._foreach_add([g.float() for g in grads], [b.float() for b in bufs], alpha=mom / (1 - mom))
    x = torch.cat([u.view(-1, *shape) for u in updates]).bfloat16()
    tall = x.size(-2) > x.size(-1)
    x = x.mT if tall else x
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for a, b, c in NS_STEPS:
        s = x @ x.mT
        x = a * x + (b * s + c * s @ s) @ x
    ortho = (x.mT if tall else x).float() * (0.18 * max(shape) ** 0.5)
    for p, o in zip(params, ortho.split([u.numel() // (shape[0] * shape[1]) for u in updates])):
        o = o.view_as(p)
        p.add_(o + decay * p * ((o * p) > 0), alpha=-lr)


def test_muon():
    """Muon's step with the K2 momentum and update kernels equals the step Chrysalis 4 trained with, bit for bit, on its
    real block shapes (per-expert gate/up and down, per-head q/k/v, wide, tall, square, two shapes sharing a batch), over
    three steps with clipping-sized gradients and a decaying learning rate; the update bumps each parameter's version.
    K2's Triton Newton-Schulz (off by default) is no less accurate against float64 than the cuBLAS ops."""
    import types
    from chrysalis import optim
    torch.manual_seed(0)
    shapes = [((32, 1024, 768), (512, 768)), ((512, 768), (512, 768)), ((32, 768, 512), (768, 512)), ((768, 512), (768, 512)),
              ((2304, 768), (128, 768)), ((1280, 768), (128, 768)), ((768, 768), (768, 768)), ((2048, 768), (2048, 768)),
              ((768, 2048), (768, 2048))]
    new = [torch.nn.Parameter(torch.randn(s, device="cuda") * 0.02) for s, _ in shapes]
    old = [torch.nn.Parameter(p.detach().clone()) for p in new]
    mu_new, mu_old = (optim.Muon(list(zip(ps, [b for _, b in shapes])), 0.004) for ps in (new, old))
    mu_old._update = types.MethodType(chrysalis4_update, mu_old)
    for step in range(3):
        for o in (mu_new, mu_old):
            o.param_groups[0]["lr"] = 0.004 * (1 - 0.3 * step)
        for p, q in zip(new, old):
            p.grad = torch.randn_like(p) * 0.01
            q.grad = p.grad.clone()
        versions = [p._version for p in new]
        mu_new.step()
        mu_old.step()
        assert all(p._version > v for p, v in zip(new, versions)), "MoE.sync() keys on the version"
    for p, q in zip(new, old):
        assert torch.equal(p, q) and torch.equal(mu_new.state[p]["m"], mu_old.state[q]["m"]), p.shape
    worst = {}
    for shape in ((64, 512, 768), (24, 768, 512), (6, 128, 768), (2, 864, 1376), (2, 1376, 864), (3, 300, 300)):
        x = torch.randn(shape, device="cuda").bfloat16()
        x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
        got, ref, exact = newton_schulz(x, NS_STEPS), ns_reference(x, NS_STEPS), ns_float64(x)
        e = dict(k2_vs_cublas=rel(got, ref), k2_vs_f64=rel(got, exact), cublas_vs_f64=rel(ref, exact))
        assert got.shape == x.shape and got.is_contiguous() and e["k2_vs_f64"] < 1.3 * e["cublas_vs_f64"], (shape, e)
        worst = {k: max(v, worst.get(k, 0.0)) for k, v in e.items()}
    print("ok  Muon step bit-exact with Chrysalis 4's on its block shapes (3 steps); K2 Newton-Schulz (off) rel. diff "
          + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()))


def test_muon_vs():
    """Muon-VS (arXiv 2601.14603 Algorithm 1) in muon_pre: the kernel equals the reference bit for bit in m, v and x
    over 6 steps on three shapes (one ragged), and stays within bf16 precision of Algorithm 1 run in float64 from the
    same stored buffers; without v, the kernel and the reference give the Chrysalis 4 ops' bits."""
    torch.manual_seed(0)
    worst = dict(v=0.0, x=0.0)
    for shape, mom in (((2304, 768), 0.95), ((8, 512, 768), 0.98), ((3, 300, 301), 0.95)):
        mu = torch.randn(shape, device="cuda") * 0.005  # a signal under the noise, so momentum and variance matter
        m, v, mr, vr = (torch.zeros(shape, device="cuda", dtype=torch.bfloat16) for _ in range(4))
        x, xr = (torch.empty(shape, device="cuda", dtype=torch.bfloat16) for _ in range(2))
        for step in range(1, 7):
            g = mu + torch.randn(shape, device="cuda") * 0.01
            m0, v0, g64, bc = m.double(), v.double(), g.double(), 1 - mom**step
            muon_pre(g, m, x, mom, v, step)
            pre_reference(g, mr, xr, mom, vr, step)
            assert torch.equal(m, mr) and torch.equal(v, vr) and torch.equal(x, xr), (shape, step)
            gam = mom * v0 + mom * (1 - mom) * (m0 - g64) ** 2  # lines 4-7 and 11
            want = (g64 + mom / (1 - mom) * (mom * m0 + (1 - mom) * g64) / bc) / ((gam / bc).sqrt() + 1e-8)
            worst = dict(v=max(worst["v"], rel(v, gam)), x=max(worst["x"], rel(x, want)))
        g = mu + torch.randn(shape, device="cuda") * 0.01
        want_m = m.clone()
        torch._foreach_lerp_([want_m], [g.bfloat16()], 1 - mom)  # Chrysalis 4's ops
        want_x = torch._foreach_add([g], [want_m.float()], alpha=mom / (1 - mom))[0].bfloat16()
        for fn in (muon_pre, pre_reference):
            mm = m.clone()
            fn(g, mm, x, mom)
            assert torch.equal(mm, want_m) and torch.equal(x, want_x), (shape, fn)
    assert all(e < 1e-2 for e in worst.values()), worst
    print("ok  Muon-VS momentum pass bit-exact with the reference (m, v, x; 3 shapes x 6 steps); vs Algorithm 1 in "
          "float64: " + ", ".join(f"{k} {e:.1e}" for k, e in worst.items()) + "; without v, Chrysalis 4's bits")


def test_muon_lookahead():
    """EMA-Nesterov (arXiv 2605.25395 Algorithm 1) in muon_post, p holding the lookahead point: the kernel equals the
    reference bit for bit in p and la over 6 steps on three shapes (one ragged) as β_t rises from 0; in float64 from the
    stored values, x_t = p - β_t la moves as Algorithm 1 says (x_{t+1} = y_t + u, m_{t+1} = γ m_t + (1 - γ)(x_{t+1} -
    x_t)); without la, and with beta = 0, p gets the Chrysalis 4 ops' bits. On a steady trend at the run's gamma 0.99:
    an EMA rounded to nearest stops where 1 - gamma of its gap to the trend falls under half an ulp, so the fp16 la
    training keeps ends ~3% short of the float64 EMA (2^-11 / 0.01 to 2^-10 / 0.01), bf16's ~20% (Muon's bf16 momentum
    at 0.98 already stops ~10% short)."""
    torch.manual_seed(0)
    gamma, worst = 0.995, dict(x=0.0, m=0.0)
    for dt in (torch.float32, torch.float16, torch.bfloat16):  # training keeps la in fp16 (bf16 stalls on slow trends)
        for shape in ((2304, 768), (8, 512, 768), (3, 300, 301)):
            p = torch.randn(shape, device="cuda") * 0.02
            la = torch.zeros(shape, device="cuda", dtype=dt)
            pr, lar, scale = p.clone(), la.clone(), 0.18 * max(shape[-2:]) ** 0.5
            for step in range(6):
                o = (torch.randn(shape, device="cuda") / shape[-1] ** 0.5).bfloat16()
                lr, decay, bt, bn = 0.004 * (1 - 0.1 * step), 0.1 * (1 - 0.1 * step), 0.1 * step, 0.1 * (step + 1)
                c1, c2 = gamma + (1 - gamma) * bt, 1 - gamma
                p0, la0 = p.double(), la.double()
                muon_post(p, o, scale, lr, decay, la, c1, c2, bn)
                post_reference(pr, o, scale, lr, decay, lar, c1, c2, bn)
                assert torch.equal(p, pr) and torch.equal(la, lar), (dt, shape, step)
                o64 = o.double() * scale
                u = -lr * (o64 + decay * p0 * (o64 * p0 > 0))  # Muon's update, from y_t
                x0, x1 = p0 - bt * la0, p.double() - bn * la.double()
                worst = dict(x=max(worst["x"], rel(x1 - p0, u)),
                             m=max(worst["m"], rel(la, gamma * la0 + (1 - gamma) * (x1 - x0))))
            o = (torch.randn(shape, device="cuda") / shape[-1] ** 0.5).bfloat16()
            want, o32 = p.clone(), o.float() * scale
            want.add_(o32 + 0.1 * want * ((o32 * want) > 0), alpha=-0.004)  # Chrysalis 4's ops
            for fn, extra in ((muon_post, ()), (post_reference, ()), (muon_post, (la, 0.99, 0.01, 0.0)),
                              (post_reference, (lar, 0.99, 0.01, 0.0))):
                q = p.clone()
                fn(q, o, scale, 0.004, 0.1, *extra)
                assert torch.equal(q, want), (shape, fn, len(extra))
    assert worst["x"] < 1e-4 and worst["m"] < 1e-2, worst
    reached = {}
    for dt in (torch.float16, torch.bfloat16):  # 2,000 steps of one update at peak LR: la -> -lr t, 1 - 0.99 a step
        p, la = torch.zeros(65536, device="cuda"), torch.zeros(65536, device="cuda", dtype=dt)
        o, scale = (torch.rand(65536, device="cuda") * 0.03 + 0.02).bfloat16(), 0.18 * 768 ** 0.5
        for _ in range(2000):
            muon_post(p, o, scale, 0.004, 0.0, la, 0.99, 0.01, 0.0)
        want = -0.004 * o.double() * scale * (1 - 0.99 ** 2000)  # the float64 EMA, in closed form
        reached[dt] = (la.double() / want).mean().item()
    assert 0.95 < reached[torch.float16] < 1 and reached[torch.bfloat16] < 0.85, reached
    print("ok  EMA-Nesterov lookahead in Muon's update pass bit-exact with the reference (p, la fp32, fp16 and bf16; 3 shapes "
          "x 6 steps); Algorithm 1 in float64 from the stored values: " + ", ".join(f"{k} {e:.1e}" for k, e in worst.items())
          + f"; without la, and with beta = 0, Chrysalis 4's bits; a steady trend reached {reached[torch.float16]:.4f} of "
          f"the float64 EMA in fp16, {reached[torch.bfloat16]:.2f} in bf16")


def test_newton_schulz_cublas():
    """The default Newton-Schulz (cuBLAS matmuls, fused elementwise passes) equals the PyTorch ops bit for bit on
    Chrysalis 4's block shapes and ragged ones, wide, tall and square, and keeps their layouts."""
    torch.manual_seed(0)
    for shape in ((64, 512, 768), (24, 768, 512), (65, 512, 768), (6, 128, 768), (12, 768, 768), (2, 2048, 768),
                  (1, 768, 2048), (2, 864, 1376), (2, 1376, 864), (3, 300, 300)):
        x = torch.randn(shape, device="cuda").bfloat16()
        x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
        got, want = newton_schulz_cublas(x, NS_STEPS), ns_reference(x, NS_STEPS)
        assert torch.equal(got, want) and got.stride() == want.stride(), shape
        z = x.mT if shape[1] > shape[2] else x  # PyTorch's layout for a x + t: x's, which the fused pass keeps
        assert (2.0 * z + torch.ones_like(z.contiguous())).stride() == torch.empty_like(z).stride(), shape
    print("ok  Newton-Schulz with fused elementwise passes bit-exact with the PyTorch ops (10 shapes, layouts kept)")


def test_clip_grads():
    """clip_grads equals clip_grad_norm_ bit for bit, clipping or not, and returns the same norm."""
    from chrysalis.optim import clip_grads
    torch.manual_seed(0)
    for max_norm in (0.05, 1e3):
        a = [torch.nn.Parameter(torch.zeros(s, device="cuda")) for s in ((4096, 768), (768,), (32, 1024, 768), (7,))]
        b = [torch.nn.Parameter(torch.zeros_like(p)) for p in a]
        for p, q in zip(a, b):
            p.grad = torch.randn_like(p) * 1e-3
            q.grad = p.grad.clone()
        want = torch.nn.utils.clip_grad_norm_(b, max_norm)
        got = clip_grads(a, max_norm)
        assert got == want.item() and all(torch.equal(p.grad, q.grad) for p, q in zip(a, b)), max_norm
    print("ok  clip_grads bit-exact with clip_grad_norm_ (clipping and not)")


def bench_muon():
    """One Newton-Schulz batch of 64 MoE expert blocks (Chrysalis 4's biggest), K2 against the bf16 ops."""
    x = torch.randn(64, 512, 768, device="cuda").bfloat16()
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    flops = 64 * 10 * (4 * 512 * 512 * 768 + 2 * 512**3)  # dense count; K2 skips S's lower triangle
    for name, fn in (("bf16 ops (cuBLAS)", lambda: ns_reference(x, NS_STEPS)),
                     ("cuBLAS, fused passes", lambda: newton_schulz_cublas(x, NS_STEPS)),
                     ("K2 Triton", lambda: newton_schulz(x, NS_STEPS))):
        ms = 1e3 * timed(fn, iters=10, warmup=3)
        print(f"    {name:<18} {ms:6.2f} ms, {flops / ms / 1e9:5.0f} dense-equivalent TFLOPS")


if __name__ == "__main__":
    test_newton_schulz_cublas()
    test_fp8_linear()
    test_tuned_gemms()
    test_muon()
    test_muon_vs()
    test_muon_lookahead()
    test_clip_grads()
    bench_muon()
    test_quantile_balance()
    test_grouped_gemm_fp8()
    test_grouped_gemm_mx()
    test_kha()
    bench_kha()
    test_depth_attn()
    test_depth_attn_chain()
    test_dar_kernels()
    test_dar_attn_chain()
    bench_depth_attn()
    test_grouped_gemm()
    test_grouped_gemm_rows()
    test_gdn_configs()
    test_autotune_bits()
    bench_grouped_gemm()
    bench_moe_fp8()
    test_linear_ce_numerics()
    test_linear_ce_multilabel()
    test_linear_ce_accumulate()
    test_linear_ce_weighted()
    test_linear_ce_sampled()
    test_sampled_candidates()
    test_linear_ce_fp8()
    test_copy_pointer()
    test_linear_ce_copy()
    bench_copy()
    bench_linear_ce(d=512)
    bench_linear_ce(d=1024)
    bench_head()
