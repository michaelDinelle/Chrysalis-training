import functools
import math

import torch
import triton
import triton.language as tl

from chrysalis.kernels.fp8 import E4M3, E5M2, _quantize_weight, cast as fp8_cast, scale as fp8_scale


@triton.jit
def _tanh(x):
    return 1.0 - 2.0 / (tl.exp(2.0 * x) + 1.0)


@triton.jit
def _softcap_ce_kernel(logits, stride, targets, weights, losses, grad8, g_scale, copy, p_copy, a_sink, d_copy, d_sink, R,
                       V, cap, grad_scale, S: tl.constexpr, WRITE_GRAD: tl.constexpr, BLOCK: tl.constexpr):
    for row in range(tl.program_id(0), R, tl.num_programs(0)):
        _softcap_ce_row(logits, stride, targets, weights, losses, grad8, g_scale, copy, p_copy, a_sink, d_copy, d_sink,
                        row, V, cap, grad_scale, S, WRITE_GRAD, BLOCK)


@triton.jit
def _softcap_ce_row(logits, stride, targets, weights, losses, grad8, g_scale, copy, p_copy, a_sink, d_copy, d_sink, row,
                    V, cap, grad_scale, S: tl.constexpr, WRITE_GRAD: tl.constexpr, BLOCK: tl.constexpr):
    ptr = logits + row.to(tl.int64) * stride
    m = -float("inf")
    s = 0.0
    for start in range(0, V, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        z = cap * _tanh(tl.load(ptr + cols, mask=cols < V, other=0.0).to(tl.float32) / cap)
        z = tl.where(cols < V, z, -float("inf"))
        m_new = tl.maximum(m, tl.max(z, 0))
        a = tl.exp(m - m_new)
        e = tl.exp(z - m_new)
        s = s * a + tl.sum(e, 0)
        m = m_new
    lse = m + tl.log(s)
    z_t = 0.0
    count = 0.0
    for j in tl.static_range(S):
        t = tl.load(targets + row * S + j)
        z_j = cap * _tanh(tl.load(ptr + tl.maximum(t, 0)).to(tl.float32) / cap)
        if weights is None:
            z_t += tl.where(t >= 0, z_j, 0.0)
            count += tl.where(t >= 0, 1.0, 0.0)
        else:
            w_j = tl.where(t >= 0, tl.load(weights + row * S + j).to(tl.float32), 0.0)
            z_t += w_j * z_j
            count += w_j
    inv = tl.where(count > 0, 1.0 / tl.maximum(count, 1.0), 0.0)
    if weights is None:
        loss = tl.where(count > 0, lse - z_t * inv, 0.0)
    else:
        loss = count * lse - z_t
    if copy is not None:
        c = tl.load(copy)
        al = tl.exp(cap * _tanh(tl.load(ptr + c).to(tl.float32) / cap) - lse)
        real = tl.maximum(1.0 - al, 1e-6)
        if p_copy is None:
            if weights is None:
                wa, za = count * inv, z_t * inv
            else:
                wa, za = count, z_t
            loss = wa * (lse + tl.log(real)) - za
        else:
            t0 = tl.load(targets + row * S)
            z0 = cap * _tanh(tl.load(ptr + tl.maximum(t0, 0)).to(tl.float32) / cap)
            w0 = tl.where(t0 >= 0, 1.0 if weights is None else tl.load(weights + row * S).to(tl.float32), 0.0)
            if weights is None:
                w0 = w0 * inv
                wa, za = count * inv - w0, z_t * inv - w0 * z0
            else:
                wa, za = count - w0, z_t - w0 * z0
            pl, pc, a_s = tl.exp(z0 - lse), tl.load(p_copy + row), tl.load(a_sink + row)
            b = pl * (1.0 + al * a_s / real)
            im = 1.0 / (b + al * pc + 1e-9)
            g_t = -b * im
            g_c = -al * (pl * a_s / (real * real) + pc) * im
            loss = -w0 * tl.log(b + al * pc + 1e-9) + wa * (lse + tl.log(real)) - za
    scale = grad_scale
    tl.store(losses + row, loss)
    if WRITE_GRAD:
        if p_copy is not None:
            tl.store(d_copy + row, -w0 * al * im * scale)
            tl.store(d_sink + row, -w0 * pl * al / real * im * scale)
        for start in range(0, V, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            y = tl.load(ptr + cols, mask=cols < V, other=0.0).to(tl.float32) / cap
            th = _tanh(y)
            if copy is None:
                hits = tl.zeros([BLOCK], dtype=tl.float32)
                for j in tl.static_range(S):
                    hit = 1.0 if weights is None else tl.load(weights + row * S + j).to(tl.float32)
                    hits += tl.where(cols == tl.load(targets + row * S + j), hit, 0.0)
                if weights is None:
                    d = tl.where(count > 0, tl.exp(cap * th - lse), 0.0) - hits * inv
                else:
                    d = count * tl.exp(cap * th - lse) - hits
            elif p_copy is None:
                p = tl.exp(cap * th - lse)
                hits = tl.zeros([BLOCK], dtype=tl.float32)
                for j in tl.static_range(S):
                    hit = inv if weights is None else tl.load(weights + row * S + j).to(tl.float32)
                    hits += tl.where(cols == tl.load(targets + row * S + j), hit, 0.0)
                d = tl.where(cols == c, 0.0, wa * p / real) - hits
            else:
                p = tl.exp(cap * th - lse)
                hits = tl.zeros([BLOCK], dtype=tl.float32)
                for j in tl.static_range(1, S):
                    hit = inv if weights is None else tl.load(weights + row * S + j).to(tl.float32)
                    hits += tl.where(cols == tl.load(targets + row * S + j), hit, 0.0)
                d = (w0 * (tl.where(cols == t0, g_t, 0.0) + tl.where(cols == c, g_c, 0.0) - (g_t + g_c) * p)
                     + tl.where(cols == c, 0.0, wa * p / real) - hits)
            g = d * (1.0 - th * th) * scale
            if grad8 is None:
                tl.store(ptr + cols, g.to(logits.dtype.element_ty), mask=cols < V)
            else:
                q = tl.clamp(g * tl.load(g_scale), -57344.0, 57344.0).to(tl.float8e5)
                tl.store(grad8 + row.to(tl.int64) * stride + cols, q, mask=cols < V)


@triton.jit
def _transpose_kernel(X, Y, M, N, BM: tl.constexpr, BN: tl.constexpr):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    x = tl.load(X + rm[:, None].to(tl.int64) * N + rn[None, :], mask=(rm[:, None] < M) & (rn[None, :] < N))
    tl.store(Y + rn[:, None].to(tl.int64) * M + rm[None, :], tl.trans(x), mask=(rn[:, None] < N) & (rm[None, :] < M))


class LinearSoftcapCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, weight, targets, cap, chunk, need_grad, accumulate, weights, candidates, fp8, fp8_weight, copy,
                p_copy, a_sink):
        n = h.shape[0]
        targets = targets.reshape(n, -1).contiguous()
        w = weight
        col = None if copy is None else torch.full((1,), copy, device=h.device)
        if candidates is not None:
            pos = torch.searchsorted(candidates, targets.to(candidates.dtype)).clamp_(max=len(candidates) - 1)
            targets = torch.where(candidates[pos] == targets, pos, -1)
            w = weight.index_select(0, candidates)
            if col is not None:
                col = torch.searchsorted(candidates, col).clamp_(max=len(candidates) - 1)
                torch._assert_async(candidates[col] == copy, "<copy> must be one of the candidates")
        d_copy = d_sink = None
        if p_copy is not None and need_grad:
            d_copy, d_sink = torch.empty(n, device=h.device), torch.empty(n, device=h.device)
        V = w.shape[0]
        weights = None if weights is None else weights.reshape(n, -1).contiguous()
        g8 = g_scale = None
        if fp8:
            assert candidates is None and n % 16 == 0 and chunk % 16 == 0, "FP8 head: full softmax, rows in 16s"
            w8, w8t, w_inv = _quantize_weight(weight.detach()) if fp8_weight is None else fp8_weight
            hs = fp8_scale(h, E4M3)
            h8, h_inv = fp8_cast(h, hs, E4M3), hs.reciprocal()
            h8t = h8.t().contiguous()
            bound = torch.full((), 1.0 / n, device=h.device)
            if weights is not None:
                bound = bound * weights.abs().sum(1).max().clamp(min=1)
            if p_copy is not None:
                bound = bound * 2
            g_inv = bound.clamp(min=1e-30) / torch.finfo(E5M2).max
            g_scale = g_inv.reciprocal()
            if need_grad:
                g8 = torch.empty(min(chunk, n), V, device=h.device, dtype=E5M2)
                g8t = torch.empty(V * min(chunk, n), device=h.device, dtype=E5M2)
                gw_part = torch.empty(V, h.shape[1], device=h.device, dtype=torch.float32) if n > chunk else None
        else:
            w = w.to(h.dtype)
        losses = torch.empty(n, device=h.device, dtype=torch.float32)
        grad_h = torch.empty_like(h) if need_grad else None
        grad_w = torch.empty(V, h.shape[1], device=h.device, dtype=torch.float32) if need_grad else None
        logits = torch.empty(min(chunk, n), V, device=h.device, dtype=h.dtype)
        for s in range(0, n, chunk):
            hc = h[s: s + chunk]
            c = hc.shape[0]
            lc = logits[:c]
            if fp8:
                torch._scaled_mm(h8[s: s + chunk], w8.t(), scale_a=h_inv, scale_b=w_inv, out_dtype=h.dtype,
                                 use_fast_accum=True, out=lc)
            else:
                torch.mm(hc, w.T, out=lc)
            rows = [x if x is None else x[s: s + chunk] for x in (targets, weights, losses)]
            mix = [x if x is None else x[s: s + chunk] for x in (p_copy, a_sink, d_copy, d_sink)]
            _softcap_ce_kernel[(min(c, CE_PROGRAMS_PER_SM * _sms(h.device)),)](
                lc, lc.stride(0), *rows, None if g8 is None else g8[:c], g_scale, col, *mix, c, V, cap, 1.0 / n,
                S=targets.shape[1], WRITE_GRAD=need_grad, BLOCK=4096, num_warps=8)
            if need_grad and fp8:
                torch._scaled_mm(g8[:c], w8t.t(), scale_a=g_inv, scale_b=w_inv, out_dtype=h.dtype,
                                 out=grad_h[s: s + chunk])
                gt = g8t[: V * c].view(V, c)
                _transpose_kernel[(triton.cdiv(c, 64), triton.cdiv(V, 64))](g8[:c].view(torch.uint8),
                                                                            gt.view(torch.uint8), c, V, BM=64, BN=64)
                torch._scaled_mm(gt, h8t[:, s: s + chunk].t(), scale_a=g_inv, scale_b=h_inv, out_dtype=torch.float32,
                                 out=grad_w if s == 0 else gw_part)
                if s:
                    grad_w.add_(gw_part)
            elif need_grad:
                torch.mm(lc, w, out=grad_h[s: s + chunk])
                if s == 0:
                    torch.mm(lc.T, hc, out_dtype=torch.float32, out=grad_w)
                else:
                    torch.addmm(grad_w, lc.T, hc, out_dtype=torch.float32, out=grad_w)
        ctx.save_for_backward(grad_h, grad_w, d_copy, d_sink)
        ctx.weight = weight if accumulate else None
        ctx.candidates, ctx.weight_shape = candidates, weight.shape
        return losses.mean()

    @staticmethod
    def backward(ctx, grad_out):
        grad_h, grad_w, d_copy, d_sink = ctx.saved_tensors
        w, cand = ctx.weight, ctx.candidates
        rest = (None,) * 10 + ((None, None) if d_copy is None else (d_copy.mul_(grad_out), d_sink.mul_(grad_out)))
        grad_h = grad_h.mul_(grad_out.to(grad_h.dtype))
        if cand is not None:
            grad_w = grad_w.mul_(grad_out)
            if w is None:
                return grad_h, grad_w.new_zeros(ctx.weight_shape).index_copy_(0, cand, grad_w), *rest
            if w.grad is None:
                w.grad = grad_w.new_zeros(w.shape)
            w.grad.index_add_(0, cand, grad_w)
            return grad_h, None, *rest
        if w is None:
            return grad_h, grad_w.mul_(grad_out), *rest
        if w.grad is None:
            w.grad = grad_w.mul_(grad_out)
        else:
            w.grad.addcmul_(grad_w, grad_out)
        return grad_h, None, *rest


CE_PROGRAMS_PER_SM = 2


@functools.cache
def _sms(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


def linear_softcap_ce(h, weight, targets, cap, chunk=4096, accumulate=False, weights=None, candidates=None, fp8=False,
                      fp8_weight=None, copy=None, p_copy=None, a_sink=None):
    need_grad = torch.is_grad_enabled() and (h.requires_grad or weight.requires_grad)
    tuning = h.is_cuda and torch.cuda.tunable.tuning_is_enabled()
    if tuning:
        torch.cuda.tunable.tuning_enable(False)
    try:
        return LinearSoftcapCE.apply(h, weight, targets, cap, chunk, need_grad, accumulate and weight.requires_grad,
                                     weights, candidates, fp8, fp8_weight, copy, p_copy, a_sink)
    finally:
        if tuning:
            torch.cuda.tunable.tuning_enable(True)


NEGATIVE_STRIDE = 20011
SIZES = 4096


def sampled_candidates(targets, vocab, count, step):
    assert math.gcd(NEGATIVE_STRIDE, vocab) == 1
    labels = targets[targets >= 0].long().unique()
    sweep = count // 4
    size = min(vocab, -(-max(count, len(labels) + sweep) // SIZES) * SIZES)
    k = (step * sweep + torch.arange(size, device=labels.device)) % vocab
    negatives = k * NEGATIVE_STRIDE % vocab
    negatives = negatives[~torch.isin(negatives, labels)][: size - len(labels)]
    return torch.cat([labels, negatives]).sort().values
