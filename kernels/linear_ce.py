"""K1: fused LM head + logit softcap + cross-entropy (ROADMAP.md §5).

The full [N, V] logits tensor never exists. Tokens go through in chunks: a cuBLAS GEMM makes one chunk of bf16
logits, one Triton program per row applies the softcap, takes an online log-sum-exp, writes the loss, then overwrites
the logits with d(loss)/d(logits); two more GEMMs turn that into the input and weight gradients. Gradients are
computed in the forward pass (the loss is the last op), and the weight gradient is accumulated in fp32
(Nemotron 3 Ultra diverged when this was bf16; research/05).

Targets may be [N, S]: S labels per position (token superposition's next bag of tokens, research/10), each row's loss
the mean of its labels' cross-entropies, -1 marking an empty slot (a row with none adds zero loss and gradient).

Three options, each off by default (and then the bits are exactly those without it):
- weights [N, S]: each label's weight in place of the mean, for distillation's soft targets (the true next token and
  teacher-sampled ones, weights summing to 1). Row loss sum_j w_j (lse - z_j), which is lse - sum_j w_j z_j when the
  weights sum to 1; gradient sum_j w_j (p - onehot(t_j)). Empty slots drop out with their weights.
- row_weights [N]: each row's loss and gradient times its weight (loss masks, hard-token upweighting).
- gamma: MiLe loss (arXiv 2310.19531, Eq. 6), each row's loss and gradient times (1 + H)^gamma, H the entropy of the
  row's capped predictive distribution. H comes from pass 1 beside the log-sum-exp and is a constant to the gradient.
  gamma_norm divides the loss and both gradients by the mean factor over the rows with a label (also a constant).
The loss stays sum(row multipliers * row losses) / N.

Sampled softmax (candidates; modded-nanogpt's ANVIL2 record): the vocabulary shrinks to P candidate rows, every label
plus negatives (sampled_candidates), so the GEMMs and the kernel run with V = P and each label becomes its position
among the candidates. The loss is normalized over the candidates only, which biases it (the full softmax comes back for
the end of training), and the weight's gradient is zero off them. The options above compose with it (gamma's entropy is
then the candidates' distribution's).

FP8 head (fp8, for the decay phase's full softmax): the three GEMMs in FP8 with fp32 accumulation, after torchao's
tensorwise recipe as kernels/fp8.py runs it: e4m3 h (scaled from its amax per call) and weight (quantized once per
optimizer step by the caller), e5m2 dlogits, the weight gradient summed in fp32. dlogits are scaled from a static bound
instead of their amax, so pass 2 writes them as e5m2 with no extra pass over [c, V]: e5m2's ~30 normal binades make a
loose bound cost no precision, only shift the values. e5m2 rather than e4m3: e4m3's extra mantissa bit puts dh and dw
3-4% from bf16 against e5m2's 4-6%, but its range zeroes every dlogit under p ~ 2e-6 (~70% of them on a flat row), and
the head trains with AdamW at eps 1e-10, where a zero gradient stops a row that a tiny one moves a full step.
cuBLASLt's FP8 GEMMs take K-contiguous operands only, so the weight gradient reads a transposed copy of each chunk's
dlogits (_transpose_kernel) and of h.

Copy-pointer mixture (copy: CPLM, modded-nanogpt PR #379; its cplm_cross_entropy.py's closed forms): slot 0's label y
is scored by p = p_lm(y) (1 + alpha a_sink / (1 - alpha)) + alpha p_copy (kernels.reference.copy_mix), alpha the softmax
mass of the <copy> column, p_copy and a_sink the pointer's (kernels/copy.py), its loss -log(p + 1e-9). The other slots
(distillation's, the prefix token) take their softmax over the real vocabulary, every column but <copy> (log-sum-exp
lse + log(1 - alpha)), so they never push the gate shut. Still one pass: with b = p_lm(y) (1 + alpha a_sink /
(1 - alpha)), im = 1 / (p + 1e-9), g_t = -b im and g_c = -alpha (p_lm(y) a_sink / (1 - alpha)^2 + p_copy) im, slot 0
adds w_0 (g_t onehot(y) + g_c onehot(copy) - (g_t + g_c) softmax) to the dlogits and the other labels W softmax /
(1 - alpha) off <copy> minus their weights' one-hots; the pointer gets d p_copy = -w_0 alpha im and d a_sink =
-w_0 p_lm(y) alpha im / (1 - alpha), times the row's multipliers. The options compose with it (gamma's entropy stays the
full softmax's, <copy> included); a sampled softmax must hold <copy> among its candidates. With copy but no p_copy (the
mixture off: bags, the Dyck phase), every label takes the real vocabulary's softmax, and <copy>'s column gets nothing.

Profiled on the 5090 at rung A: the unfused path was ~45% of a micro-batch and OOMed rung C at 16k tokens.
Portable: a streaming kernel with no shared-memory tiling, so the same code runs on sm_120, sm_90 and sm_100.
"""
import functools
import math

import torch
import triton
import triton.language as tl

from kernels.fp8 import E4M3, E5M2, _quantize_weight, cast as fp8_cast, scale as fp8_scale
from kernels.reference import linear_softcap_ce as reference  # noqa: F401  (tests)


@triton.jit
def _tanh(x):
    return 1.0 - 2.0 / (tl.exp(2.0 * x) + 1.0)  # saturates cleanly at +-1 for large |x|


@triton.jit
def _softcap_ce_kernel(logits, stride, targets, weights, row_weights, factors, losses, grad8, g_scale, copy, p_copy,
                       a_sink, d_copy, d_sink, R, V, cap, grad_scale, gamma, S: tl.constexpr, WRITE_GRAD: tl.constexpr,
                       BLOCK: tl.constexpr):
    for row in range(tl.program_id(0), R, tl.num_programs(0)):  # rows in turn: fewer in flight, so pass 2 hits L2
        _softcap_ce_row(logits, stride, targets, weights, row_weights, factors, losses, grad8, g_scale, copy, p_copy,
                        a_sink, d_copy, d_sink, row, V, cap, grad_scale, gamma, S, WRITE_GRAD, BLOCK)


@triton.jit
def _softcap_ce_row(logits, stride, targets, weights, row_weights, factors, losses, grad8, g_scale, copy, p_copy,
                    a_sink, d_copy, d_sink, row, V, cap, grad_scale, gamma, S: tl.constexpr, WRITE_GRAD: tl.constexpr,
                    BLOCK: tl.constexpr):
    # weights, row_weights, factors (entropy weighting), grad8 (FP8 head) and copy (CPLM, with p_copy, a_sink and the
    # gradients d_copy, d_sink) are None when off: each `is None` is decided at compile time
    ptr = logits + row.to(tl.int64) * stride
    m = -float("inf")
    s = 0.0
    sz = 0.0
    for start in range(0, V, BLOCK):  # pass 1: online log-sum-exp of the capped logits
        cols = start + tl.arange(0, BLOCK)
        z = cap * _tanh(tl.load(ptr + cols, mask=cols < V, other=0.0).to(tl.float32) / cap)
        z = tl.where(cols < V, z, -float("inf"))
        m_new = tl.maximum(m, tl.max(z, 0))
        a = tl.exp(m - m_new)
        e = tl.exp(z - m_new)
        s = s * a + tl.sum(e, 0)
        if factors is not None:  # sum e^(z - m) z, rescaled as s is, so sum_v p_v z_v = sz / s (0 * -inf masked out)
            sz = sz * a + tl.sum(tl.where(cols < V, e * z, 0.0), 0)
        m = m_new
    lse = m + tl.log(s)
    z_t = 0.0
    count = 0.0  # the row's labels, or with weights the sum of their weights
    for j in tl.static_range(S):  # the labels' capped logits (an empty slot, -1, reads column 0 and is dropped)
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
    else:  # sum_j w_j (lse - z_j): zero for a row without labels, whose weights sum to 0
        loss = count * lse - z_t
    if copy is not None:  # CPLM: <copy> stays out of the labels' softmax; with p_copy, slot 0 by the mixture
        c = tl.load(copy)
        al = tl.exp(cap * _tanh(tl.load(ptr + c).to(tl.float32) / cap) - lse)  # alpha: <copy>'s softmax mass
        real = tl.maximum(1.0 - al, 1e-6)  # the real vocabulary's
        if p_copy is None:  # the mixture off (bags, the Dyck phase): every label over the real vocabulary
            if weights is None:
                wa, za = count * inv, z_t * inv  # the labels' total weight, weighted logits
            else:
                wa, za = count, z_t
            loss = wa * (lse + tl.log(real)) - za
        else:
            t0 = tl.load(targets + row * S)
            z0 = cap * _tanh(tl.load(ptr + tl.maximum(t0, 0)).to(tl.float32) / cap)
            w0 = tl.where(t0 >= 0, 1.0 if weights is None else tl.load(weights + row * S).to(tl.float32), 0.0)
            if weights is None:  # the mean: each label weighs 1 / count
                w0 = w0 * inv
                wa, za = count * inv - w0, z_t * inv - w0 * z0  # the other labels' total weight, weighted logits
            else:
                wa, za = count - w0, z_t - w0 * z0
            pl, pc, a_s = tl.exp(z0 - lse), tl.load(p_copy + row), tl.load(a_sink + row)
            b = pl * (1.0 + al * a_s / real)
            im = 1.0 / (b + al * pc + 1e-9)
            g_t = -b * im  # d nll / d z_t0
            g_c = -al * (pl * a_s / (real * real) + pc) * im  # d nll / d z_copy
            loss = -w0 * tl.log(b + al * pc + 1e-9) + wa * (lse + tl.log(real)) - za
    scale = grad_scale
    if row_weights is not None:
        r = tl.load(row_weights + row).to(tl.float32)
        loss = loss * r
        scale = scale * r
    if factors is not None:  # MiLe: (1 + H)^gamma with H = lse - sum_v p_v z_v (>= 0; clamped against rounding)
        f = tl.exp(gamma * tl.log(1.0 + tl.maximum(lse - sz / s, 0.0)))
        tl.store(factors + row, f)
        loss = loss * f
        scale = scale * f
    tl.store(losses + row, loss)
    if WRITE_GRAD:
        if p_copy is not None:  # the pointer's gradients: d loss / d p_copy, d a_sink
            tl.store(d_copy + row, -w0 * al * im * scale)
            tl.store(d_sink + row, -w0 * pl * al / real * im * scale)
        for start in range(0, V, BLOCK):  # pass 2: overwrite logits with dloss/dlogits
            cols = start + tl.arange(0, BLOCK)
            y = tl.load(ptr + cols, mask=cols < V, other=0.0).to(tl.float32) / cap
            th = _tanh(y)
            if copy is None:
                hits = tl.zeros([BLOCK], dtype=tl.float32)
                for j in tl.static_range(S):
                    hit = 1.0 if weights is None else tl.load(weights + row * S + j).to(tl.float32)
                    hits += tl.where(cols == tl.load(targets + row * S + j), hit, 0.0)  # -1 matches no column
                if weights is None:
                    d = tl.where(count > 0, tl.exp(cap * th - lse), 0.0) - hits * inv
                else:  # sum_j w_j (p - onehot(t_j))
                    d = count * tl.exp(cap * th - lse) - hits
            elif p_copy is None:  # a softmax over the real vocabulary leaves <copy> alone
                p = tl.exp(cap * th - lse)
                hits = tl.zeros([BLOCK], dtype=tl.float32)
                for j in tl.static_range(S):
                    hit = inv if weights is None else tl.load(weights + row * S + j).to(tl.float32)
                    hits += tl.where(cols == tl.load(targets + row * S + j), hit, 0.0)
                d = tl.where(cols == c, 0.0, wa * p / real) - hits
            else:  # w0 (g_lse p + g_t onehot(t0) + g_c onehot(copy)), g_lse = -(g_t + g_c); the other labels'
                # softmax over the real vocabulary leaves <copy> alone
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
            else:  # e5m2 for the FP8 GEMMs, times the static scale (saturating, as torchao casts); same row stride
                q = tl.clamp(g * tl.load(g_scale), -57344.0, 57344.0).to(tl.float8e5)
                tl.store(grad8 + row.to(tl.int64) * stride + cols, q, mask=cols < V)


@triton.jit
def _transpose_kernel(X, Y, M, N, BM: tl.constexpr, BN: tl.constexpr):
    """Y [N, M] = X [M, N]^T, bytes (an FP8 matrix as uint8): the weight-gradient GEMM wants the token dim contiguous,
    and cuBLASLt's FP8 GEMMs take no other layout. 3.6x faster than torch's transposing copy on the 5090."""
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    x = tl.load(X + rm[:, None].to(tl.int64) * N + rn[None, :], mask=(rm[:, None] < M) & (rn[None, :] < N))
    tl.store(Y + rn[:, None].to(tl.int64) * M + rm[None, :], tl.trans(x), mask=(rn[:, None] < N) & (rm[None, :] < M))


class LinearSoftcapCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, weight, targets, cap, chunk, need_grad, accumulate, weights, row_weights, gamma, factor_out,
                candidates, gamma_norm, fp8, fp8_weight, copy, p_copy, a_sink):
        n = h.shape[0]
        targets = targets.reshape(n, -1).contiguous()  # the kernel reads rows of S labels: a strided view would misread
        w = weight
        col = None if copy is None else torch.full((1,), copy, device=h.device)  # CPLM: <copy>'s column, on the device
        if candidates is not None:  # sampled softmax: the candidates' rows are the vocabulary, a label its position
            pos = torch.searchsorted(candidates, targets.to(candidates.dtype)).clamp_(max=len(candidates) - 1)
            targets = torch.where(candidates[pos] == targets, pos, -1)  # an empty slot (or a stray label) is -1
            w = weight.index_select(0, candidates)
            if col is not None:  # a different column every step; a device-side check, as a wrong one fails silently
                col = torch.searchsorted(candidates, col).clamp_(max=len(candidates) - 1)
                torch._assert_async(candidates[col] == copy, "<copy> must be one of the candidates")  # [col[0]]: a sync
        d_copy = d_sink = None
        if p_copy is not None and need_grad:
            d_copy, d_sink = torch.empty(n, device=h.device), torch.empty(n, device=h.device)
        V = w.shape[0]
        weights = None if weights is None else weights.reshape(n, -1).contiguous()
        g8 = g_scale = None  # the FP8 head's e5m2 dlogits and their scale
        if fp8:
            assert candidates is None and n % 16 == 0 and chunk % 16 == 0, "FP8 head: full softmax, rows in 16s"
            w8, w8t, w_inv = _quantize_weight(weight.detach()) if fp8_weight is None else fp8_weight
            hs = fp8_scale(h, E4M3)  # per call, from the amax
            h8, h_inv = fp8_cast(h, hs, E4M3), hs.reciprocal()
            h8t = h8.t().contiguous()  # [d, n]: the weight-gradient GEMM's operand, token dim contiguous
            # |dlogits| <= |p - y| <= 1 (the label mass with weights), the softcap's slope <= 1, times the row's
            # multipliers, over n: a bound that holds before any gradient exists, so pass 2 writes e5m2 directly
            bound = torch.full((), 1.0 / n, device=h.device)
            if weights is not None:
                bound = bound * weights.abs().sum(1).max().clamp(min=1)
            if row_weights is not None:
                bound = bound * row_weights.abs().max()
            if gamma > 0:
                bound = bound * (1 + math.log(V)) ** gamma  # (1 + H)^gamma with H <= log V
            if p_copy is not None:
                bound = bound * 2  # the mixture's dlogits: at most 2 per unit of slot 0's weight
            g_inv = bound.clamp(min=1e-30) / torch.finfo(E5M2).max
            g_scale = g_inv.reciprocal()
            if need_grad:
                g8 = torch.empty(min(chunk, n), V, device=h.device, dtype=E5M2)
                g8t = torch.empty(V * min(chunk, n), device=h.device, dtype=E5M2)
                gw_part = torch.empty(V, h.shape[1], device=h.device, dtype=torch.float32) if n > chunk else None
        else:
            w = w.to(h.dtype)
        factors = None  # entropy weighting off
        if gamma:
            factors = torch.empty(n, device=h.device, dtype=torch.float32) if factor_out is None else factor_out
        elif factor_out is not None:
            factor_out.fill_(1.0)  # (1 + H)^0
        losses = torch.empty(n, device=h.device, dtype=torch.float32)
        grad_h = torch.empty_like(h) if need_grad else None
        grad_w = torch.empty(V, h.shape[1], device=h.device, dtype=torch.float32) if need_grad else None
        logits = torch.empty(min(chunk, n), V, device=h.device, dtype=h.dtype)  # one [c, V] buffer for every chunk
        for s in range(0, n, chunk):
            hc = h[s: s + chunk]
            c = hc.shape[0]
            lc = logits[:c]
            if fp8:  # fast accumulation in the forward GEMM only, as torchao
                torch._scaled_mm(h8[s: s + chunk], w8.t(), scale_a=h_inv, scale_b=w_inv, out_dtype=h.dtype,
                                 use_fast_accum=True, out=lc)
            else:
                torch.mm(hc, w.T, out=lc)
            rows = [x if x is None else x[s: s + chunk] for x in (targets, weights, row_weights, factors, losses)]
            mix = [x if x is None else x[s: s + chunk] for x in (p_copy, a_sink, d_copy, d_sink)]
            # a few programs per SM, each taking rows in turn: a row's second pass then mostly hits L2. Per row the
            # same code and launch shape as one program per row, so the same bits
            _softcap_ce_kernel[(min(c, CE_PROGRAMS_PER_SM * _sms(h.device)),)](
                lc, lc.stride(0), *rows, None if g8 is None else g8[:c], g_scale, col, *mix, c, V, cap, 1.0 / n, gamma,
                S=targets.shape[1], WRITE_GRAD=need_grad, BLOCK=4096, num_warps=8)
            if need_grad and fp8:
                torch._scaled_mm(g8[:c], w8t.t(), scale_a=g_inv, scale_b=w_inv, out_dtype=h.dtype,
                                 out=grad_h[s: s + chunk])
                gt = g8t[: V * c].view(V, c)
                _transpose_kernel[(triton.cdiv(c, 64), triton.cdiv(V, 64))](g8[:c].view(torch.uint8),
                                                                            gt.view(torch.uint8), c, V, BM=64, BN=64)
                # no beta in torch._scaled_mm: each chunk's product is summed into the fp32 gradient by an add
                torch._scaled_mm(gt, h8t[:, s: s + chunk].t(), scale_a=g_inv, scale_b=h_inv, out_dtype=torch.float32,
                                 out=grad_w if s == 0 else gw_part)
                if s:
                    grad_w.add_(gw_part)
            elif need_grad:
                torch.mm(lc, w, out=grad_h[s: s + chunk])
                # fp32 accumulation inside the GEMM (beta=1 after the first chunk): no bf16 rounding per chunk, no
                # separate cast and add
                if s == 0:
                    torch.mm(lc.T, hc, out_dtype=torch.float32, out=grad_w)
                else:
                    torch.addmm(grad_w, lc.T, hc, out_dtype=torch.float32, out=grad_w)
        ctx.save_for_backward(grad_h, grad_w, d_copy, d_sink)
        ctx.weight = weight if accumulate else None
        ctx.candidates, ctx.weight_shape = candidates, weight.shape
        loss, ctx.norm = losses.mean(), None
        if gamma_norm and gamma:  # MiLe normalized: over the mean factor of the rows with a label (a constant)
            has = (targets >= 0).any(1)
            ctx.norm = (factors * has).sum() / has.sum().clamp(min=1)
            loss = loss / ctx.norm
        return loss

    @staticmethod
    def backward(ctx, grad_out):
        grad_h, grad_w, d_copy, d_sink = ctx.saved_tensors  # scaled in place: no new [V, d] fp32 buffer
        w, cand = ctx.weight, ctx.candidates
        if ctx.norm is not None:  # gamma_norm: every gradient over the mean factor, in the same in-place scaling
            grad_out = grad_out / ctx.norm
        # targets, cap, chunk, need_grad, accumulate, the eight options and copy; then p_copy's and a_sink's gradients
        rest = (None,) * 14 + ((None, None) if d_copy is None else (d_copy.mul_(grad_out), d_sink.mul_(grad_out)))
        grad_h = grad_h.mul_(grad_out.to(grad_h.dtype))
        if cand is not None:  # sampled softmax: the candidates' rows (unique) of a dense gradient, zero elsewhere
            grad_w = grad_w.mul_(grad_out)
            if w is None:
                return grad_h, grad_w.new_zeros(ctx.weight_shape).index_copy_(0, cand, grad_w), *rest
            if w.grad is None:
                w.grad = grad_w.new_zeros(w.shape)
            w.grad.index_add_(0, cand, grad_w)
            return grad_h, None, *rest
        if w is None:
            return grad_h, grad_w.mul_(grad_out), *rest
        if w.grad is None:  # accumulate: scale and add into .grad in one pass, instead of a scale and then an add
            w.grad = grad_w.mul_(grad_out)
        else:
            w.grad.addcmul_(grad_w, grad_out)
        return grad_h, None, *rest


CE_PROGRAMS_PER_SM = 2  # 0.74 ms per 4096 rows at rung B, vs 0.90 with one program per row (1, 3, 4: 0.84-0.90)


@functools.cache
def _sms(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


def linear_softcap_ce(h, weight, targets, cap, chunk=4096, accumulate=False, weights=None, row_weights=None, gamma=0.0,
                      factor_out=None, candidates=None, gamma_norm=False, fp8=False, fp8_weight=None, copy=None,
                      p_copy=None, a_sink=None):
    """mean(cross_entropy(cap * tanh((h @ weight.T) / cap), targets)) without materializing the logits. targets: [N]
    or [N, S]; weights [N, S], row_weights [N] (fp32) and gamma as in the module docstring. chunk: tokens per GEMM; it
    sets the GEMMs' split and the fp32 accumulation order, so changing it changes the bits of the gradients.
    accumulate: add the weight's gradient straight into weight.grad (then torch.autograd.grad() does not see it).
    factor_out: a contiguous [N] fp32 tensor that receives each row's (1 + H)^gamma (ones when gamma is 0), e.g. to
    normalize the loss by their mean. candidates: sorted unique int64 vocabulary ids [P] on h's device, for a sampled
    softmax over those rows (sampled_candidates). Every label must be one of them: that is the caller's to ensure, and
    is not checked (a label outside them drops out like an empty slot). gamma_norm: divide the loss and both gradients
    by the mean (1 + H)^gamma over the rows with a label, so MiLe reweights tokens without scaling the loss against the
    others. fp8: the FP8 head of the module docstring (full softmax; N and chunk multiples of 16); fp8_weight: its
    (e4m3 weight, e4m3 transpose, inverse scale) from kernels.fp8._quantize_weight(weight.detach()), cached by the
    caller until the next optimizer step (quantized here when None). copy: CPLM's <copy> id (one of the candidates,
    and that is checked on the device), with the pointer's p_copy and a_sink [N] fp32 (kernels/copy.py), which get
    gradients, or without them (the mixture off): the module docstring's copy-pointer mixture."""
    need_grad = torch.is_grad_enabled() and (h.requires_grad or weight.requires_grad)
    # The head's GEMMs are never tuned (chrysalis.model.tune_gemms): TunableOp held 2-8 GB more at a new head shape,
    # at the activation peak (copies of the [4096, V] output), and its picks ran the FP8 and sampled heads no faster
    tuning = h.is_cuda and torch.cuda.tunable.tuning_is_enabled()
    if tuning:
        torch.cuda.tunable.tuning_enable(False)
    try:
        return LinearSoftcapCE.apply(h, weight, targets, cap, chunk, need_grad, accumulate and weight.requires_grad,
                                     weights, row_weights, float(gamma), factor_out, candidates, gamma_norm, fp8,
                                     fp8_weight, copy, p_copy, a_sink)
    finally:
        if tuning:
            torch.cuda.tunable.tuning_enable(True)


NEGATIVE_STRIDE = 20011  # modded-nanogpt's; prime, so k * stride mod V permutes any vocabulary it doesn't divide
SIZES = 4096  # candidate sets come in multiples of this: a few GEMM shapes a phase, not one per batch, for TunableOp
# (each new shape tunes, holding copies of the [4096, P] output) and for CUDA graphs (one capture per shape)


def sampled_candidates(targets, vocab, count, step):
    """Candidates for a sampled softmax, after modded-nanogpt's builder (track_1_short/sampled_softmax.py, ANVIL2's
    record): every valid label of targets (all slots) plus negatives from a stride sweep of the vocabulary (position k
    holds k * NEGATIVE_STRIDE mod vocab), sorted. Step s walks the sweep from position s * (count // 4), taking the ids
    that are not labels until the set holds count, so each step's first count // 4 positions are all candidates and
    every row is one at least once every ceil(vocab / (count // 4)) steps.
    Differences from theirs: the set is a function of the step (theirs carries the sweep's offset from step to step, so
    a resumed run would need it); every slot's label is forced in (theirs drops prefix labels outside the set); the
    sweep keeps at least count // 4 places, so a batch with more than 3/4 count distinct labels grows the set past
    count (theirs asserts the labels fit); the size is rounded up to a multiple of SIZES (theirs takes counts in
    multiples of 2048), as KD's 12 samples a position make the label count vary from batch to batch; one GPU, so no
    per-rank offsets.
    Run it on the host's copy of the targets (unique() on the GPU syncs) and move the result to the GPU."""
    assert math.gcd(NEGATIVE_STRIDE, vocab) == 1
    labels = targets[targets >= 0].long().unique()
    sweep = count // 4
    size = min(vocab, -(-max(count, len(labels) + sweep) // SIZES) * SIZES)
    k = (step * sweep + torch.arange(size, device=labels.device)) % vocab  # sweep positions
    negatives = k * NEGATIVE_STRIDE % vocab
    negatives = negatives[~torch.isin(negatives, labels)][: size - len(labels)]  # size positions hold enough
    return torch.cat([labels, negatives]).sort().values
