"""K1: fused LM head + logit softcap + cross-entropy (ROADMAP.md §5).

The full [N, V] logits tensor never exists. Tokens go through in chunks: a cuBLAS GEMM makes one chunk of bf16
logits, one Triton program per row applies the softcap, takes an online log-sum-exp, writes the loss, then overwrites
the logits with d(loss)/d(logits); two more GEMMs turn that into the input and weight gradients. Gradients are
computed in the forward pass (the loss is the last op), and the weight gradient is accumulated in fp32
(Nemotron 3 Ultra diverged when this was bf16; research/05).

Targets may be [N, S]: S labels per position (token superposition's next bag of tokens, research/10), each row's loss
the mean of its labels' cross-entropies, -1 marking an empty slot (a row with none adds zero loss and gradient).

Profiled on the 5090 at rung A: the unfused path was ~45% of a micro-batch and OOMed rung C at 16k tokens.
Portable: a streaming kernel with no shared-memory tiling, so the same code runs on sm_120, sm_90 and sm_100.
"""
import functools

import torch
import triton
import triton.language as tl

from kernels.reference import linear_softcap_ce as reference  # noqa: F401  (tests)


@triton.jit
def _tanh(x):
    return 1.0 - 2.0 / (tl.exp(2.0 * x) + 1.0)  # saturates cleanly at +-1 for large |x|


@triton.jit
def _softcap_ce_kernel(logits, stride, targets, losses, R, V, cap, grad_scale,
                       S: tl.constexpr, WRITE_GRAD: tl.constexpr, BLOCK: tl.constexpr):
    for row in range(tl.program_id(0), R, tl.num_programs(0)):  # rows in turn: fewer in flight, so pass 2 hits L2
        _softcap_ce_row(logits, stride, targets, losses, row, V, cap, grad_scale, S, WRITE_GRAD, BLOCK)


@triton.jit
def _softcap_ce_row(logits, stride, targets, losses, row, V, cap, grad_scale,
                    S: tl.constexpr, WRITE_GRAD: tl.constexpr, BLOCK: tl.constexpr):
    ptr = logits + row.to(tl.int64) * stride
    m = -float("inf")
    s = 0.0
    for start in range(0, V, BLOCK):  # pass 1: online log-sum-exp of the capped logits
        cols = start + tl.arange(0, BLOCK)
        z = cap * _tanh(tl.load(ptr + cols, mask=cols < V, other=0.0).to(tl.float32) / cap)
        z = tl.where(cols < V, z, -float("inf"))
        m_new = tl.maximum(m, tl.max(z, 0))
        s = s * tl.exp(m - m_new) + tl.sum(tl.exp(z - m_new), 0)
        m = m_new
    lse = m + tl.log(s)
    z_t = 0.0
    count = 0.0
    for j in tl.static_range(S):  # the labels' capped logits (an empty slot, -1, reads column 0 and is dropped)
        t = tl.load(targets + row * S + j)
        z_t += tl.where(t >= 0, cap * _tanh(tl.load(ptr + tl.maximum(t, 0)).to(tl.float32) / cap), 0.0)
        count += tl.where(t >= 0, 1.0, 0.0)
    inv = tl.where(count > 0, 1.0 / tl.maximum(count, 1.0), 0.0)
    tl.store(losses + row, tl.where(count > 0, lse - z_t * inv, 0.0))
    if WRITE_GRAD:
        for start in range(0, V, BLOCK):  # pass 2: overwrite logits with dloss/dlogits
            cols = start + tl.arange(0, BLOCK)
            y = tl.load(ptr + cols, mask=cols < V, other=0.0).to(tl.float32) / cap
            th = _tanh(y)
            hits = tl.zeros([BLOCK], dtype=tl.float32)
            for j in tl.static_range(S):
                hits += tl.where(cols == tl.load(targets + row * S + j), 1.0, 0.0)
            p = tl.where(count > 0, tl.exp(cap * th - lse), 0.0)
            g = (p - hits * inv) * (1.0 - th * th) * grad_scale
            tl.store(ptr + cols, g.to(logits.dtype.element_ty), mask=cols < V)


class LinearSoftcapCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, weight, targets, cap, chunk, need_grad, accumulate):
        n, V = h.shape[0], weight.shape[0]
        targets = targets.reshape(n, -1)
        w = weight.to(h.dtype)
        losses = torch.empty(n, device=h.device, dtype=torch.float32)
        grad_h = torch.empty_like(h) if need_grad else None
        grad_w = torch.empty(V, h.shape[1], device=h.device, dtype=torch.float32) if need_grad else None
        logits = torch.empty(min(chunk, n), V, device=h.device, dtype=h.dtype)  # one [c, V] buffer for every chunk
        for s in range(0, n, chunk):
            hc = h[s: s + chunk]
            lc = logits[: hc.shape[0]]
            torch.mm(hc, w.T, out=lc)
            # a few programs per SM, each taking rows in turn: a row's second pass then mostly hits L2. Per row the
            # same code and launch shape as one program per row, so the same bits
            _softcap_ce_kernel[(min(hc.shape[0], CE_PROGRAMS_PER_SM * _sms(h.device)),)](
                lc, lc.stride(0), targets[s: s + chunk], losses[s: s + chunk], hc.shape[0], V, cap, 1.0 / n,
                S=targets.shape[1], WRITE_GRAD=need_grad, BLOCK=4096, num_warps=8)
            if need_grad:
                torch.mm(lc, w, out=grad_h[s: s + chunk])
                # fp32 accumulation inside the GEMM (beta=1 after the first chunk): no bf16 rounding per chunk, no
                # separate cast and add
                if s == 0:
                    torch.mm(lc.T, hc, out_dtype=torch.float32, out=grad_w)
                else:
                    torch.addmm(grad_w, lc.T, hc, out_dtype=torch.float32, out=grad_w)
        ctx.save_for_backward(grad_h, grad_w)
        ctx.weight = weight if accumulate else None
        return losses.mean()

    @staticmethod
    def backward(ctx, grad_out):
        grad_h, grad_w = ctx.saved_tensors  # scaled in place: no new [V, d] fp32 buffer
        w = ctx.weight
        if w is None:
            return grad_h.mul_(grad_out.to(grad_h.dtype)), grad_w.mul_(grad_out), None, None, None, None, None
        if w.grad is None:  # accumulate: scale and add into .grad in one pass, instead of a scale and then an add
            w.grad = grad_w.mul_(grad_out)
        else:
            w.grad.addcmul_(grad_w, grad_out)
        return grad_h.mul_(grad_out.to(grad_h.dtype)), None, None, None, None, None, None


CE_PROGRAMS_PER_SM = 2  # 0.74 ms per 4096 rows at rung B, vs 0.90 with one program per row (1, 3, 4: 0.84-0.90)


@functools.cache
def _sms(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


def linear_softcap_ce(h, weight, targets, cap, chunk=4096, accumulate=False):
    """mean(cross_entropy(cap * tanh((h @ weight.T) / cap), targets)) without materializing the logits. targets: [N]
    or [N, S] (see the module docstring). chunk: tokens per GEMM; it sets the GEMMs' split and the fp32 accumulation
    order, so changing it changes the bits of the gradients. accumulate: add the weight's gradient straight into
    weight.grad (then torch.autograd.grad() does not see it)."""
    need_grad = torch.is_grad_enabled() and (h.requires_grad or weight.requires_grad)
    return LinearSoftcapCE.apply(h, weight, targets, cap, chunk, need_grad, accumulate and weight.requires_grad)
