"""K7: fused AttnRes depth attention (Triton), the math of chrysalis.model.DepthAttn, for one or two queries:

    out_q[n] = sum_j a_qj[n] * src_j[n],   a_q[n] = softmax_j(logit_qj[n]),   logit_qj = (src_j . q) * rsqrt(mean(src_j^2) + eps)
    lse_q[n] = logsumexp_j(logit_qj[n])

A block's two AttnRes calls (before its mixer, before its MLP) attend over the same completed sources plus one
partial sum each, so one pass serves both queries and merge() folds each partial in afterwards (online softmax).
Forward reads each source once; backward reads it once more, recomputes the scores and writes its gradient
(sum_j a_j g_j = dout . out, so nothing per source is saved). The unfused version cost 16 ms of an 80 ms 512x8
micro-batch. A torch.library op, so torch.compile keeps it in-graph.

Sources: all fp32 or all bf16 (then their gradients are bf16 too), contiguous, same [N, D] shape, up to MAX_S,
passed as a device array of pointers. Scores, softmax, outputs and accumulation are fp32 either way.
"""
import torch
import triton
import triton.language as tl

MAX_S = 32


def _block(D):
    bd = triton.next_power_of_2(D)
    return max(1, 4096 // bd), bd  # rows per program, padded width: 4k fp32 values per tile (tuned on the 5090)


@triton.jit
def _depth_attn_fwd_kernel(PTRS, Q, OUT, LSE, N, D, eps, S: tl.constexpr, NQ: tl.constexpr, BF16: tl.constexpr,
                BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    cols = tl.arange(0, BLOCK_D)
    rm, cm = rows < N, cols < D
    mask = rm[:, None] & cm[None, :]
    offs = rows[:, None].to(tl.int64) * D + cols[None, :]
    q1 = tl.load(Q + cols, mask=cm, other=0.0)
    m1 = tl.full((BLOCK_N,), float("-inf"), tl.float32)
    l1 = tl.zeros((BLOCK_N,), tl.float32)
    acc1 = tl.zeros((BLOCK_N, BLOCK_D), tl.float32)
    if NQ == 2:
        q2 = tl.load(Q + D + cols, mask=cm, other=0.0)
        m2 = tl.full((BLOCK_N,), float("-inf"), tl.float32)
        l2 = tl.zeros((BLOCK_N,), tl.float32)
        acc2 = tl.zeros((BLOCK_N, BLOCK_D), tl.float32)
    for j in tl.static_range(S):
        x = tl.load(tl.load(PTRS + j).to(tl.pointer_type(tl.bfloat16 if BF16 else tl.float32)) + offs,
                    mask=mask, other=0.0).to(tl.float32)
        r = tl.rsqrt(tl.sum(x * x, 1) / D + eps)
        logit = tl.sum(x * q1[None, :], 1) * r
        m_new = tl.maximum(m1, logit)
        scale, p = tl.exp(m1 - m_new), tl.exp(logit - m_new)
        acc1 = acc1 * scale[:, None] + p[:, None] * x
        l1 = l1 * scale + p
        m1 = m_new
        if NQ == 2:
            logit = tl.sum(x * q2[None, :], 1) * r
            m_new = tl.maximum(m2, logit)
            scale, p = tl.exp(m2 - m_new), tl.exp(logit - m_new)
            acc2 = acc2 * scale[:, None] + p[:, None] * x
            l2 = l2 * scale + p
            m2 = m_new
    tl.store(OUT + offs, acc1 / l1[:, None], mask=mask)
    tl.store(LSE + rows, m1 + tl.log(l1), mask=rm)
    if NQ == 2:
        tl.store(OUT + N * D + offs, acc2 / l2[:, None], mask=mask)
        tl.store(LSE + N + rows, m2 + tl.log(l2), mask=rm)


@triton.jit
def _depth_attn_bwd_kernel(PTRS, GPTRS, Q, OUT, DOUT, LSE, DLSE, DQP, N, D, eps, S: tl.constexpr, NQ: tl.constexpr,
                BF16: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    """d logit_qj = a_qj (dout_q . src_j - dout_q . out_q + dlse_q); d src_j = sum_q a_qj dout_q + d logit_qj dlogit/dsrc."""
    pid = tl.program_id(0)
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    cols = tl.arange(0, BLOCK_D)
    rm, cm = rows < N, cols < D
    mask = rm[:, None] & cm[None, :]
    offs = rows[:, None].to(tl.int64) * D + cols[None, :]
    q1 = tl.load(Q + cols, mask=cm, other=0.0)
    do1 = tl.load(DOUT + offs, mask=mask, other=0.0)
    c1 = tl.load(DLSE + rows, mask=rm, other=0.0) - tl.sum(do1 * tl.load(OUT + offs, mask=mask, other=0.0), 1)
    lse1 = tl.load(LSE + rows, mask=rm, other=0.0)
    dq1 = tl.zeros((BLOCK_D,), tl.float32)
    if NQ == 2:
        q2 = tl.load(Q + D + cols, mask=cm, other=0.0)
        do2 = tl.load(DOUT + N * D + offs, mask=mask, other=0.0)
        c2 = tl.load(DLSE + N + rows, mask=rm, other=0.0) - tl.sum(do2 * tl.load(OUT + N * D + offs, mask=mask, other=0.0), 1)
        lse2 = tl.load(LSE + N + rows, mask=rm, other=0.0)
        dq2 = tl.zeros((BLOCK_D,), tl.float32)
    ptr_t = tl.pointer_type(tl.bfloat16 if BF16 else tl.float32)
    for j in tl.static_range(S):
        x = tl.load(tl.load(PTRS + j).to(ptr_t) + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.rsqrt(tl.sum(x * x, 1) / D + eps)
        rx = (r * r * r / D)[:, None] * x  # logit = (x . q) r(x), dr/dx = -r^3 x / D
        s = tl.sum(x * q1[None, :], 1)
        a = tl.exp(s * r - lse1)
        dl = a * (tl.sum(do1 * x, 1) + c1)
        dx = a[:, None] * do1 + dl[:, None] * (q1[None, :] * r[:, None] - s[:, None] * rx)
        dq1 += tl.sum(dl[:, None] * r[:, None] * x, 0)
        if NQ == 2:
            s = tl.sum(x * q2[None, :], 1)
            a = tl.exp(s * r - lse2)
            dl = a * (tl.sum(do2 * x, 1) + c2)
            dx += a[:, None] * do2 + dl[:, None] * (q2[None, :] * r[:, None] - s[:, None] * rx)
            dq2 += tl.sum(dl[:, None] * r[:, None] * x, 0)
        g_ptr = tl.load(GPTRS + j).to(ptr_t)
        tl.store(g_ptr + offs, dx.to(g_ptr.dtype.element_ty), mask=mask)
    tl.store(DQP + pid.to(tl.int64) * NQ * D + cols, dq1, mask=cm)
    if NQ == 2:
        tl.store(DQP + pid.to(tl.int64) * NQ * D + D + cols, dq2, mask=cm)


def _ptrs(tensors, device):
    """Device array of data pointers, copied asynchronously (a plain torch.tensor(..., device=cuda) would sync)."""
    return torch.tensor([t.data_ptr() for t in tensors], dtype=torch.int64).pin_memory().to(device, non_blocking=True)


@torch.library.custom_op("chrysalis::depth_attn", mutates_args=())
def _depth_attn(sources: list[torch.Tensor], qs: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    (N, D), NQ = sources[0].shape, qs.shape[0]
    out = torch.empty(NQ, N, D, device=qs.device, dtype=torch.float32)
    lse = torch.empty(NQ, N, device=qs.device, dtype=torch.float32)
    bn, bd = _block(D)
    _depth_attn_fwd_kernel[(triton.cdiv(N, bn),)](_ptrs(sources, qs.device), qs, out, lse, N, D, eps,
                                       S=len(sources), NQ=NQ, BF16=sources[0].dtype == torch.bfloat16,
                                       BLOCK_N=bn, BLOCK_D=bd, num_warps=8)
    return out, lse


@_depth_attn.register_fake
def _(sources, qs, eps):
    (N, D), NQ = sources[0].shape, qs.shape[0]
    return qs.new_empty(NQ, N, D, dtype=torch.float32), qs.new_empty(NQ, N, dtype=torch.float32)  # fp32 for any source dtype


@torch.library.custom_op("chrysalis::depth_attn_bwd", mutates_args=())
def _depth_attn_bwd(sources: list[torch.Tensor], qs: torch.Tensor, out: torch.Tensor, lse: torch.Tensor,
                    dout: torch.Tensor, dlse: torch.Tensor, eps: float) -> list[torch.Tensor]:
    """[dqs, dsrc_0, dsrc_1, ...]"""
    (N, D), NQ = sources[0].shape, qs.shape[0]
    bn, bd = _block(D)
    grid = triton.cdiv(N, bn)
    grads = [torch.empty_like(s) for s in sources]
    dq_part = torch.empty(grid, NQ, D, device=qs.device, dtype=torch.float32)
    _depth_attn_bwd_kernel[(grid,)](_ptrs(sources, qs.device), _ptrs(grads, qs.device), qs, out, dout, lse, dlse, dq_part,
                         N, D, eps, S=len(sources), NQ=NQ, BF16=sources[0].dtype == torch.bfloat16,
                         BLOCK_N=bn, BLOCK_D=bd, num_warps=8)
    return [dq_part.sum(0)] + grads


@_depth_attn_bwd.register_fake
def _(sources, qs, out, lse, dout, dlse, eps):
    return [qs.new_empty(qs.shape)] + [s.new_empty(s.shape) for s in sources]


def _setup(ctx, inputs, output):
    sources, qs, eps = inputs
    ctx.save_for_backward(qs, *output, *sources)
    ctx.eps = eps


def _backward(ctx, dout, dlse):
    qs, out, lse, *sources = ctx.saved_tensors
    dout = torch.zeros_like(out) if dout is None else dout.float().contiguous()
    dlse = torch.zeros_like(lse) if dlse is None else dlse.float().contiguous()
    g = _depth_attn_bwd(sources, qs, out, lse, dout, dlse, ctx.eps)
    return g[1:], g[0], None


_depth_attn.register_autograd(_backward, setup_context=_setup)


def reference(sources, qs, eps=1e-6):
    """The same outputs in fp32 PyTorch: (out [NQ, N, D], lse [NQ, N])."""
    x = [s.float() for s in sources]
    r = [torch.rsqrt(s.pow(2).mean(-1) + eps) for s in x]
    outs, lses = [], []
    for q in qs.float():
        scores = torch.stack([(s @ q) * ri for s, ri in zip(x, r)])
        a = scores.softmax(0)
        outs.append(sum(a[i, :, None] * s for i, s in enumerate(x)))
        lses.append(scores.logsumexp(0))
    return torch.stack(outs), torch.stack(lses)


def depth_attn(sources, qs, eps=1e-6):
    """sources: list of [N, D] tensors; qs: [NQ, D] pseudo-queries (NQ = 1 or 2, already scaled by the norm gain).
    Returns (out [NQ, N, D], lse [NQ, N]) in fp32: K7 on CUDA, the PyTorch math elsewhere."""
    if not sources[0].is_cuda or len(sources) > MAX_S:
        return reference(sources, qs, eps)
    dt = torch.bfloat16 if all(s.dtype == torch.bfloat16 for s in sources) else torch.float32
    return _depth_attn([s.to(dt).contiguous() for s in sources], qs.float().contiguous(), eps)


def merge(out, lse, partial, q, eps=1e-6):
    """Depth attention over (the sources behind out/lse) + [partial]: fold one more source into the softmax."""
    p = partial.float()
    lp = (p @ q) * torch.rsqrt(p.pow(2).mean(-1) + eps)
    m = torch.maximum(lse, lp)
    wa, wb = torch.exp(lse - m), torch.exp(lp - m)
    return (out * wa[:, None] + p * wb[:, None]) / (wa + wb)[:, None]
