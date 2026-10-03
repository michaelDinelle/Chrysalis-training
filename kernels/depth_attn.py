"""K7: fused AttnRes depth attention (Triton), the math of chrysalis.model.DepthAttn, for one or two queries:

    out_q[n] = sum_j a_qj[n] * src_j[n],   a_q[n] = softmax_j(logit_qj[n]),   logit_qj = (src_j . q) * rsqrt(mean(src_j^2) + eps)
    lse_q[n] = logsumexp_j(logit_qj[n])

A block's two AttnRes calls (before its mixer, before its MLP) attend over the same completed sources plus one
partial sum each, so one pass serves both queries and merge() folds each partial in afterwards (online softmax).

Every block attends over every earlier source, so a source's gradient sums one contribution per later call. Autograd
would add those up with a separate add per contribution (3.5 ms of a 156 ms micro-batch at 768x12). Instead each call
passes its sources through as outputs and the next call takes those, so every source has exactly one consumer: the
backward adds the later calls' gradient for a source to its own contribution as it writes it, rounded exactly as
autograd's add would round it (bitwise the same gradients).

Forward reads each source once. Backward reads each source twice: once to recompute the forward's output (from L2;
saving it would cost 100 MB per call at 768 wide), once for its gradient (sum_j a_j g_j = dout . out, so nothing per
source is saved). The unfused version cost 16 ms of an 80 ms 512x8 micro-batch.

Sources: all fp32 or all bf16 (then their gradients are bf16 too), contiguous, same [N, D] shape, passed as a device
array of pointers. Scores, softmax, outputs and accumulation are fp32 either way.
"""
import torch
import triton
import triton.language as tl

from kernels.reference import depth_attn as reference, merge  # noqa: F401  (merge: re-exported)

MAX_S = 32


def _block(D):
    bd = triton.next_power_of_2(D)
    # rows per program, padded width: 4k fp32 values per tile, 4 warps (tuned on the 5090 at 768 wide: fwd 1.46-1.57 TB/s,
    # bwd 1.41-1.52 TB/s for 1-12 sources; 8 warps gave bwd 0.95-1.0)
    return max(1, 4096 // bd), bd


@triton.jit
def _online(x, q, m, l, acc, r):
    """One source into a query's online softmax: (m, l, acc) updated."""
    logit = tl.sum(x * q[None, :], 1) * r
    m_new = tl.maximum(m, logit)
    scale, p = tl.exp(m - m_new), tl.exp(logit - m_new)
    return m_new, l * scale + p, acc * scale[:, None] + p[:, None] * x


@triton.jit
def _forward(PTRS, Q, offs, mask, cm, N, D, S, eps, NQ: tl.constexpr, BF16: tl.constexpr,
             BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    """Online softmax over the S sources for one or two queries: (out1, lse1, out2, lse2); the second pair is the first
    when NQ == 1. Shared by the forward and the backward (which recomputes out instead of saving it), so both get the
    same bits."""
    ptr_t = tl.pointer_type(tl.bfloat16 if BF16 else tl.float32)
    q1 = tl.load(Q + tl.arange(0, BLOCK_D), mask=cm, other=0.0)
    if NQ == 2:
        q2 = tl.load(Q + D + tl.arange(0, BLOCK_D), mask=cm, other=0.0)
    else:
        q2 = q1
    m1 = tl.full((BLOCK_N,), float("-inf"), tl.float32)
    m2 = tl.full((BLOCK_N,), float("-inf"), tl.float32)
    l1 = tl.zeros((BLOCK_N,), tl.float32)
    l2 = tl.zeros((BLOCK_N,), tl.float32)
    acc1 = tl.zeros((BLOCK_N, BLOCK_D), tl.float32)
    acc2 = tl.zeros((BLOCK_N, BLOCK_D), tl.float32)
    for j in range(S):  # a loop, not unrolled: unrolled, 12 sources spilled registers (fwd 1.07 TB/s, bwd 0.64)
        x = tl.load(tl.load(PTRS + j).to(ptr_t) + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.rsqrt(tl.sum(x * x, 1) / D + eps)
        m1, l1, acc1 = _online(x, q1, m1, l1, acc1, r)
        if NQ == 2:
            m2, l2, acc2 = _online(x, q2, m2, l2, acc2, r)
    out1, lse1 = acc1 / l1[:, None], m1 + tl.log(l1)
    if NQ == 2:
        return out1, lse1, acc2 / l2[:, None], m2 + tl.log(l2)
    return out1, lse1, out1, lse1


@triton.jit
def _depth_attn_fwd_kernel(PTRS, Q, OUT1, OUT2, LSE1, LSE2, N, D, S, eps, NQ: tl.constexpr, BF16: tl.constexpr,
                           BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    cols = tl.arange(0, BLOCK_D)
    rm, cm = rows < N, cols < D
    mask = rm[:, None] & cm[None, :]
    offs = rows[:, None].to(tl.int64) * D + cols[None, :]
    out1, lse1, out2, lse2 = _forward(PTRS, Q, offs, mask, cm, N, D, S, eps, NQ, BF16, BLOCK_N, BLOCK_D)
    tl.store(OUT1 + offs, out1, mask=mask)
    tl.store(LSE1 + rows, lse1, mask=rm)
    if NQ == 2:
        tl.store(OUT2 + offs, out2, mask=mask)
        tl.store(LSE2 + rows, lse2, mask=rm)


@triton.jit
def _source_grad(x, q, r, rx, do, c, lse):
    """A source's gradient through one query, and the query's: d logit = a (dout . src - dout . out + dlse)."""
    s = tl.sum(x * q[None, :], 1)
    a = tl.exp(s * r - lse)
    dl = a * (tl.sum(do * x, 1) + c)
    return a[:, None] * do + dl[:, None] * (q[None, :] * r[:, None] - s[:, None] * rx), tl.sum(dl[:, None] * r[:, None] * x, 0)


@triton.jit
def _bwd_rows(rb, PTRS, GIN, GOUT, Q, DOUT1, DOUT2, LSE1, LSE2, DLSE1, DLSE2, N, D, S, eps, NQ: tl.constexpr,
              BF16: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    """One block of rows: every source's gradient written, the queries' gradients returned (dq1, dq2)."""
    rows = rb * BLOCK_N + tl.arange(0, BLOCK_N)
    cols = tl.arange(0, BLOCK_D)
    rm, cm = rows < N, cols < D
    mask = rm[:, None] & cm[None, :]
    offs = rows[:, None].to(tl.int64) * D + cols[None, :]
    out1, lse1, out2, lse2 = _forward(PTRS, Q, offs, mask, cm, N, D, S, eps, NQ, BF16, BLOCK_N, BLOCK_D)
    lse1 = tl.load(LSE1 + rows, mask=rm, other=0.0)  # the saved values, as the unfused backward used them
    q1 = tl.load(Q + cols, mask=cm, other=0.0)
    do1 = tl.load(DOUT1 + offs, mask=mask, other=0.0)
    c1 = tl.load(DLSE1 + rows, mask=rm, other=0.0) - tl.sum(do1 * out1, 1)
    dq1 = tl.zeros((BLOCK_D,), tl.float32)
    dq2 = tl.zeros((BLOCK_D,), tl.float32)
    if NQ == 2:
        lse2 = tl.load(LSE2 + rows, mask=rm, other=0.0)
        q2 = tl.load(Q + D + cols, mask=cm, other=0.0)
        do2 = tl.load(DOUT2 + offs, mask=mask, other=0.0)
        c2 = tl.load(DLSE2 + rows, mask=rm, other=0.0) - tl.sum(do2 * out2, 1)
    dt = tl.bfloat16 if BF16 else tl.float32
    ptr_t = tl.pointer_type(dt)
    for j in range(S):
        x = tl.load(tl.load(PTRS + j).to(ptr_t) + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.rsqrt(tl.sum(x * x, 1) / D + eps)
        rx = (r * r * r / D)[:, None] * x  # logit = (x . q) r(x), dr/dx = -r^3 x / D
        dx, dq = _source_grad(x, q1, r, rx, do1, c1, lse1)
        dq1 += dq
        if NQ == 2:
            dx2, dq = _source_grad(x, q2, r, rx, do2, c2, lse2)
            dx += dx2
            dq2 += dq
        g = dx.to(dt)
        gin = tl.load(GIN + j)
        if gin != 0:
            g = (g.to(tl.float32) + tl.load(gin.to(ptr_t) + offs, mask=mask, other=0.0).to(tl.float32)).to(dt)
        tl.store(tl.load(GOUT + j).to(ptr_t) + offs, g, mask=mask)
    return dq1, dq2


@triton.jit
def _depth_attn_bwd_kernel(PTRS, GIN, GOUT, Q, DOUT1, DOUT2, LSE1, LSE2, DLSE1, DLSE2, DQP, N, D, S, eps,
                           NQ: tl.constexpr, BF16: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    """d src_j = sum_q a_qj dout_q + d logit_qj dlogit/dsrc, plus GIN[j] (the later calls' gradient for src_j, or a null
    pointer), added the way autograd adds two gradients: each rounded to the source dtype, summed in fp32, rounded.
    Persistent: a few programs per SM, each over every grid-th block of rows, summing its query gradients in registers,
    so the per-program partial sums are a few MB, not one row per block (25 MB at 16k x 768, written and read again)."""
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    dq1 = tl.zeros((BLOCK_D,), tl.float32)
    dq2 = tl.zeros((BLOCK_D,), tl.float32)
    for rb in range(pid, tl.cdiv(N, BLOCK_N), tl.num_programs(0)):
        a1, a2 = _bwd_rows(rb, PTRS, GIN, GOUT, Q, DOUT1, DOUT2, LSE1, LSE2, DLSE1, DLSE2, N, D, S, eps, NQ, BF16,
                           BLOCK_N, BLOCK_D)
        dq1 += a1
        dq2 += a2
    tl.store(DQP + pid.to(tl.int64) * NQ * D + cols, dq1, mask=cols < D)
    if NQ == 2:
        tl.store(DQP + pid.to(tl.int64) * NQ * D + D + cols, dq2, mask=cols < D)


def _ptrs(tensors, device):
    """Device array of data pointers (0 for None), copied asynchronously (a plain torch.tensor(..., device=cuda) would
    sync)."""
    return torch.tensor([0 if t is None else t.data_ptr() for t in tensors], dtype=torch.int64).pin_memory().to(
        device, non_blocking=True)


def _launch_forward(qs, eps, sources):
    """The K7 forward launch: (out, lse), a list of NQ fp32 tensors each. Each row is one program's sequential sum, so a
    second launch on the same inputs gives the same bits (recompute_outputs)."""
    (N, D), NQ = sources[0].shape, qs.shape[0]
    out = [torch.empty(N, D, device=qs.device, dtype=torch.float32) for _ in range(NQ)]
    lse = [torch.empty(N, device=qs.device, dtype=torch.float32) for _ in range(NQ)]
    bn, bd = _block(D)
    _depth_attn_fwd_kernel[(triton.cdiv(N, bn),)](_ptrs(sources, qs.device), qs, out[0], out[-1], lse[0], lse[-1],
                                                  N, D, len(sources), eps, NQ=NQ, BF16=sources[0].dtype == torch.bfloat16,
                                                  BLOCK_N=bn, BLOCK_D=bd, num_warps=4)
    return out, lse


@torch.no_grad()
def recompute_outputs(sources, qs, eps=1e-6):
    """depth_attn's `out` again, bit for bit, without autograd: sources as depth_attn passed them through, qs as given
    to it. For a consumer that drops `out` after its forward and asks for it in its backward (Model.trunk,
    recompute_depth)."""
    return _launch_forward(qs.float().contiguous(), eps, sources)[0]


class _DepthAttn(torch.autograd.Function):
    """(out_1, out_2, lse_1, lse_2, *sources) for two queries, (out_1, lse_1, *sources) for one: separate tensors, so the
    two outputs' gradients (from either side of a block's mixer) arrive separately instead of summed into one."""

    @staticmethod
    def forward(ctx, qs, eps, *sources):
        out, lse = _launch_forward(qs, eps, sources)
        ctx.save_for_backward(qs, *lse, *sources)
        ctx.eps = eps
        ctx.set_materialize_grads(False)
        return (*out, *lse, *sources)  # the sources pass through: the next call takes these, so they have one consumer

    @staticmethod
    def backward(ctx, *grads_in):
        qs, *saved = ctx.saved_tensors
        NQ = qs.shape[0]
        lse, sources = saved[:NQ], saved[NQ:]
        (N, D) = sources[0].shape
        dout = [torch.zeros(N, D, device=qs.device) if g is None else g.float().contiguous() for g in grads_in[:NQ]]
        dlse = [torch.zeros(N, device=qs.device) if g is None else g.float().contiguous() for g in grads_in[NQ:2 * NQ]]
        gin = [None if g is None else g.to(s.dtype).contiguous() for g, s in zip(grads_in[2 * NQ:], sources)]
        grads = [torch.empty_like(s) for s in sources]
        bn, bd = _block(D)
        grid = min(triton.cdiv(N, bn), 4 * torch.cuda.get_device_properties(qs.device).multi_processor_count)
        dq_part = torch.empty(grid, NQ, D, device=qs.device, dtype=torch.float32)
        S, p = len(sources), _ptrs([*sources, *gin, *grads], qs.device)  # one copy for the three pointer arrays
        _depth_attn_bwd_kernel[(grid,)](p, p[S:], p[2 * S:], qs, dout[0], dout[-1], lse[0], lse[-1], dlse[0], dlse[-1],
                                        dq_part, N, D, S, ctx.eps, NQ=NQ, BF16=sources[0].dtype == torch.bfloat16,
                                        BLOCK_N=bn, BLOCK_D=bd, num_warps=4)
        return (dq_part.sum(0), None, *grads)


def depth_attn(sources, qs, eps=1e-6):
    """sources: list of [N, D] tensors; qs: [NQ, D] pseudo-queries (NQ = 1 or 2, already scaled by the norm gain).
    Returns (out, lse, sources passed through): out[q] [N, D] and lse[q] [N] in fp32, for each query q; give the passed
    sources, not the originals, to the next call over them, so their gradients accumulate in the kernel. K7 on CUDA,
    the PyTorch math elsewhere."""
    if not sources[0].is_cuda or len(sources) > MAX_S:
        return (*reference(sources, qs, eps), sources)
    dt = torch.bfloat16 if all(s.dtype == torch.bfloat16 for s in sources) else torch.float32
    NQ = qs.shape[0]
    res = _DepthAttn.apply(qs.float().contiguous(), eps, *[s.to(dt).contiguous() for s in sources])
    return res[:NQ], res[NQ:2 * NQ], list(res[2 * NQ:])
