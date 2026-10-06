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

dar_attn, dar_layer, dar_read2: Dual Attention Residuals' two-stream version, with the branches' reads fused in (below).
"""
import torch
import triton
import triton.language as tl

from kernels.reference import (dar_attn as dar_reference, dar_layer as dar_layer_reference,
                               dar_read2 as dar_read2_reference, dar_write as dar_write_reference,
                               depth_attn as reference)
from kernels.reference import merge  # noqa: F401  (re-exported)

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


# Dual Attention Residuals (arXiv 2607.18730): K7 over stream pairs, with the branches' reads fused in. A source is
# [N, 2, D] (row n: stream 0, then stream 1). Output stream j reads the sources' stream j, keyed by RMSNorm of their
# stream 1 - j; each block has two query pairs, its mixer's and its MLP's. Per block:
#   dar_layer: one pass over the sources for both query pairs; the mixer's attended pair goes straight into its read
#     (kernels/reference.dar_read: the mixer's input x and write gates beta), never to memory; the MLP pair's is out_1.
#   dar_read2, after the mixer: its write (the partial pair p, from its output u and beta), out_1 with p folded in
#     (dar_merge), the MLP's read of that, and p's keep rho (dar_keep), one pass over the rows.
#   dar_write, after the MLP: the layer's output pair, p kept by rho plus the MLP's write (one pass each way).
# p is never in memory: both make it again from u and beta (and Engram's y), which the block keeps anyway.
# Backwards recompute instead of saving: dar_layer's reads each source twice (its pass, then its gradient) and keeps
# only the log-sum-exps and each source's logits and norms (32 bytes a row: the backward sums nothing over a row that
# the forward summed); dar_read2's needs out_1, which it saves. out_1 and the reads' outputs x (the norms' inputs) are
# in the block's dtype, bf16 under autocast, as its other activations (50 MB and 25 MB a block at 768 x 16k).
# Parameter gradients sum per program in registers (deterministic, as K7's dq).


# One row (its two streams) per program step at 768 wide (the history passes four at 384: _rows), 4 warps, the
# backwards on 2 programs per SM (tuned on the 5090 at 768 wide, 16k rows, 12 sources, the later calls' gradients in:
# forward 0.50 ms, K7's 0.25; backward 1.46 ms, K7's 0.73: both at K7's bytes per second. dar_read2 0.12 and 0.21 ms,
# dar_write 0.05 and 0.10. Two rows per step spilled registers, 8 warps tripled the backward's time: each row's sums
# cross warps.)
_SMS = torch.cuda.get_device_properties(0).multi_processor_count if torch.cuda.is_available() else 1


def _rows(D):
    """Rows per program step of the history passes (dar_attn, dar_layer): one at 768 wide; four at 384, in masked
    512-wide tiles (dar_layer's forward + backward over 12 sources: 1.18 ms, 1.23 at one row, 1.30 at two)."""
    return 4 if triton.next_power_of_2(D) <= 512 else 1


def _programs(n):
    """Programs for a persistent backward over n row blocks."""
    return min(n, 2 * _SMS)


@triton.jit
def _dar_online(logit, xv, m, l, acc):
    """One source into one output stream's online softmax: its logit, its value xv."""
    m_new = tl.maximum(m, logit)
    scale, p = tl.exp(m - m_new), tl.exp(logit - m_new)
    return m_new, l * scale + p, acc * scale[:, None] + p[:, None] * xv


@triton.jit
def _dar_forward(PTRS, Q, LG, rows, rm, offs, mask, cm, D, S, eps: tl.constexpr, NQ: tl.constexpr,
                 SAVED: tl.constexpr, BF16: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    """Online softmax over the S sources, both output streams of one or two query pairs: (out_00, out_01, lse_00,
    lse_01, out_10, out_11, lse_10, lse_11), the second pair's repeating the first's when NQ == 1. offs: each row's
    stream 0 (stream 1 at + D). LG [N, S, 8]: per row and source, the logits of the pairs' output streams (l_00, l_01,
    l_10, l_11; stream j's is q_j . its stream 1 - j, times that stream's r) and the streams' norms r_0, r_1. The
    forward writes them; the backward (SAVED) reads them instead of reducing over the row again, so it gets the same
    bits."""
    ptr_t = tl.pointer_type(tl.bfloat16 if BF16 else tl.float32)
    cols = tl.arange(0, BLOCK_D)
    if not SAVED:
        q00 = tl.load(Q + cols, mask=cm, other=0.0)
        q01 = tl.load(Q + D + cols, mask=cm, other=0.0)
        if NQ == 2:
            q10 = tl.load(Q + 2 * D + cols, mask=cm, other=0.0)
            q11 = tl.load(Q + 3 * D + cols, mask=cm, other=0.0)
    m00 = tl.full((BLOCK_N,), float("-inf"), tl.float32)
    m01, m10, m11 = m00, m00, m00
    l00 = tl.zeros((BLOCK_N,), tl.float32)
    l01, l10, l11 = l00, l00, l00
    a00 = tl.zeros((BLOCK_N, BLOCK_D), tl.float32)
    a01, a10, a11 = a00, a00, a00
    for j in range(S):
        src = tl.load(PTRS + j).to(ptr_t)
        x0 = tl.load(src + offs, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(src + offs + D, mask=mask, other=0.0).to(tl.float32)
        lg = LG + (rows.to(tl.int64) * S + j) * 8
        if SAVED:
            g00 = tl.load(lg, mask=rm, other=0.0)
            g01 = tl.load(lg + 1, mask=rm, other=0.0)
            if NQ == 2:
                g10 = tl.load(lg + 2, mask=rm, other=0.0)
                g11 = tl.load(lg + 3, mask=rm, other=0.0)
        else:
            r0 = tl.rsqrt(tl.sum(x0 * x0, 1) / D + eps)
            r1 = tl.rsqrt(tl.sum(x1 * x1, 1) / D + eps)
            g00 = tl.sum(x1 * q00[None, :], 1) * r1
            g01 = tl.sum(x0 * q01[None, :], 1) * r0
            tl.store(lg, g00, mask=rm)
            tl.store(lg + 1, g01, mask=rm)
            tl.store(lg + 4, r0, mask=rm)
            tl.store(lg + 5, r1, mask=rm)
            if NQ == 2:
                g10 = tl.sum(x1 * q10[None, :], 1) * r1
                g11 = tl.sum(x0 * q11[None, :], 1) * r0
                tl.store(lg + 2, g10, mask=rm)
                tl.store(lg + 3, g11, mask=rm)
        m00, l00, a00 = _dar_online(g00, x0, m00, l00, a00)
        m01, l01, a01 = _dar_online(g01, x1, m01, l01, a01)
        if NQ == 2:
            m10, l10, a10 = _dar_online(g10, x0, m10, l10, a10)
            m11, l11, a11 = _dar_online(g11, x1, m11, l11, a11)
    o00, o01 = a00 / l00[:, None], a01 / l01[:, None]
    lse00, lse01 = m00 + tl.log(l00), m01 + tl.log(l01)
    if NQ == 2:
        return o00, o01, lse00, lse01, a10 / l10[:, None], a11 / l11[:, None], m10 + tl.log(l10), m11 + tl.log(l11)
    return o00, o01, lse00, lse01, o00, o01, lse00, lse01


@triton.jit
def _dar_half(W, k, s, cols, cm, D):
    """Half s (the stream) of the map W[k], W [4, 2D]."""
    return tl.load(W + k * 2 * D + s * D + cols, mask=cm, other=0.0)


@triton.jit
def _dar_dot(h0, h1, W, k, cols, cm, D):
    """Each row's pair (h0, h1) . W[k]."""
    return (tl.sum(h0 * _dar_half(W, k, 0, cols, cm, D)[None, :], 1)
            + tl.sum(h1 * _dar_half(W, k, 1, cols, cm, D)[None, :], 1))


@triton.jit
def _dar_read_fwd(h0, h1, W, AB, SC, cols, cm, D, eps: tl.constexpr):
    """kernels/reference.dar_read on a tile of attended pairs (h0, h1): (x, beta_0, beta_1), and for the backward
    (r, z_0..z_3, alpha_0, alpha_1): z_k = r (h . W[k]), r = rsqrt(mean of the pair's squares + eps / 2D)."""
    r = tl.rsqrt((tl.sum(h0 * h0, 1) + tl.sum(h1 * h1, 1)) / (2 * D) + eps / (2 * D))
    z0 = r * _dar_dot(h0, h1, W, 0, cols, cm, D)
    z1 = r * _dar_dot(h0, h1, W, 1, cols, cm, D)
    z2 = r * _dar_dot(h0, h1, W, 2, cols, cm, D)
    z3 = r * _dar_dot(h0, h1, W, 3, cols, cm, D)
    s_pre, s_post = tl.load(SC), tl.load(SC + 1)
    a0 = tl.sigmoid(z0 * s_pre + tl.load(AB))
    a1 = tl.sigmoid(z1 * s_pre + tl.load(AB + 1))
    b0 = 2 * tl.sigmoid(z2 * s_post + tl.load(AB + 2))
    b1 = 2 * tl.sigmoid(z3 * s_post + tl.load(AB + 3))
    return a0[:, None] * h0 + a1[:, None] * h1, b0, b1, r, z0, z1, z2, z3, a0, a1


@triton.jit
def _dar_stats(ST, rows, rm, k, n: tl.constexpr):
    """Row statistic k of a forward's [N, n] record."""
    return tl.load(ST + rows * n + k, mask=rm, other=0.0)


@triton.jit
def _dar_read_bwd(h0, h1, dx, db0, db1, W, AB, SC, ST, rows, rm, n: tl.constexpr, cols, cm, D):
    """dar_read's backward on a tile, from the gradients of its input (dx) and write gates (db0, db1) and the forward's
    row statistics (ST, n per row: r, z_0..z_3 first): (dh0, dh1; the logits' gradients g_0..g_3, which are the static
    logits'; u_k = dz_k r, W[k]'s per row being u_k h; and the scales' per row, g_0 z_0 + g_1 z_1 and g_2 z_2 + g_3 z_3).
    d z_k / d h = r W[k] - z_k r^2 h / 2D."""
    r, z0, z1, z2, z3 = (_dar_stats(ST, rows, rm, 0, n), _dar_stats(ST, rows, rm, 1, n), _dar_stats(ST, rows, rm, 2, n),
                         _dar_stats(ST, rows, rm, 3, n), _dar_stats(ST, rows, rm, 4, n))
    s_pre, s_post = tl.load(SC), tl.load(SC + 1)
    a0 = tl.sigmoid(z0 * s_pre + tl.load(AB))
    a1 = tl.sigmoid(z1 * s_pre + tl.load(AB + 1))
    b0 = 2 * tl.sigmoid(z2 * s_post + tl.load(AB + 2))
    b1 = 2 * tl.sigmoid(z3 * s_post + tl.load(AB + 3))
    g0 = tl.sum(dx * h0, 1) * a0 * (1 - a0)
    g1 = tl.sum(dx * h1, 1) * a1 * (1 - a1)
    g2 = db0 * b0 * (1 - b0 / 2)
    g3 = db1 * b1 * (1 - b1 / 2)
    u0, u1, u2, u3 = g0 * s_pre * r, g1 * s_pre * r, g2 * s_post * r, g3 * s_post * r  # dz_k r
    c = r / (2 * D) * (u0 * z0 + u1 * z1 + u2 * z2 + u3 * z3)
    dh0 = (a0[:, None] * dx - c[:, None] * h0 + u0[:, None] * _dar_half(W, 0, 0, cols, cm, D)[None, :]
           + u1[:, None] * _dar_half(W, 1, 0, cols, cm, D)[None, :] + u2[:, None] * _dar_half(W, 2, 0, cols, cm, D)[None, :]
           + u3[:, None] * _dar_half(W, 3, 0, cols, cm, D)[None, :])
    dh1 = (a1[:, None] * dx - c[:, None] * h1 + u0[:, None] * _dar_half(W, 0, 1, cols, cm, D)[None, :]
           + u1[:, None] * _dar_half(W, 1, 1, cols, cm, D)[None, :] + u2[:, None] * _dar_half(W, 2, 1, cols, cm, D)[None, :]
           + u3[:, None] * _dar_half(W, 3, 1, cols, cm, D)[None, :])
    return dh0, dh1, g0, g1, g2, g3, u0, u1, u2, u3, g0 * z0 + g1 * z1, g2 * z2 + g3 * z3


@triton.jit
def _dar_src_grad(x0, x1, r0, r1, g0, g1, q0, q1, do0, do1, c0, c1, lse0, lse1, D):
    """One source's gradient through one query pair, and the pair's: (dx0, dx1, dq0, dq1). Output stream 0 reads x0
    keyed by x1 (logit g0 = (q0 . x1) r1), stream 1 x1 keyed by x0 (g1); d logit = a (dout . value + c),
    c = dlse - dout . out; d g / dx for a key x of norm r: q r - g r^2 x / D."""
    a0 = tl.exp(g0 - lse0)
    a1 = tl.exp(g1 - lse1)
    dl0 = a0 * (tl.sum(do0 * x0, 1) + c0)
    dl1 = a1 * (tl.sum(do1 * x1, 1) + c1)
    dx0 = a0[:, None] * do0 + dl1[:, None] * (q1[None, :] * r0[:, None] - (g1 * r0 * r0 / D)[:, None] * x0)
    dx1 = a1[:, None] * do1 + dl0[:, None] * (q0[None, :] * r1[:, None] - (g0 * r1 * r1 / D)[:, None] * x1)
    return dx0, dx1, tl.sum((dl0 * r1)[:, None] * x1, 0), tl.sum((dl1 * r0)[:, None] * x0, 0)


@triton.jit
def _dar_fwd_kernel(PTRS, Q, W, AB, SC, OUT0, OUT1, LSE0, LSE1, X, BETA, ST, LG, N, D, S, eps: tl.constexpr,
                    NQ: tl.constexpr, READ: tl.constexpr, BF16: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    """dar_attn for one or two query pairs: OUT_q [N, 2, D] (in its dtype), LSE_q [N, 2] (fp32), and for the backward
    the logits and norms LG [N, S, 8] (_dar_forward). READ: the first pair's attention goes into the mixer's read
    instead (X [N, D], BETA [N, 2]; ST [N, 8]: its r, z_0..z_3, for the backward); its LSE0 is still written, for the
    backward too."""
    rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    cols = tl.arange(0, BLOCK_D)
    rm, cm = rows < N, cols < D
    mask = rm[:, None] & cm[None, :]
    offs = rows[:, None].to(tl.int64) * (2 * D) + cols[None, :]
    o00, o01, l00, l01, o10, o11, l10, l11 = _dar_forward(PTRS, Q, LG, rows, rm, offs, mask, cm, D, S, eps, NQ, False,
                                                          BF16, BLOCK_N, BLOCK_D)
    tl.store(LSE0 + 2 * rows, l00, mask=rm)
    tl.store(LSE0 + 2 * rows + 1, l01, mask=rm)
    if READ:
        x, b0, b1, r, z0, z1, z2, z3, a0, a1 = _dar_read_fwd(o00, o01, W, AB, SC, cols, cm, D, eps)
        tl.store(X + rows[:, None].to(tl.int64) * D + cols[None, :], x.to(X.dtype.element_ty), mask=mask)
        tl.store(BETA + 2 * rows, b0, mask=rm)
        tl.store(BETA + 2 * rows + 1, b1, mask=rm)
        tl.store(ST + 8 * rows, r, mask=rm)
        tl.store(ST + 8 * rows + 1, z0, mask=rm)
        tl.store(ST + 8 * rows + 2, z1, mask=rm)
        tl.store(ST + 8 * rows + 3, z2, mask=rm)
        tl.store(ST + 8 * rows + 4, z3, mask=rm)
    else:
        tl.store(OUT0 + offs, o00.to(OUT0.dtype.element_ty), mask=mask)
        tl.store(OUT0 + offs + D, o01.to(OUT0.dtype.element_ty), mask=mask)
    if NQ == 2:
        tl.store(OUT1 + offs, o10.to(OUT1.dtype.element_ty), mask=mask)
        tl.store(OUT1 + offs + D, o11.to(OUT1.dtype.element_ty), mask=mask)
        tl.store(LSE1 + 2 * rows, l10, mask=rm)
        tl.store(LSE1 + 2 * rows + 1, l11, mask=rm)


@triton.jit
def _dar_bwd_kernel(PTRS, GIN, GOUT, Q, W, AB, SC, ST, LG, OUT1, LSE0, LSE1, DOUT0, DOUT1, DLSE0, DLSE1, DX, DBETA, DQP,
                    DWP, DSP, N, D, S, eps: tl.constexpr, NQ: tl.constexpr, READ: tl.constexpr, BF16: tl.constexpr,
                    BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    """dar_attn's backward, with READ the mixer's read's too, persistent as K7's: each row block recomputes the first
    pair's attention from the forward's logits (LG: one read of every source, no sums over the row; the second pair's,
    OUT1, was saved: dar_read2 keeps it anyway), takes that pair's output gradient from DOUT0/DLSE0 or, with READ, from
    the read's backward (DX, DBETA), then reads every source again for its gradient, which it writes plus GIN's (the
    later calls'), rounded as autograd's add would. Per program: the query pairs' gradients DQP [programs, NQ, 2, D] and
    with READ the read's, DWP [programs, 4, 2D] (W's) and DSP [programs, 8] (the static logits', the scales')."""
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    cm = cols < D
    dt = tl.bfloat16 if BF16 else tl.float32
    ptr_t = tl.pointer_type(dt)
    q00 = tl.load(Q + cols, mask=cm, other=0.0)
    q01 = tl.load(Q + D + cols, mask=cm, other=0.0)
    q10, q11 = q00, q01
    if NQ == 2:
        q10 = tl.load(Q + 2 * D + cols, mask=cm, other=0.0)
        q11 = tl.load(Q + 3 * D + cols, mask=cm, other=0.0)
    zd = tl.zeros((BLOCK_D,), tl.float32)
    dq00, dq01, dq10, dq11 = zd, zd, zd, zd
    dw00, dw01, dw10, dw11, dw20, dw21, dw30, dw31 = zd, zd, zd, zd, zd, zd, zd, zd
    zs = tl.zeros((BLOCK_N,), tl.float32)
    sg0, sg1, sg2, sg3, sz0, sz1 = zs, zs, zs, zs, zs, zs
    for rb in range(pid, tl.cdiv(N, BLOCK_N), tl.num_programs(0)):
        rows = rb * BLOCK_N + tl.arange(0, BLOCK_N)
        rm = rows < N
        mask = rm[:, None] & cm[None, :]
        offs = rows[:, None].to(tl.int64) * (2 * D) + cols[None, :]
        o00, o01, _, _, _, _, _, _ = _dar_forward(PTRS, Q, LG, rows, rm, offs, mask, cm, D, S, eps, 1, True, BF16,
                                                  BLOCK_N, BLOCK_D)
        l00 = tl.load(LSE0 + 2 * rows, mask=rm, other=0.0)  # the saved values, as K7's backward uses them
        l01 = tl.load(LSE0 + 2 * rows + 1, mask=rm, other=0.0)
        if READ:
            dx = tl.load(DX + rows[:, None].to(tl.int64) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            db0 = tl.load(DBETA + 2 * rows, mask=rm, other=0.0)
            db1 = tl.load(DBETA + 2 * rows + 1, mask=rm, other=0.0)
            do00, do01, g0, g1, g2, g3, u0, u1, u2, u3, gz0, gz1 = _dar_read_bwd(o00, o01, dx, db0, db1, W, AB, SC, ST,
                                                                                rows, rm, 8, cols, cm, D)
            dw00 += tl.sum(u0[:, None] * o00, 0)
            dw01 += tl.sum(u0[:, None] * o01, 0)
            dw10 += tl.sum(u1[:, None] * o00, 0)
            dw11 += tl.sum(u1[:, None] * o01, 0)
            dw20 += tl.sum(u2[:, None] * o00, 0)
            dw21 += tl.sum(u2[:, None] * o01, 0)
            dw30 += tl.sum(u3[:, None] * o00, 0)
            dw31 += tl.sum(u3[:, None] * o01, 0)
            sg0, sg1, sg2, sg3, sz0, sz1 = sg0 + g0, sg1 + g1, sg2 + g2, sg3 + g3, sz0 + gz0, sz1 + gz1
            c00 = -tl.sum(do00 * o00, 1)  # its log-sum-exps feed nothing
            c01 = -tl.sum(do01 * o01, 1)
        else:
            do00 = tl.load(DOUT0 + offs, mask=mask, other=0.0).to(tl.float32)
            do01 = tl.load(DOUT0 + offs + D, mask=mask, other=0.0).to(tl.float32)
            c00 = tl.load(DLSE0 + 2 * rows, mask=rm, other=0.0) - tl.sum(do00 * o00, 1)
            c01 = tl.load(DLSE0 + 2 * rows + 1, mask=rm, other=0.0) - tl.sum(do01 * o01, 1)
        l10, l11, do10, do11, c10, c11 = l00, l01, do00, do01, c00, c01
        if NQ == 2:
            o10 = tl.load(OUT1 + offs, mask=mask, other=0.0).to(tl.float32)
            o11 = tl.load(OUT1 + offs + D, mask=mask, other=0.0).to(tl.float32)
            l10 = tl.load(LSE1 + 2 * rows, mask=rm, other=0.0)
            l11 = tl.load(LSE1 + 2 * rows + 1, mask=rm, other=0.0)
            do10 = tl.load(DOUT1 + offs, mask=mask, other=0.0).to(tl.float32)
            do11 = tl.load(DOUT1 + offs + D, mask=mask, other=0.0).to(tl.float32)
            c10 = tl.load(DLSE1 + 2 * rows, mask=rm, other=0.0) - tl.sum(do10 * o10, 1)
            c11 = tl.load(DLSE1 + 2 * rows + 1, mask=rm, other=0.0) - tl.sum(do11 * o11, 1)
        for j in range(S):
            src = tl.load(PTRS + j).to(ptr_t)
            x0 = tl.load(src + offs, mask=mask, other=0.0).to(tl.float32)
            x1 = tl.load(src + offs + D, mask=mask, other=0.0).to(tl.float32)
            gin = tl.load(GIN + j)  # the later calls' gradient (a null pointer: none), loaded early
            gp, gm = gin.to(ptr_t), mask & (gin != 0)
            gi0 = tl.load(gp + offs, mask=gm, other=0.0).to(tl.float32)
            gi1 = tl.load(gp + offs + D, mask=gm, other=0.0).to(tl.float32)
            lg = LG + (rows.to(tl.int64) * S + j) * 8
            r0 = tl.load(lg + 4, mask=rm, other=0.0)
            r1 = tl.load(lg + 5, mask=rm, other=0.0)
            g0 = tl.load(lg, mask=rm, other=0.0)
            g1 = tl.load(lg + 1, mask=rm, other=0.0)
            dx0, dx1, e0, e1 = _dar_src_grad(x0, x1, r0, r1, g0, g1, q00, q01, do00, do01, c00, c01, l00, l01, D)
            dq00 += e0
            dq01 += e1
            if NQ == 2:
                g0 = tl.load(lg + 2, mask=rm, other=0.0)
                g1 = tl.load(lg + 3, mask=rm, other=0.0)
                f0, f1, e0, e1 = _dar_src_grad(x0, x1, r0, r1, g0, g1, q10, q11, do10, do11, c10, c11, l10, l11, D)
                dx0 += f0
                dx1 += f1
                dq10 += e0
                dq11 += e1
            gs0 = (dx0.to(dt).to(tl.float32) + gi0).to(dt)  # (+ 0 is exact)
            gs1 = (dx1.to(dt).to(tl.float32) + gi1).to(dt)
            dst = tl.load(GOUT + j).to(ptr_t)
            tl.store(dst + offs, gs0, mask=mask)
            tl.store(dst + offs + D, gs1, mask=mask)
    qp = DQP + pid.to(tl.int64) * NQ * 2 * D
    tl.store(qp + cols, dq00, mask=cm)
    tl.store(qp + D + cols, dq01, mask=cm)
    if NQ == 2:
        tl.store(qp + 2 * D + cols, dq10, mask=cm)
        tl.store(qp + 3 * D + cols, dq11, mask=cm)
    if READ:
        wp = DWP + pid.to(tl.int64) * 8 * D
        tl.store(wp + cols, dw00, mask=cm)
        tl.store(wp + D + cols, dw01, mask=cm)
        tl.store(wp + 2 * D + cols, dw10, mask=cm)
        tl.store(wp + 3 * D + cols, dw11, mask=cm)
        tl.store(wp + 4 * D + cols, dw20, mask=cm)
        tl.store(wp + 5 * D + cols, dw21, mask=cm)
        tl.store(wp + 6 * D + cols, dw30, mask=cm)
        tl.store(wp + 7 * D + cols, dw31, mask=cm)
        sp = DSP + pid * 8
        tl.store(sp, tl.sum(sg0, 0))
        tl.store(sp + 1, tl.sum(sg1, 0))
        tl.store(sp + 2, tl.sum(sg2, 0))
        tl.store(sp + 3, tl.sum(sg3, 0))
        tl.store(sp + 4, tl.sum(sz0, 0))
        tl.store(sp + 5, tl.sum(sz1, 0))


@triton.jit
def _dar_merge_fwd(o0, o1, p0, p1, LSE, Q, rows, rm, cols, cm, D, eps: tl.constexpr):
    """kernels/reference.dar_merge on a tile: the partial pair (p0, p1) folded into both streams' attention (o0, o1;
    LSE): h_j = o_j + t_j (p_j - o_j), t_j = sigmoid(lp_j - lse_j), lp_0 = s_0 rp_1, s_0 = q_0 . p1 (and stream 1 the
    other way round), rp_j = rsqrt(mean(p_j^2) + eps). Returns (h0, h1, t0, t1, rp0, rp1, s0, s1)."""
    q0 = tl.load(Q + cols, mask=cm, other=0.0)
    q1 = tl.load(Q + D + cols, mask=cm, other=0.0)
    rp0 = tl.rsqrt(tl.sum(p0 * p0, 1) / D + eps)
    rp1 = tl.rsqrt(tl.sum(p1 * p1, 1) / D + eps)
    s0 = tl.sum(p1 * q0[None, :], 1)
    s1 = tl.sum(p0 * q1[None, :], 1)
    t0 = tl.sigmoid(s0 * rp1 - tl.load(LSE + 2 * rows, mask=rm, other=0.0))
    t1 = tl.sigmoid(s1 * rp0 - tl.load(LSE + 2 * rows + 1, mask=rm, other=0.0))
    return o0 + t0[:, None] * (p0 - o0), o1 + t1[:, None] * (p1 - o1), t0, t1, rp0, rp1, s0, s1


@triton.jit
def _dar_keep_fwd(p0, p1, KW, KB, KS, cols, cm, D, eps: tl.constexpr):
    """kernels/reference.dar_keep on a tile: (rho, z, r), z = r (p . KW), r the pair's rsqrt mean square (eps / 2D)."""
    r = tl.rsqrt((tl.sum(p0 * p0, 1) + tl.sum(p1 * p1, 1)) / (2 * D) + eps / (2 * D))
    z = r * (tl.sum(p0 * tl.load(KW + cols, mask=cm, other=0.0)[None, :], 1)
             + tl.sum(p1 * tl.load(KW + D + cols, mask=cm, other=0.0)[None, :], 1))
    return tl.sigmoid(z * tl.load(KS) + tl.load(KB)), z, r


@triton.jit
def _dar_partial(U, B, Y, rows, rm, mask, cols, D, HAS_Y: tl.constexpr):
    """kernels/reference.dar_partial on a tile, the partial pair p_j = y + beta_j u rounded to u's dtype: (p0, p1, u,
    beta_0, beta_1)."""
    offs = rows[:, None].to(tl.int64) * D + cols[None, :]
    u = tl.load(U + offs, mask=mask, other=0.0).to(tl.float32)
    b0 = tl.load(B + 2 * rows, mask=rm, other=0.0)
    b1 = tl.load(B + 2 * rows + 1, mask=rm, other=0.0)
    y = 0.0
    if HAS_Y:
        y = tl.load(Y + offs, mask=mask, other=0.0).to(tl.float32)
    dt = U.dtype.element_ty
    return (y + b0[:, None] * u).to(dt).to(tl.float32), (y + b1[:, None] * u).to(dt).to(tl.float32), u, b0, b1


@triton.jit
def _dar_read2_fwd_kernel(OUT, LSE, U, B, Y, Q, W, AB, SC, KW, KB, KS, X, BETA, RHO, ST, N, D, eps: tl.constexpr,
                          HAS_Y: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    """kernels/reference.dar_read2 on a block of rows: X [N, D] (in its dtype), BETA [N, 2], RHO [N] (fp32), and for
    the backward ST [N, 16]: the read's r, z_0..z_3, the keep's r and z, the merge's t_0, t_1, rp_0, rp_1, s_0, s_1."""
    rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    cols = tl.arange(0, BLOCK_D)
    rm, cm = rows < N, cols < D
    mask = rm[:, None] & cm[None, :]
    offs = rows[:, None].to(tl.int64) * (2 * D) + cols[None, :]
    p0, p1, u, b0, b1 = _dar_partial(U, B, Y, rows, rm, mask, cols, D, HAS_Y)
    o0 = tl.load(OUT + offs, mask=mask, other=0.0).to(tl.float32)
    o1 = tl.load(OUT + offs + D, mask=mask, other=0.0).to(tl.float32)
    h0, h1, t0, t1, rp0, rp1, s0, s1 = _dar_merge_fwd(o0, o1, p0, p1, LSE, Q, rows, rm, cols, cm, D, eps)
    x, c0, c1, r, z0, z1, z2, z3, a0, a1 = _dar_read_fwd(h0, h1, W, AB, SC, cols, cm, D, eps)
    rho, zk, rk = _dar_keep_fwd(p0, p1, KW, KB, KS, cols, cm, D, eps)
    tl.store(X + rows[:, None].to(tl.int64) * D + cols[None, :], x.to(X.dtype.element_ty), mask=mask)
    tl.store(BETA + 2 * rows, c0, mask=rm)
    tl.store(BETA + 2 * rows + 1, c1, mask=rm)
    tl.store(RHO + rows, rho, mask=rm)
    st = ST + 16 * rows
    tl.store(st, r, mask=rm)
    tl.store(st + 1, z0, mask=rm)
    tl.store(st + 2, z1, mask=rm)
    tl.store(st + 3, z2, mask=rm)
    tl.store(st + 4, z3, mask=rm)
    tl.store(st + 5, rk, mask=rm)
    tl.store(st + 6, zk, mask=rm)
    tl.store(st + 7, t0, mask=rm)
    tl.store(st + 8, t1, mask=rm)
    tl.store(st + 9, rp0, mask=rm)
    tl.store(st + 10, rp1, mask=rm)
    tl.store(st + 11, s0, mask=rm)
    tl.store(st + 12, s1, mask=rm)


@triton.jit
def _dar_read2_bwd_kernel(OUT, U, B, Y, Q, W, AB, SC, KW, KB, KS, ST, DX, DBETA, DRHO, DOUT, DLSE, DU, DB, DY, DQP,
                          DWP, DKP, DSP, N, D, HAS_Y: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    """dar_read2's backward, persistent, from the forward's row statistics ST: DOUT [N, 2, D], DLSE [N, 2], and through
    the mixer's write DU (u's dtype), DB [N, 2] and DY written; per program the query pair's gradient DQP [programs, 2,
    D], W's DWP [programs, 4, 2D], KW's DKP [programs, 2D] and DSP [programs, 8] (the static logits', the scales', then
    the keep's bias and scale)."""
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    cm = cols < D
    q0 = tl.load(Q + cols, mask=cm, other=0.0)
    q1 = tl.load(Q + D + cols, mask=cm, other=0.0)
    kw0 = tl.load(KW + cols, mask=cm, other=0.0)
    kw1 = tl.load(KW + D + cols, mask=cm, other=0.0)
    ks = tl.load(KS)
    zd = tl.zeros((BLOCK_D,), tl.float32)
    dq0, dq1, dk0, dk1 = zd, zd, zd, zd
    dw00, dw01, dw10, dw11, dw20, dw21, dw30, dw31 = zd, zd, zd, zd, zd, zd, zd, zd
    zs = tl.zeros((BLOCK_N,), tl.float32)
    sg0, sg1, sg2, sg3, sz0, sz1, skb, sks = zs, zs, zs, zs, zs, zs, zs, zs
    for rb in range(pid, tl.cdiv(N, BLOCK_N), tl.num_programs(0)):
        rows = rb * BLOCK_N + tl.arange(0, BLOCK_N)
        rm = rows < N
        mask = rm[:, None] & cm[None, :]
        offs = rows[:, None].to(tl.int64) * (2 * D) + cols[None, :]
        offs1 = rows[:, None].to(tl.int64) * D + cols[None, :]
        p0, p1, u, b0, b1 = _dar_partial(U, B, Y, rows, rm, mask, cols, D, HAS_Y)
        o0 = tl.load(OUT + offs, mask=mask, other=0.0).to(tl.float32)
        o1 = tl.load(OUT + offs + D, mask=mask, other=0.0).to(tl.float32)
        t0, t1 = _dar_stats(ST, rows, rm, 7, 16), _dar_stats(ST, rows, rm, 8, 16)
        rp0, rp1 = _dar_stats(ST, rows, rm, 9, 16), _dar_stats(ST, rows, rm, 10, 16)
        s0, s1 = _dar_stats(ST, rows, rm, 11, 16), _dar_stats(ST, rows, rm, 12, 16)
        h0, h1 = o0 + t0[:, None] * (p0 - o0), o1 + t1[:, None] * (p1 - o1)
        dx = tl.load(DX + offs1, mask=mask, other=0.0).to(tl.float32)
        db0 = tl.load(DBETA + 2 * rows, mask=rm, other=0.0)
        db1 = tl.load(DBETA + 2 * rows + 1, mask=rm, other=0.0)
        dh0, dh1, g0, g1, g2, g3, u0, u1, u2, u3, gz0, gz1 = _dar_read_bwd(h0, h1, dx, db0, db1, W, AB, SC, ST, rows, rm,
                                                                          16, cols, cm, D)
        dw00 += tl.sum(u0[:, None] * h0, 0)
        dw01 += tl.sum(u0[:, None] * h1, 0)
        dw10 += tl.sum(u1[:, None] * h0, 0)
        dw11 += tl.sum(u1[:, None] * h1, 0)
        dw20 += tl.sum(u2[:, None] * h0, 0)
        dw21 += tl.sum(u2[:, None] * h1, 0)
        dw30 += tl.sum(u3[:, None] * h0, 0)
        dw31 += tl.sum(u3[:, None] * h1, 0)
        sg0, sg1, sg2, sg3, sz0, sz1 = sg0 + g0, sg1 + g1, sg2 + g2, sg3 + g3, sz0 + gz0, sz1 + gz1
        # the keep: rho = sigmoid(z ks + kb), z = rk (p . KW)
        rk, zk = _dar_stats(ST, rows, rm, 5, 16), _dar_stats(ST, rows, rm, 6, 16)
        rho = tl.sigmoid(zk * ks + tl.load(KB))
        gk = tl.load(DRHO + rows, mask=rm, other=0.0) * rho * (1 - rho)
        skb += gk
        sks += gk * zk
        uk = gk * ks * rk
        dk0 += tl.sum(uk[:, None] * p0, 0)
        dk1 += tl.sum(uk[:, None] * p1, 0)
        ck = rk / (2 * D) * uk * zk
        dp0 = uk[:, None] * kw0[None, :] - ck[:, None] * p0
        dp1 = uk[:, None] * kw1[None, :] - ck[:, None] * p1
        # the merge: h_j = o_j + t_j (p_j - o_j); dl_j: d lp_j, and -d lse_j
        dl0 = tl.sum(dh0 * (p0 - o0), 1) * t0 * (1 - t0)
        dl1 = tl.sum(dh1 * (p1 - o1), 1) * t1 * (1 - t1)
        tl.store(DLSE + 2 * rows, -dl0, mask=rm)
        tl.store(DLSE + 2 * rows + 1, -dl1, mask=rm)
        tl.store(DOUT + offs, ((1 - t0)[:, None] * dh0).to(DOUT.dtype.element_ty), mask=mask)
        tl.store(DOUT + offs + D, ((1 - t1)[:, None] * dh1).to(DOUT.dtype.element_ty), mask=mask)
        dp0 += t0[:, None] * dh0 + dl1[:, None] * (q1[None, :] * rp0[:, None] - (s1 * rp0 * rp0 * rp0 / D)[:, None] * p0)
        dp1 += t1[:, None] * dh1 + dl0[:, None] * (q0[None, :] * rp1[:, None] - (s0 * rp1 * rp1 * rp1 / D)[:, None] * p1)
        dq0 += tl.sum((dl0 * rp1)[:, None] * p1, 0)
        dq1 += tl.sum((dl1 * rp0)[:, None] * p0, 0)
        # the write, p_j = y + beta_j u (the rounding passes the gradient through, as autograd's cast)
        tl.store(DU + offs1, (b0[:, None] * dp0 + b1[:, None] * dp1).to(DU.dtype.element_ty), mask=mask)
        tl.store(DB + 2 * rows, tl.sum(dp0 * u, 1), mask=rm)
        tl.store(DB + 2 * rows + 1, tl.sum(dp1 * u, 1), mask=rm)
        if HAS_Y:
            tl.store(DY + offs1, (dp0 + dp1).to(DY.dtype.element_ty), mask=mask)
    qp = DQP + pid.to(tl.int64) * 2 * D
    tl.store(qp + cols, dq0, mask=cm)
    tl.store(qp + D + cols, dq1, mask=cm)
    wp = DWP + pid.to(tl.int64) * 8 * D
    tl.store(wp + cols, dw00, mask=cm)
    tl.store(wp + D + cols, dw01, mask=cm)
    tl.store(wp + 2 * D + cols, dw10, mask=cm)
    tl.store(wp + 3 * D + cols, dw11, mask=cm)
    tl.store(wp + 4 * D + cols, dw20, mask=cm)
    tl.store(wp + 5 * D + cols, dw21, mask=cm)
    tl.store(wp + 6 * D + cols, dw30, mask=cm)
    tl.store(wp + 7 * D + cols, dw31, mask=cm)
    kp = DKP + pid.to(tl.int64) * 2 * D
    tl.store(kp + cols, dk0, mask=cm)
    tl.store(kp + D + cols, dk1, mask=cm)
    sp = DSP + pid * 8
    tl.store(sp, tl.sum(sg0, 0))
    tl.store(sp + 1, tl.sum(sg1, 0))
    tl.store(sp + 2, tl.sum(sg2, 0))
    tl.store(sp + 3, tl.sum(sg3, 0))
    tl.store(sp + 4, tl.sum(sz0, 0))
    tl.store(sp + 5, tl.sum(sz1, 0))
    tl.store(sp + 6, tl.sum(skb, 0))
    tl.store(sp + 7, tl.sum(sks, 0))


@triton.jit
def _dar_write_fwd_kernel(U, B, Y, RHO, B2, M, OUT, N, D, HAS_Y: tl.constexpr, BLOCK_N: tl.constexpr,
                          BLOCK_D: tl.constexpr):
    """kernels/reference.dar_write on a block of rows: OUT [N, 2, D] (in its dtype)."""
    rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    cols = tl.arange(0, BLOCK_D)
    rm = rows < N
    mask = rm[:, None] & (cols < D)[None, :]
    offs = rows[:, None].to(tl.int64) * (2 * D) + cols[None, :]
    p0, p1, _, _, _ = _dar_partial(U, B, Y, rows, rm, mask, cols, D, HAS_Y)
    m = tl.load(M + rows[:, None].to(tl.int64) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    rho = tl.load(RHO + rows, mask=rm, other=0.0)[:, None]
    c0 = tl.load(B2 + 2 * rows, mask=rm, other=0.0)[:, None]
    c1 = tl.load(B2 + 2 * rows + 1, mask=rm, other=0.0)[:, None]
    dt = OUT.dtype.element_ty
    tl.store(OUT + offs, (rho * p0 + (1 - rho) * p1 + c0 * m).to(dt), mask=mask)
    tl.store(OUT + offs + D, (rho * p1 + (1 - rho) * p0 + c1 * m).to(dt), mask=mask)


@triton.jit
def _dar_write_bwd_kernel(U, B, Y, RHO, B2, M, DOUT, DU, DB, DY, DRHO, DB2, DM, N, D, HAS_Y: tl.constexpr,
                          BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    """dar_write's backward on a block of rows, through p to the mixer's write: DU (u's dtype), DB [N, 2], DY (y's),
    DRHO [N], DB2 [N, 2], DM (m's dtype)."""
    rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    cols = tl.arange(0, BLOCK_D)
    rm = rows < N
    mask = rm[:, None] & (cols < D)[None, :]
    offs = rows[:, None].to(tl.int64) * (2 * D) + cols[None, :]
    offs1 = rows[:, None].to(tl.int64) * D + cols[None, :]
    p0, p1, u, b0, b1 = _dar_partial(U, B, Y, rows, rm, mask, cols, D, HAS_Y)
    m = tl.load(M + offs1, mask=mask, other=0.0).to(tl.float32)
    g0 = tl.load(DOUT + offs, mask=mask, other=0.0).to(tl.float32)
    g1 = tl.load(DOUT + offs + D, mask=mask, other=0.0).to(tl.float32)
    rho = tl.load(RHO + rows, mask=rm, other=0.0)
    c0 = tl.load(B2 + 2 * rows, mask=rm, other=0.0)
    c1 = tl.load(B2 + 2 * rows + 1, mask=rm, other=0.0)
    r = rho[:, None]
    dp0, dp1 = r * g0 + (1 - r) * g1, r * g1 + (1 - r) * g0
    tl.store(DRHO + rows, tl.sum((g0 - g1) * (p0 - p1), 1), mask=rm)
    tl.store(DB2 + 2 * rows, tl.sum(g0 * m, 1), mask=rm)
    tl.store(DB2 + 2 * rows + 1, tl.sum(g1 * m, 1), mask=rm)
    tl.store(DM + offs1, (c0[:, None] * g0 + c1[:, None] * g1).to(DM.dtype.element_ty), mask=mask)
    # the mixer's write, p_j = y + beta_j u (the rounding passes the gradient through, as autograd's cast)
    tl.store(DU + offs1, (b0[:, None] * dp0 + b1[:, None] * dp1).to(DU.dtype.element_ty), mask=mask)
    tl.store(DB + 2 * rows, tl.sum(dp0 * u, 1), mask=rm)
    tl.store(DB + 2 * rows + 1, tl.sum(dp1 * u, 1), mask=rm)
    if HAS_Y:
        tl.store(DY + offs1, (dp0 + dp1).to(DY.dtype.element_ty), mask=mask)


def _dar_fwd(qs, eps, sources, read=None, dtype=torch.float32):
    """The dar_attn forward launch: (out, lse) lists per query pair (out in dtype), the read's row statistics, and the
    logits and norms (_dar_forward's LG); with read = (W, AB, SC), the first pair's out entry is (x, beta) instead."""
    (N, _, D), NQ, dev = sources[0].shape, qs.shape[0], qs.device
    f32 = dict(device=dev, dtype=torch.float32)
    lse = [torch.empty(N, 2, **f32) for _ in range(NQ)]
    kept = dict(device=dev, dtype=dtype)
    out = [torch.empty(N, 2, D, **kept) for _ in range(NQ - (read is not None))]
    x, beta, st = (torch.empty(N, D, **kept), torch.empty(N, 2, **f32), torch.empty(N, 8, **f32)) if read else (qs,) * 3
    lg = torch.empty(N, len(sources), 8, **f32)
    W, AB, SC = read if read is not None else (qs, qs, qs)
    out0 = out[0] if read is None else qs
    _dar_fwd_kernel[(triton.cdiv(N, _rows(D)),)](_ptrs(sources, dev), qs, W, AB, SC, out0, out[-1] if out else qs,
                                                 lse[0], lse[-1], x, beta, st, lg, N, D, len(sources), eps, NQ=NQ,
                                                 READ=read is not None, BF16=sources[0].dtype == torch.bfloat16,
                                                 BLOCK_N=_rows(D), BLOCK_D=triton.next_power_of_2(D), num_warps=4)
    return ([(x, beta)] if read is not None else []) + out, lse, st, lg


def _dar_bwd(ctx, douts, dlses, gin, read_grads=None):
    """The dar_attn backward launch, for _DarAttn and _DarLayer: (dq, the sources' gradients, the read's sums (W's,
    then [8]: the static logits', the scales') or None). read_grads: the read's (dx, dbeta), which stand in for the
    first pair's output gradient."""
    saved = ctx.saved_tensors
    qs, W, AB, SC, ST, LG, out1, *saved = (saved[0] if t is None else t for t in saved)  # (qs: unused pointers)
    NQ, read = qs.shape[0], read_grads is not None
    lse, sources = saved[:NQ], saved[NQ:]
    (N, _, D), dev = sources[0].shape, qs.device
    fill = lambda g, shape: torch.zeros(shape, device=dev) if g is None else g.contiguous()  # noqa: E731
    dout = [qs if read and q == 0 else fill(douts[q], (N, 2, D)) for q in range(NQ)]  # (qs: an unused pointer)
    dlse = [qs if read and q == 0 else fill(dlses[q], (N, 2)) for q in range(NQ)]
    dx, dbeta = read_grads if read else (qs, qs)
    gin = [None if g is None else g.to(s.dtype).contiguous() for g, s in zip(gin, sources)]
    grads = [torch.empty_like(s) for s in sources]
    bd = triton.next_power_of_2(D)
    grid = _programs(triton.cdiv(N, _rows(D)))
    dqp = torch.empty(grid, NQ, 2, D, device=dev)
    dwp, dsp = (torch.empty(grid, 4, 2 * D, device=dev), torch.empty(grid, 8, device=dev)) if read else (qs, qs)
    S, p = len(sources), _ptrs([*sources, *gin, *grads], dev)
    _dar_bwd_kernel[(grid,)](p, p[S:], p[2 * S:], qs, W, AB, SC, ST, LG, out1, lse[0], lse[-1], dout[0], dout[-1],
                             dlse[0], dlse[-1], dx, dbeta, dqp, dwp, dsp, N, D, S, ctx.eps, NQ=NQ, READ=read,
                             BF16=sources[0].dtype == torch.bfloat16, BLOCK_N=_rows(D), BLOCK_D=bd, num_warps=4)
    return dqp.sum(0), grads, (dwp.sum(0), dsp.sum(0)) if read else None


class _DarAttn(torch.autograd.Function):
    """(out_0, [out_1], lse_0, [lse_1], *sources) for one or two query pairs: separate tensors per pair, so their
    gradients arrive separately; the sources pass through, as K7's do, so each has one consumer."""

    @staticmethod
    def forward(ctx, qs, eps, *sources):
        out, lse, _, lg = _dar_fwd(qs, eps, sources)
        ctx.save_for_backward(qs, None, None, None, None, lg, out[1] if len(out) == 2 else None, *lse, *sources)
        ctx.eps = eps
        ctx.set_materialize_grads(False)
        return (*out, *lse, *sources)

    @staticmethod
    def backward(ctx, *grads):
        NQ = ctx.saved_tensors[0].shape[0]
        dq, dsrc, _ = _dar_bwd(ctx, grads[:NQ], grads[NQ:2 * NQ], grads[2 * NQ:])
        return (dq, None, *dsrc)


class _DarLayer(torch.autograd.Function):
    """(x, beta, out_1, lse_1, *sources): dar_layer, the sources passing through as in _DarAttn."""

    @staticmethod
    def forward(ctx, qs, w, bias, scale, eps, dtype, *sources):
        ((x, beta), out1), lse, st, lg = _dar_fwd(qs, eps, sources, (w, bias, scale), dtype)
        ctx.save_for_backward(qs, w, bias, scale, st, lg, out1, *lse, *sources)
        ctx.eps = eps
        ctx.set_materialize_grads(False)
        return (x, beta, out1, lse[1], *sources)

    @staticmethod
    def backward(ctx, dx, dbeta, dout1, dlse1, *gin):
        src = ctx.saved_tensors[-1]
        (N, _, D), dev = src.shape, src.device
        dx = torch.zeros(N, D, device=dev) if dx is None else dx.contiguous()
        dbeta = torch.zeros(N, 2, device=dev) if dbeta is None else dbeta.float().contiguous()
        dq, dsrc, (dw, ds) = _dar_bwd(ctx, [None, dout1], [None, dlse1], gin, (dx, dbeta))
        return (dq, dw, ds[:4], ds[4:6], None, None, *dsrc)


class _DarRead2(torch.autograd.Function):
    """(x, beta, rho): dar_read2."""

    @staticmethod
    def forward(ctx, out, lse, u, beta, y, q, w, bias, scale, kw, kbias, kscale, eps):
        (N, _, D), dev = out.shape, out.device
        x, beta2, rho = (torch.empty(N, D, device=dev, dtype=out.dtype), torch.empty(N, 2, device=dev),
                         torch.empty(N, device=dev))
        st = torch.empty(N, 16, device=dev)
        _dar_read2_fwd_kernel[(N,)](out, lse, u, beta, u if y is None else y, q, w, bias, scale, kw, kbias, kscale, x,
                                    beta2, rho, st, N, D, eps, HAS_Y=y is not None, BLOCK_N=1,
                                    BLOCK_D=triton.next_power_of_2(D), num_warps=4)
        ctx.save_for_backward(out, lse, u, beta, y, q, w, bias, scale, kw, kbias, kscale, st)
        return x, beta2, rho

    @staticmethod
    def backward(ctx, dx, dbeta, drho):
        out, lse, u, beta, y, q, w, bias, scale, kw, kbias, kscale, st = ctx.saved_tensors
        (N, _, D), dev = out.shape, out.device
        dout, dlse, du, db = torch.empty_like(out), torch.empty_like(lse), torch.empty_like(u), torch.empty_like(beta)
        dy = None if y is None else torch.empty_like(y)
        grid = _programs(N)
        dqp, dwp, dkp, dsp = (torch.empty(grid, *shape, device=dev) for shape in ((2, D), (4, 2 * D), (2 * D,), (8,)))
        _dar_read2_bwd_kernel[(grid,)](out, u, beta, u if y is None else y, q, w, bias, scale, kw, kbias, kscale, st,
                                       dx.contiguous(), dbeta.float().contiguous(), drho.float().contiguous(),
                                       dout, dlse, du, db, u if dy is None else dy, dqp, dwp, dkp, dsp, N, D,
                                       HAS_Y=y is not None, BLOCK_N=1, BLOCK_D=triton.next_power_of_2(D), num_warps=8)
        ds = dsp.sum(0)
        return (dout, dlse, du, db, dy, dqp.sum(0), dwp.sum(0), ds[:4], ds[4:6], dkp.sum(0), ds[6], ds[7], None)


class _DarWrite(torch.autograd.Function):
    """dar_write's output pair."""

    @staticmethod
    def forward(ctx, u, beta, y, rho, beta2, m, dtype):
        (N, D) = u.shape
        out = torch.empty(N, 2, D, device=u.device, dtype=dtype)
        _dar_write_fwd_kernel[(triton.cdiv(N, 2),)](u, beta, u if y is None else y, rho, beta2, m, out, N, D,
                                                    HAS_Y=y is not None, BLOCK_N=2, BLOCK_D=triton.next_power_of_2(D),
                                                    num_warps=4)
        ctx.save_for_backward(u, beta, y, rho, beta2, m)
        return out

    @staticmethod
    def backward(ctx, dout):
        u, beta, y, rho, beta2, m = ctx.saved_tensors
        (N, D) = u.shape
        du, db, drho, db2, dm = (torch.empty_like(t) for t in (u, beta, rho, beta2, m))
        dy = None if y is None else torch.empty_like(y)
        _dar_write_bwd_kernel[(triton.cdiv(N, 2),)](u, beta, u if y is None else y, rho, beta2, m, dout.contiguous(), du,
                                                    db, u if dy is None else dy, drho, db2, dm, N, D, HAS_Y=y is not None,
                                                    BLOCK_N=2, BLOCK_D=triton.next_power_of_2(D), num_warps=4)
        return du, db, dy, drho, db2, dm, None


def _fp32_cuda(*ts):
    """The DAR kernels' cases: CUDA tensors, nothing in fp64 (gradient checks run the PyTorch math)."""
    return all(t.is_cuda and t.dtype != torch.float64 for t in ts)


def dar_attn(sources, qs, eps=1e-5):
    """Dual Attention Residuals' depth attention (kernels/reference.dar_attn) for one or two query pairs qs [NQ, 2, D];
    sources: [N, 2, D] stream pairs, all bf16 or fp32. Returns (out, lse, sources passed through), out[q] [N, 2, D] and
    lse[q] [N, 2] fp32 per pair; give the passed sources to the next call over them, as for depth_attn."""
    if not _fp32_cuda(sources[0], qs):
        return (*dar_reference(sources, qs, eps), sources)
    dt = torch.bfloat16 if all(s.dtype == torch.bfloat16 for s in sources) else torch.float32
    NQ = qs.shape[0]
    res = _DarAttn.apply(qs.float().contiguous(), eps, *[s.to(dt).contiguous() for s in sources])
    return res[:NQ], res[NQ:2 * NQ], list(res[2 * NQ:])


def dar_layer(sources, qs, w, bias, scale, dtype, eps=1e-5):
    """kernels/reference.dar_layer for a block's two query pairs qs [2, 2, D] and its mixer's read (w [4, 2D], bias [4],
    scale [2]): (x [N, D], beta [N, 2], out_1 [N, 2, D], lse_1 [N, 2], sources passed through); x and out_1 in
    dtype."""
    if not _fp32_cuda(sources[0], qs):
        return (*dar_layer_reference(sources, qs, w, bias, scale, dtype, eps), sources)
    dt = torch.bfloat16 if all(s.dtype == torch.bfloat16 for s in sources) else torch.float32
    x, beta, out1, lse1, *passed = _DarLayer.apply(qs.float().contiguous(), w.float().contiguous(),
                                                   bias.float().contiguous(), scale.float().contiguous(), eps, dtype,
                                                   *[s.to(dt).contiguous() for s in sources])
    return x, beta, out1, lse1, passed


def dar_read2(out, lse, u, beta, y, q, w, bias, scale, kw, kbias, kscale, eps=1e-5):
    """kernels/reference.dar_read2, one pass over the rows: (x [N, D], beta [N, 2], rho [N])."""
    if not _fp32_cuda(out, q):
        return dar_read2_reference(out, lse, u, beta, y, q, w, bias, scale, kw, kbias, kscale, eps)
    return _DarRead2.apply(out.contiguous(), lse.contiguous(), u.contiguous(), beta.contiguous(),
                           None if y is None else y.contiguous(), q.contiguous(), w.contiguous(), bias, scale, kw, kbias,
                           kscale, eps)


def dar_write(u, beta, y, rho, beta2, m, dtype):
    """kernels/reference.dar_write, one pass over the rows each way: the layer's output pair [N, 2, D] in dtype."""
    if not _fp32_cuda(u, rho):
        return dar_write_reference(u, beta, y, rho, beta2, m, dtype)
    return _DarWrite.apply(u.contiguous(), beta.contiguous(), None if y is None else y.contiguous(), rho.contiguous(),
                           beta2.contiguous(), m.contiguous(), dtype)
