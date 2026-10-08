import torch
import triton
import triton.language as tl


BM, BN = 64, 64


@triton.jit
def _tile(X, idx, N, D: tl.constexpr):
    return tl.load(X + idx[:, None].to(tl.int64) * D + tl.arange(0, D)[None, :], mask=(idx < N)[:, None], other=0.0)


@triton.jit
def _fwd_kernel(Q, K, S0, TOK, TGT, START, P, A, LSE, N, scale, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    m0 = tl.program_id(0) * BM
    rows = m0 + tl.arange(0, BM)
    rm = rows < N
    q = _tile(Q, rows, N, D)
    s0 = tl.load(S0 + rows, mask=rm, other=0.0)
    tgt = tl.load(TGT + rows, mask=rm, other=-1)
    start = tl.load(START + rows, mask=rm, other=0)
    m_i = s0
    l_i = tl.full([BM], 1.0, tl.float32)
    acc = tl.zeros([BM], tl.float32)
    for n0 in range(tl.load(START + m0) // BN * BN, m0 + BM, BN):
        cols = n0 + tl.arange(0, BN)
        s = tl.dot(q, tl.trans(_tile(K, cols, N, D))) * scale
        s = tl.where((cols[None, :] < rows[:, None]) & (cols[None, :] >= start[:, None]), s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        r = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        hit = tl.load(TOK + cols, mask=cols < N, other=-1)[None, :] == tgt[:, None]
        l_i = l_i * r + tl.sum(p, 1)
        acc = acc * r + tl.sum(tl.where(hit, p, 0.0), 1)
        m_i = m_new
    tl.store(P + rows, acc / l_i, mask=rm)
    tl.store(A + rows, tl.exp(s0 - m_i) / l_i, mask=rm)
    tl.store(LSE + rows, m_i + tl.log(l_i), mask=rm)


@triton.jit
def _ds(q, k, rows, cols, start, tgt, tok, lse, gp, drow, scale):
    s = tl.dot(q, tl.trans(k)) * scale
    a = tl.where((cols[None, :] < rows[:, None]) & (cols[None, :] >= start[:, None]), tl.exp(s - lse[:, None]), 0.0)
    return a * (tl.where(tok[None, :] == tgt[:, None], gp[:, None], 0.0) - drow[:, None])


@triton.jit
def _dq_kernel(Q, K, TOK, TGT, START, LSE, GP, DROW, DQ, N, scale, D: tl.constexpr, BM: tl.constexpr,
               BN: tl.constexpr):
    m0 = tl.program_id(0) * BM
    rows = m0 + tl.arange(0, BM)
    rm = rows < N
    q = _tile(Q, rows, N, D)
    tgt = tl.load(TGT + rows, mask=rm, other=-1)
    start = tl.load(START + rows, mask=rm, other=0)
    lse = tl.load(LSE + rows, mask=rm, other=0.0)
    gp = tl.load(GP + rows, mask=rm, other=0.0)
    drow = tl.load(DROW + rows, mask=rm, other=0.0)
    dq = tl.zeros([BM, D], tl.float32)
    for n0 in range(tl.load(START + m0) // BN * BN, m0 + BM, BN):
        cols = n0 + tl.arange(0, BN)
        k = _tile(K, cols, N, D)
        ds = _ds(q, k, rows, cols, start, tgt, tl.load(TOK + cols, mask=cols < N, other=-1), lse, gp, drow, scale)
        dq += tl.dot(ds.to(k.dtype), k)
    tl.store(DQ + rows[:, None].to(tl.int64) * D + tl.arange(0, D)[None, :], dq * scale, mask=rm[:, None])


@triton.jit
def _dk_kernel(Q, K, TOK, TGT, START, END, LSE, GP, DROW, DK, N, scale, D: tl.constexpr, BM: tl.constexpr,
               BN: tl.constexpr):
    n0 = tl.program_id(0) * BN
    cols = n0 + tl.arange(0, BN)
    k = _tile(K, cols, N, D)
    tok = tl.load(TOK + cols, mask=cols < N, other=-1)
    dk = tl.zeros([BN, D], tl.float32)
    for m0 in range(n0 // BM * BM, tl.load(END + tl.minimum(n0 + BN, N) - 1), BM):
        rows = m0 + tl.arange(0, BM)
        rm = rows < N
        q = _tile(Q, rows, N, D)
        ds = _ds(q, k, rows, cols, tl.load(START + rows, mask=rm, other=0), tl.load(TGT + rows, mask=rm, other=-1), tok,
                 tl.load(LSE + rows, mask=rm, other=0.0), tl.load(GP + rows, mask=rm, other=0.0),
                 tl.load(DROW + rows, mask=rm, other=0.0), scale)
        dk += tl.dot(tl.trans(ds.to(q.dtype)), q)
    tl.store(DK + cols[:, None].to(tl.int64) * D + tl.arange(0, D)[None, :], dk * scale, mask=(cols < N)[:, None])


class _Pointer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, s0, tok, tgt, start, end):
        n, D = q.shape
        P, A, lse = (torch.empty(n, device=q.device, dtype=torch.float32) for _ in range(3))
        _fwd_kernel[(triton.cdiv(n, BM),)](q, k, s0, tok, tgt, start, P, A, lse, n, D ** -0.5, D=D, BM=BM, BN=BN,
                                           num_warps=4, num_stages=3)
        ctx.save_for_backward(q, k, tok, tgt, start, end, P, A, lse)
        return P, A

    @staticmethod
    def backward(ctx, gP, gA):
        q, k, tok, tgt, start, end, P, A, lse = ctx.saved_tensors
        n, D = q.shape
        gP, gA = gP.float().contiguous(), gA.float().contiguous()
        drow = gP * P + gA * A
        dq, dk = (torch.empty(n, D, device=q.device, dtype=torch.float32) for _ in range(2))
        _dq_kernel[(triton.cdiv(n, BM),)](q, k, tok, tgt, start, lse, gP, drow, dq, n, D ** -0.5, D=D, BM=BM, BN=BN,
                                          num_warps=4, num_stages=3)
        _dk_kernel[(triton.cdiv(n, BN),)](q, k, tok, tgt, start, end, lse, gP, drow, dk, n, D ** -0.5, D=D, BM=BM,
                                          BN=BN, num_warps=4, num_stages=3)
        return dq.to(q.dtype), dk.to(k.dtype), A * (gA - drow), None, None, None, None


def copy_pointer(q, k, sink, tok, tgt, cu):
    n, D = q.shape
    seg = torch.searchsorted(cu, torch.arange(n, device=cu.device, dtype=cu.dtype), right=True)
    s0 = (q.float() * sink.float()).sum(-1) * D ** -0.5
    return _Pointer.apply(q.contiguous(), k.contiguous(), s0, tok.contiguous(), tgt.contiguous(), cu[seg - 1], cu[seg])
