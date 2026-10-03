"""K2: Muon's step in Triton: the momentum and update around Newton-Schulz as one pass each, bit-exact with the
PyTorch ops they replace (kernels/reference.py), and a batched Newton-Schulz, off by default (chrysalis/optim.py).

Why: cuBLAS's batched bf16 GEMM on sm_120 picks WMMA kernels (~85 TFLOPS on Muon's [64, 512, 768] blocks), and each
Newton-Schulz step's scalings and sums ran as separate bf16 passes: a 12-layer Chrysalis 4 step spent 195 ms in Muon.

Newton-Schulz here: each step, x' = a x + (b S + c S S) x with S = x x^T, is three GEMMs, and the elementwise ops ride
in them, forming the same bf16 intermediates (r) as the separate ops: S = r(x x^T); Y = r(r(b S) + r(r(c S) S)), r(c S)
formed as the left operand is loaded; x' = r(r(a x) + r(Y x)). The GEMMs sum in another order than cuBLAS's, so it is
not bit-exact: on random matrices it lands closer to a float64 run than the cuBLAS ops do. S is symmetric, so only its
tiles on or above the diagonal are computed, each written to both halves. A tall x iterates on x^T, by strides.
"""
import torch
import triton
import triton.language as tl

from kernels.reference import muon_post as post_reference, muon_pre as pre_reference  # noqa: F401  (tests)
from kernels.reference import newton_schulz as reference  # noqa: F401  (tests)


def _configs():
    out = []
    for bm, bn, bk, warps, stages in ((128, 128, 64, 8, 3), (128, 128, 64, 4, 3), (128, 128, 32, 8, 4), (64, 128, 64, 4, 3),
                                      (128, 64, 64, 4, 3), (64, 64, 64, 4, 3), (64, 64, 32, 4, 4), (64, 64, 128, 4, 3)):
        out.append(triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk}, num_warps=warps, num_stages=stages))
    return out


def _prune(configs, named_args, **kwargs):
    """Symmetric outputs mirror whole tiles: square ones only."""
    sym = kwargs.get("SYM", named_args.get("SYM"))
    return [c for c in configs if not sym or c.kwargs["BLOCK_M"] == c.kwargs["BLOCK_N"]]


@triton.autotune(configs=_configs(), key=["M", "N", "K", "s_am", "s_bk", "s_bn", "SYM", "HAS_D", "SCALE_A"],
                 cache_results=True, prune_configs_by={"early_config_prune": _prune})
@triton.jit
def _bmm_kernel(A, B, C, D, M, N, K, scale_a, beta, s_ab, s_am, s_ak, s_bb, s_bk, s_bn, s_cb, s_cm, s_cn,
                SYM: tl.constexpr, HAS_D: tl.constexpr, SCALE_A: tl.constexpr, BLOCK_M: tl.constexpr,
                BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """C[i] = r(A'[i] @ B[i]) for batch i = program_id(1), A' = r(scale_a A) with SCALE_A, else A; with HAS_D,
    C[i] = r(r(beta D[i]) + r(A'[i] @ B[i])). r() rounds to C's dtype, as separate PyTorch ops on bf16 tensors would;
    D has C's strides. SYM: C[i] is symmetric (M == N): this program computes tile (tm, tn) with tm <= tn and also writes
    its transpose at (tn, tm)."""
    pid, i = tl.program_id(0), tl.program_id(1).to(tl.int64)
    if SYM:
        nt = tl.cdiv(M, BLOCK_M)
        tm = pid * 0
        while pid >= nt - tm:  # row tm of the upper triangle holds nt - tm tiles
            pid -= nt - tm
            tm += 1
        tn = tm + pid
    else:
        tn_count = tl.cdiv(N, BLOCK_N)
        tm, tn = pid // tn_count, pid % tn_count
    rm = tm * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = tn * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    a_ptr = A + i * s_ab + (rm % M)[:, None] * s_am + rk[None, :] * s_ak  # rows past the edge wrap; stores are masked
    b_ptr = B + i * s_bb + rk[:, None] * s_bk + (rn % N)[None, :] * s_bn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a = tl.load(a_ptr, mask=rk[None, :] < K - k, other=0.0)
        if SCALE_A:
            a = (scale_a * a.to(tl.float32)).to(a.dtype)
        b = tl.load(b_ptr, mask=rk[:, None] < K - k, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptr += BLOCK_K * s_ak
        b_ptr += BLOCK_K * s_bk
    out = acc.to(C.dtype.element_ty)
    c_off = i * s_cb + rm[:, None] * s_cm + rn[None, :] * s_cn
    ok = (rm[:, None] < M) & (rn[None, :] < N)
    if HAS_D:
        d = (beta * tl.load(D + c_off, mask=ok, other=0.0).to(tl.float32)).to(C.dtype.element_ty)
        out = (d.to(tl.float32) + out.to(tl.float32)).to(C.dtype.element_ty)
    tl.store(C + c_off, out, mask=ok)
    if SYM:
        if tm != tn:
            tl.store(C + i * s_cb + rn[:, None] * s_cm + rm[None, :] * s_cn, tl.trans(out),
                     mask=(rn[:, None] < M) & (rm[None, :] < N))


def _bmm(a, b, out, d=None, beta=0.0, scale_a=None, sym=False):
    """out[i] = r(r(beta d[i]) + r(a'[i] @ b[i])), a' = r(scale_a a), for 3-D views a [B, M, K], b [B, K, N] (any
    strides); without d, out[i] = r(a'[i] @ b[i])."""
    nb, M, K = a.shape
    N = b.shape[2]
    if d is not None:
        assert d.stride() == out.stride()
    if sym:
        grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * (triton.cdiv(M, meta["BLOCK_M"]) + 1) // 2, nb)  # noqa: E731
    else:
        grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]), nb)  # noqa: E731
    _bmm_kernel[grid](a, b, out, out if d is None else d, M, N, K, 1.0 if scale_a is None else scale_a, beta,
                      *a.stride(), *b.stride(), *out.stride(), SYM=sym, HAS_D=d is not None, SCALE_A=scale_a is not None)
    return out


def newton_schulz(x, steps):
    """Newton-Schulz on each matrix of a normalized bf16 batch x [B, m, n], (a, b, c) per step. Returns a new tensor."""
    assert x.dtype == torch.bfloat16 and x.dim() == 3
    x = x.contiguous()
    nb, m, n = x.shape
    tall = m > n
    r = min(m, n)  # S's side
    s, y, nxt = x.new_empty(nb, r, r), x.new_empty(nb, r, r), torch.empty_like(x)
    for a, b, c in steps:
        if tall:  # on z = x^T: S = z z^T = x^T x, z' = a z + Y z, so x' = a x + x Y^T
            _bmm(x.mT, x, s, sym=True)
            _bmm(s, s, y, d=s, beta=b, scale_a=c)
            _bmm(x, y.mT, nxt, d=x, beta=a)
        else:
            _bmm(x, x.mT, s, sym=True)
            _bmm(s, s, y, d=s, beta=b, scale_a=c)
            _bmm(y, x, nxt, d=x, beta=a)
        x, nxt = nxt, x
    return x


@triton.jit
def _scale_kernel(S, OUT, n, c, BLOCK: tl.constexpr):
    """OUT = r(c S) (contiguous), as the PyTorch op: the product in fp32, rounded once."""
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    ok = i < n
    tl.store(OUT + i, (c * tl.load(S + i, mask=ok, other=0.0).to(tl.float32)).to(OUT.dtype.element_ty), mask=ok)


@triton.jit
def _axpy_kernel(X, T, OUT, R, C, a, sxb, sxr, sxc, stb, s_tr, stc, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    """OUT = r(r(a X) + T) over [B, R, C], any strides (OUT has X's), as the two PyTorch ops."""
    b = tl.program_id(2).to(tl.int64)
    r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    ok = (r[:, None] < R) & (c[None, :] < C)
    xo = b * sxb + r[:, None] * sxr + c[None, :] * sxc
    ax = (a * tl.load(X + xo, mask=ok, other=0.0).to(tl.float32)).to(OUT.dtype.element_ty).to(tl.float32)
    t = tl.load(T + b * stb + r[:, None] * s_tr + c[None, :] * stc, mask=ok, other=0.0).to(tl.float32)
    tl.store(OUT + xo, (ax + t).to(OUT.dtype.element_ty), mask=ok)


def _axpy(x, a, t):
    out = torch.empty_like(x)  # x's layout, as PyTorch gives a * x + t
    B, R, C = x.shape
    _axpy_kernel[(triton.cdiv(R, 64), triton.cdiv(C, 64), B)](x, t, out, R, C, a, *x.stride(), *t.stride(),
                                                               BLOCK_R=64, BLOCK_C=64, num_warps=4)
    return out


def newton_schulz_cublas(x, steps):
    """kernels/reference.newton_schulz bit for bit: the same cuBLAS matmuls on the same layouts, and each step's five
    bf16 elementwise ops (three scalings, two sums) as two passes, every intermediate rounded as the separate ops."""
    tall = x.size(-2) > x.size(-1)
    x = x.mT if tall else x
    for a, b, c in steps:
        s = x @ x.mT
        cs = torch.empty_like(s)
        _scale_kernel[(triton.cdiv(s.numel(), 4096),)](s, cs, s.numel(), c, BLOCK=4096, num_warps=8)
        y = _axpy(s, b, cs @ s)  # b S + (c S) S
        x = _axpy(x, a, y @ x)  # a x + Y x
    return x.mT if tall else x


@triton.jit
def _pre_kernel(G, MOM, X, n, w, alpha, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    ok = i < n
    g = tl.load(G + i, mask=ok, other=0.0)
    m = tl.load(MOM + i, mask=ok, other=0.0).to(tl.float32)
    m = m + w * (g.to(tl.bfloat16).to(tl.float32) - m)  # torch.lerp's formula for weights below 0.5
    m = m.to(tl.bfloat16)
    tl.store(MOM + i, m, mask=ok)
    tl.store(X + i, (g + alpha * m.to(tl.float32)).to(tl.bfloat16), mask=ok)


def muon_pre(g, m, x, mom):
    """Momentum and Nesterov in one pass: m = lerp(m, bf16(g), 1 - mom) (bf16, in place), then
    x = bf16(g + mom / (1 - mom) * m). g fp32; m, x bf16 with g's element count."""
    g = g.contiguous()
    assert g.dtype == torch.float32 and m.dtype == x.dtype == torch.bfloat16 and m.is_contiguous() and x.is_contiguous()
    n = g.numel()
    _pre_kernel[(triton.cdiv(n, 4096),)](g, m, x, n, 1 - mom, mom / (1 - mom), BLOCK=4096, num_warps=8)


@triton.jit
def _post_kernel(P, O, n, scale, decay, neg_lr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    ok = i < n
    p = tl.load(P + i, mask=ok, other=0.0)
    o = tl.load(O + i, mask=ok, other=0.0).to(tl.float32) * scale
    shrink = tl.where(o * p > 0, decay * p, 0.0)
    tl.store(P + i, p + neg_lr * (o + shrink), mask=ok)


def muon_post(p, o, scale, lr, decay):
    """p -= lr * (scale * o + decay * p where the update already pushes p toward zero) (cautious decay), in place.
    p fp32, o bf16 with p's element count."""
    assert p.dtype == torch.float32 and o.dtype == torch.bfloat16 and p.is_contiguous() and o.is_contiguous()
    n = p.numel()
    _post_kernel[(triton.cdiv(n, 4096),)](p, o, n, scale, decay, -lr, BLOCK=4096, num_warps=8)
    torch.autograd.graph.increment_version(p)  # an in-place write PyTorch can't see: MoE.sync() keys on the version
