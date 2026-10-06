"""K6: grouped GEMM for MoE experts (Triton): one launch computes every expert's matmul on its own rows.

Rows arrive sorted by expert, with offs[e]:offs[e+1] the rows of expert e. A tile map built on the GPU tells each
program its expert and first row, so nothing is padded, nothing is zero-filled, and the host never waits for the
per-expert counts. Why: cuBLAS batched bf16 GEMM on sm_120 always picks WMMA kernels (45-69 TFLOPS measured) and needs
padding to the largest expert; torch._grouped_mm on sm_120 is a 7 TFLOPS fallback. On sm_90/sm_100, where
torch._grouped_mm is native, the same interface can dispatch to it.

  y = grouped_linear(x_sorted, w, offs)   # x_sorted [M, K], w [E, N, K] (out x in, like nn.Linear), y [M, N]

FP8 versions: tensorwise e4m3 (grouped_linear_fp8) and MXFP8 (grouped_linear_mx: e4m3 with an e8m0 scale per 32
elements, on the block-scaled MMA).
"""
import torch
import triton
import triton.language as tl

from kernels.reference import grouped_linear as reference, mx_quantize  # noqa: F401  (tests)

BLOCK_M = 128  # rows per tile; fixed because the tile map depends on it
FP8_MAX = tl.constexpr(448.0)  # largest e4m3 value


def _configs():
    out = []
    for bn in (64, 128, 256):
        for bk in (32, 64, 128):
            for stages in (2, 3, 4):
                for warps in (4, 8):
                    # sm_120 has 99 KB of shared memory per block; estimated at 1 byte per element so FP8 tiles fit,
                    # bf16 configs that overflow fail to compile and the autotuner skips them
                    if (BLOCK_M * bk + bk * bn) * stages <= 96 * 1024:
                        out.append(triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_stages=stages, num_warps=warps))
    return out


@triton.autotune(configs=_configs(), key=["N", "K", "SCALED", "MX", "GATHER_A", "SCATTER_C"],
                 cache_results=True)  # cached: resumed runs pick the same kernels
@triton.jit
def _gmm_kernel(A, B, C, SA, SB, tile_expert, tile_row, offs, A_ROWS, C_ROWS, N, K,
                s_am, s_ak, s_be, s_bk, s_bn, s_cm, s_cn, SCALED: tl.constexpr, MX: tl.constexpr,
                GATHER_A: tl.constexpr, SCATTER_C: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                BLOCK_K: tl.constexpr):
    """C[rows of e] = A[rows of e] @ B_e, where B_e[k, n] = B + e*s_be + k*s_bk + n*s_bn. GATHER_A: row i of A is
    A[A_ROWS[i]]; SCATTER_C: row i of C is C[C_ROWS[i]] (the MoE's permutations, done in the loads and stores).
    SCALED (FP8 inputs): C *= amax(A) * amax(B_e) / 448^2 (tensorwise scale for A, one per expert for B).
    MX (MXFP8 inputs, B stored [E, N, K]): SA [rows of A, K/32] and SB [E, N, K/32] hold e8m0 scales, one per 32
    along K, which the block-scaled MMA applies (tl.dot_scaled).
    Column tiles vary fastest, so the programs sharing a row tile run together and read it once from DRAM (row-tile
    fastest re-streamed A once per column tile: 9% slower over the six expert matmuls at d 768, 32 x 512 wide)."""
    pid_n, pid_m = tl.program_id(0), tl.program_id(1)
    e = tl.load(tile_expert + pid_m)
    if e < 0:  # the tile map is sized for the worst case; spare tiles do nothing
        return
    row0 = tl.load(tile_row + pid_m)
    row_end = tl.load(offs + e + 1)
    rows = row0 + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)
    m_ok, n_ok = rows < row_end, cols < N
    a_rows = rows
    if GATHER_A:
        a_rows = tl.load(A_ROWS + rows, mask=m_ok, other=0)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    b_base = B + e.to(tl.int64) * s_be
    for k0 in range(0, K, BLOCK_K):
        k_ok = (k0 + ks) < K
        a = tl.load(A + a_rows[:, None].to(tl.int64) * s_am + (k0 + ks)[None, :] * s_ak, mask=m_ok[:, None] & k_ok[None, :], other=0.0)
        b = tl.load(b_base + (k0 + ks)[:, None] * s_bk + cols[None, :] * s_bn, mask=k_ok[:, None] & n_ok[None, :], other=0.0)
        if MX:
            kb = k0 // 32 + tl.arange(0, BLOCK_K // 32)
            kb_ok = kb < K // 32
            sa = tl.load(SA + a_rows[:, None].to(tl.int64) * (K // 32) + kb[None, :], mask=m_ok[:, None] & kb_ok[None, :], other=0)
            sb = tl.load(SB + (e.to(tl.int64) * N + cols[:, None]) * (K // 32) + kb[None, :], mask=n_ok[:, None] & kb_ok[None, :], other=0)
            acc = tl.dot_scaled(a, sa, "e4m3", b, sb, "e4m3", acc)
        else:
            acc += tl.dot(a, b)
    if SCALED:
        acc = acc * (tl.load(SA) * tl.load(SB + e) / (FP8_MAX * FP8_MAX))
    c_rows = rows
    if SCATTER_C:
        c_rows = tl.load(C_ROWS + rows, mask=m_ok, other=0)
    tl.store(C + c_rows[:, None].to(tl.int64) * s_cm + cols[None, :] * s_cn, acc.to(C.dtype.element_ty), mask=m_ok[:, None] & n_ok[None, :])


def _wgrad_configs():
    out = []
    for bn in (64, 128):
        for bk in (64, 128):
            for br in (32, 64, 128):
                for stages in (2, 3):
                    for warps in (4, 8):
                        if (br * bn + br * bk) * stages <= 96 * 1024:  # 1 byte per element, as above
                            out.append(triton.Config({"BLOCK_N": bn, "BLOCK_K": bk, "BLOCK_R": br},
                                                     num_stages=stages, num_warps=warps))
    return out


@triton.autotune(configs=_wgrad_configs(), key=["N", "K", "ACCUMULATE", "SCALED", "MX", "GATHER_G", "GATHER_X"],
                 cache_results=True, restore_value=["W"])  # timing trials must not accumulate into the real gradient
@triton.jit
def _wgrad_kernel(G, X, W, SA, SB, offs, G_ROWS, X_ROWS, N, K, s_gm, s_gn, s_xm, s_xk, s_we, s_wn, s_wk, s_s,
                  ACCUMULATE: tl.constexpr, SCALED: tl.constexpr, MX: tl.constexpr, GATHER_G: tl.constexpr,
                  GATHER_X: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_R: tl.constexpr):
    """W[e] (+)= G[rows of e]^T @ X[rows of e]  ([N, K] per expert, fp32); GATHER_G / GATHER_X: row i of G / X is
    G[G_ROWS[i]] / X[X_ROWS[i]]. Each program owns one output tile, so accumulating in place needs no atomics. One
    expert's tiles run together, so its rows are read from DRAM once.
    MX (MXFP8 inputs): SA [N, rows/32] and SB [K, rows/32] (row stride s_s) hold e8m0 scales, one per 32 rows counted
    from row 0, not from the expert's first row: the loop starts at the block holding it and masks out the other
    experts' rows in its first and last blocks."""
    pid, e = tl.program_id(0), tl.program_id(1)
    pid_n, pid_k = pid // tl.cdiv(K, BLOCK_K), pid % tl.cdiv(K, BLOCK_K)
    r0, r1 = tl.load(offs + e), tl.load(offs + e + 1)
    ns = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    rs = tl.arange(0, BLOCK_R)
    acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    if MX:  # whole 32-row blocks: a mask constant over 32 rows keeps the row-contiguous loads vectorized
        for r in range(r0 // 32 * 32, r1, BLOCK_R):
            blk_ok = (r + rs) < (r1 + 31) // 32 * 32
            g = tl.load(G + (r + rs)[None, :].to(tl.int64) * s_gm + ns[:, None] * s_gn, mask=blk_ok[None, :] & (ns[:, None] < N), other=0.0)
            x = tl.load(X + (r + rs)[:, None].to(tl.int64) * s_xm + ks[None, :] * s_xk, mask=blk_ok[:, None] & (ks[None, :] < K), other=0.0)
            x = tl.where(((r + rs >= r0) & (r + rs < r1))[:, None], x, tl.zeros_like(x))  # other experts' rows in the end blocks
            rb = r // 32 + tl.arange(0, BLOCK_R // 32)
            rb_ok = rb * 32 < r1
            sg = tl.load(SA + ns[:, None] * s_s + rb[None, :], mask=(ns[:, None] < N) & rb_ok[None, :], other=0)
            sx = tl.load(SB + ks[:, None] * s_s + rb[None, :], mask=(ks[:, None] < K) & rb_ok[None, :], other=0)
            acc = tl.dot_scaled(g, sg, "e4m3", x, sx, "e4m3", acc)
    else:
        for r in range(r0, r1, BLOCK_R):
            r_ok = (r + rs) < r1
            g_rows, x_rows = r + rs, r + rs
            if GATHER_G:
                g_rows = tl.load(G_ROWS + r + rs, mask=r_ok, other=0)
            if GATHER_X:
                x_rows = tl.load(X_ROWS + r + rs, mask=r_ok, other=0)
            g = tl.load(G + g_rows[None, :].to(tl.int64) * s_gm + ns[:, None] * s_gn, mask=r_ok[None, :] & (ns[:, None] < N), other=0.0)
            x = tl.load(X + x_rows[:, None].to(tl.int64) * s_xm + ks[None, :] * s_xk, mask=r_ok[:, None] & (ks[None, :] < K), other=0.0)
            acc += tl.dot(g, x)
    if SCALED:
        acc = acc * (tl.load(SA) * tl.load(SB) / (FP8_MAX * FP8_MAX))
    w_ptrs = W + e.to(tl.int64) * s_we + ns[:, None] * s_wn + ks[None, :] * s_wk
    w_mask = (ns[:, None] < N) & (ks[None, :] < K)
    if ACCUMULATE:
        acc += tl.load(w_ptrs, mask=w_mask, other=0.0)
    tl.store(w_ptrs, acc, mask=w_mask)


def tile_map(counts, total_rows):
    """(tile_expert, tile_row) for every possible BLOCK_M tile, computed on the GPU with no host sync.
    Unused tiles get expert -1."""
    E = counts.shape[0]
    n_max = triton.cdiv(total_rows, BLOCK_M) + E
    tiles = (counts + BLOCK_M - 1) // BLOCK_M
    tile_end = tiles.cumsum(0)
    t = torch.arange(n_max, device=counts.device)
    e = torch.searchsorted(tile_end, t, right=True)
    valid = e < E
    e = e.clamp(max=E - 1)
    local = t - (tile_end[e] - tiles[e])
    row_start = counts.cumsum(0) - counts
    return torch.where(valid, e, -1).to(torch.int32), (row_start[e] + local * BLOCK_M).to(torch.int32)


def _gmm(a, b, offs, tiles, transpose_b, scales=None, a_rows=None, c_rows=None, mx=False):
    """a [M, K] @ b_e for each expert's rows. b is [E, N, K] (use b_e^T) or, with transpose_b=False, [E, K, N].
    a_rows [M] (int32): product row i reads a[a_rows[i]]; c_rows [M] (int32, a permutation): product row i is output
    row c_rows[i]. scales: (amax of a [1], amax of b per expert [E]) when a and b are FP8, or with mx their e8m0 block
    scales (a's [rows, K/32], b's [E, N, K/32]); the output is then bf16."""
    M, K = a.shape[0] if a_rows is None else a_rows.shape[0], a.shape[1]
    if transpose_b:  # b_e^T[k, n] = b[e, n, k]
        E, N, _ = b.shape
        s_bk, s_bn = b.stride(2), b.stride(1)
    else:
        E, _, N = b.shape
        s_bk, s_bn = b.stride(1), b.stride(2)
    c = torch.empty(M, N, device=a.device, dtype=a.dtype if scales is None else torch.bfloat16)
    tile_expert, tile_row = tiles
    sa, sb = scales if scales is not None else (c, c)  # unused without SCALED
    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]), tile_expert.shape[0])
    _gmm_kernel[grid](a, b, c, sa, sb, tile_expert, tile_row, offs, offs if a_rows is None else a_rows,
                      offs if c_rows is None else c_rows, N, K, a.stride(0), a.stride(1), b.stride(0), s_bk, s_bn,
                      c.stride(0), c.stride(1), SCALED=scales is not None and not mx, MX=mx,
                      GATHER_A=a_rows is not None, SCATTER_C=c_rows is not None, BLOCK_M=BLOCK_M)
    return c


def _wgrad(g, x, offs, E, out=None, scales=None, g_rows=None, x_rows=None, mx=False):
    """[E, N, K] fp32: g[rows of e]^T @ x[rows of e], added into `out` when given. scales: (amax g, amax x) for FP8,
    or with mx their e8m0 block scales along the rows (g's [N, rows/32], x's [K, rows/32]).
    g_rows / x_rows [M] (int32): row i of g / x is g[g_rows[i]] / x[x_rows[i]]."""
    N, K = g.shape[1], x.shape[1]
    w = torch.empty(E, N, K, device=g.device, dtype=torch.float32) if out is None else out
    sa, sb = scales if scales is not None else (w, w)
    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]) * triton.cdiv(K, meta["BLOCK_K"]), E)
    _wgrad_kernel[grid](g, x, w, sa, sb, offs, offs if g_rows is None else g_rows, offs if x_rows is None else x_rows,
                        N, K, g.stride(0), g.stride(1), x.stride(0), x.stride(1), w.stride(0), w.stride(1), w.stride(2),
                        sa.stride(0) if mx else 0, ACCUMULATE=out is not None, SCALED=scales is not None and not mx,
                        MX=mx, GATHER_G=g_rows is not None, GATHER_X=x_rows is not None)
    return w


FP8 = torch.float8_e4m3fn


@triton.jit
def _amax_kernel(X, AMAX, numel, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offs, mask=offs < numel, other=0.0).to(tl.float32)
    tl.atomic_max(AMAX, tl.max(tl.abs(x), 0))


@triton.jit
def _cast_kernel(X, Y, YT, AMAX, M, K, TRANSPOSE: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    """Y = X * 448 / amax in e4m3 (row-major), and optionally its transpose YT [K, M] for the weight gradient."""
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rk = tl.program_id(1) * BK + tl.arange(0, BK)
    mask = (rm[:, None] < M) & (rk[None, :] < K)
    x = tl.load(X + rm[:, None].to(tl.int64) * K + rk[None, :], mask=mask, other=0.0).to(tl.float32)
    y = tl.clamp(x * (FP8_MAX / tl.maximum(tl.load(AMAX), 1e-12)), -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
    tl.store(Y + rm[:, None].to(tl.int64) * K + rk[None, :], y, mask=mask)
    if TRANSPOSE:
        tl.store(YT + rk[:, None].to(tl.int64) * M + rm[None, :], tl.trans(y), mask=tl.trans(mask))


def _quantize(x, transpose):
    """(x in e4m3, its transpose or None, amax [1]): tensorwise scaling, the same recipe as the dense FP8 layers."""
    M, K = x.shape
    amax = torch.zeros(1, device=x.device, dtype=torch.float32)
    _amax_kernel[(triton.cdiv(x.numel(), 4096),)](x, amax, x.numel(), BLOCK=4096)
    y = torch.empty(M, K, device=x.device, dtype=FP8)
    yt = torch.empty(K, M, device=x.device, dtype=FP8) if transpose else y
    _cast_kernel[(triton.cdiv(M, 64), triton.cdiv(K, 64))](x, y, yt, amax, M, K, TRANSPOSE=transpose, BM=64, BK=64)
    return y, (yt if transpose else None), amax


def quantize_weight(w):
    """Expert weights [E, N, K] -> (e4m3 [E, N, K], e4m3 transposed [E, K, N], amax per expert [E]). Once per step."""
    amax = w.detach().abs().amax(dim=(1, 2)).float().clamp_min(1e-12)
    w8 = (w.detach().float() * (448.0 / amax)[:, None, None]).clamp(-448.0, 448.0).to(FP8)
    return w8, w8.transpose(1, 2).contiguous(), amax


def _weight_grad(ctx, g, x, offs, E, gacc, scales=None, g_rows=None, x_rows=None, mx=False):
    """dW_e = g_e^T @ x_e in fp32. With gacc (the parameter's .grad, which the MoE keeps allocated while training) the
    kernel adds it in place, as Megatron's grouped linear layers do, and nothing is returned. Autograd's own add would
    read and write every expert's gradient a second time each micro-batch (0.27 ms per layer at d 768). The kernel
    adds the old value to its fp32 sum, the same add autograd does, so the gradient is bitwise the same. The write
    stays inside the compiled graph: torch.compile keeps a backward mutation of a forward input in place."""
    if not ctx.needs_input_grad[1]:
        return None
    if gacc is None:
        return _wgrad(g, x, offs, E, scales=scales, g_rows=g_rows, x_rows=x_rows, mx=mx)
    _wgrad(g, x, offs, E, out=gacc, scales=scales, g_rows=g_rows, x_rows=x_rows, mx=mx)
    return None


class GroupedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, wb, offs, tile_expert, tile_row, gacc, x_rows, inv, y_rows):
        """w: the fp32 parameter; wb: its bf16 copy, used for the matmuls; gacc: see _weight_grad; the rest: see
        grouped_linear."""
        ctx.save_for_backward(x, wb, offs, tile_expert, tile_row, gacc, x_rows, inv, y_rows)
        return _gmm(x, wb, offs, (tile_expert, tile_row), transpose_b=True, a_rows=x_rows, c_rows=y_rows)

    @staticmethod
    def backward(ctx, gy):
        x, wb, offs, tile_expert, tile_row, gacc, x_rows, inv, y_rows = ctx.saved_tensors
        gy = gy.contiguous()
        gx = _gmm(gy, wb, offs, (tile_expert, tile_row), transpose_b=False, a_rows=y_rows)  # dX = dY @ W_e
        if x_rows is not None:  # each row of x fed several product rows: add up their gradients, gathered by inv
            gx = gx[inv].view(x.shape[0], -1, x.shape[1]).sum(1)
        gw = _weight_grad(ctx, gy, x, offs, wb.shape[0], gacc, g_rows=y_rows, x_rows=x_rows)
        return gx, gw, None, None, None, None, None, None, None, None


def grouped_linear(x, w, offs, tiles, wb=None, gacc=None, x_rows=None, inv=None, y_rows=None):
    """Expert-sorted rows times w [E, N, K] (bf16 in and out); offs [E+1] int32 row offsets, tiles from tile_map().
    x is [M, K]; or, with x_rows (int32 [M]), [T, K] with product row i reading x[x_rows[i]]: the MoE's T tokens,
    each read by every expert that chose it, with no copy per expert. inv is then the inverse of the permutation that
    sorted the token-major rows (token t's j-th row is t * M // T + j), so the backward can add up each token's rows.
    y_rows (int32, a permutation of the M rows): product row i is output row y_rows[i] (the MoE writes token-major).
    wb: an optional cached bf16 copy of w (the MoE keeps one per optimizer step instead of casting per call).
    gacc: w.grad, to add the weight gradient into in place (autograd then never sees it: torch.autograd.grad() can't
    return it)."""
    wb = w.to(x.dtype) if wb is None else wb
    return GroupedLinear.apply(x.contiguous(), w, wb, offs, *tiles, gacc, x_rows, inv, y_rows)


class GroupedLinearFP8(torch.autograd.Function):
    """The same layer with FP8 (e4m3, tensorwise-scaled) inputs to all three matmuls: forward, dX and dW. Pays off
    from ~1024 wide, where the matmul work per byte converted is large enough (measured on the 5090)."""

    @staticmethod
    def forward(ctx, x, w, w8, w8t, w_amax, offs, tile_expert, tile_row, gacc):
        x8, x8t, x_amax = _quantize(x, transpose=True)
        ctx.save_for_backward(x8t, x_amax, w8t, w_amax, offs, tile_expert, tile_row, gacc)  # FP8 activations: half the memory
        return _gmm(x8, w8, offs, (tile_expert, tile_row), transpose_b=True, scales=(x_amax, w_amax))

    @staticmethod
    def backward(ctx, gy):
        x8t, x_amax, w8t, w_amax, offs, tile_expert, tile_row, gacc = ctx.saved_tensors
        g8, g8t, g_amax = _quantize(gy.contiguous(), transpose=True)
        gx = _gmm(g8, w8t, offs, (tile_expert, tile_row), transpose_b=True, scales=(g_amax, w_amax))
        gw = _weight_grad(ctx, g8t.t(), x8t.t(), offs, w8t.shape[0], gacc, scales=(g_amax, x_amax))
        return gx, gw, None, None, None, None, None, None, None


def grouped_linear_fp8(x, w, w8, w8t, w_amax, offs, tiles, gacc=None):
    """grouped_linear with FP8 matmuls: w8, w8t, w_amax from quantize_weight(w), refreshed after each optimizer step."""
    return GroupedLinearFP8.apply(x.contiguous(), w, w8, w8t, w_amax, offs, *tiles, gacc)


@triton.jit
def _mx_exponent(amax):
    """kernels/reference.mx_quantize's scale exponent e (a block holds x / 2^e) from each block's max |x|, in fp32."""
    bits = amax.to(tl.int32, bitcast=True)
    return tl.maximum(((bits >> 23) & 0xFF) - 135 + ((bits & 0x7FFFFF) > 0x600000).to(tl.int32), -127)


@triton.jit
def _mx_cast_kernel(X, ROWS, Q, S, QT, ST, M, C, MP, s_xm, ROWWISE: tl.constexpr, COLWISE: tl.constexpr,
                    GATHER: tl.constexpr, BM: tl.constexpr, BC: tl.constexpr):
    """MXFP8 casts (kernels/reference.mx_quantize, bitwise) of a [BM, BC] tile of X's rows, row i being X[ROWS[i]] with
    GATHER. ROWWISE: Q [M, C] e4m3 and S [M, C/32], one scale per 32 columns (for a matmul summing over C). COLWISE:
    QT [C, MP] (transposed) and ST [C, MP/32], one per 32 rows from row 0 (summing over rows); rows M..MP-1 are zeros."""
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rc = tl.program_id(1) * BC + tl.arange(0, BC)
    m_ok, c_ok = rm < M, rc < C
    src = rm
    if GATHER:
        src = tl.load(ROWS + rm, mask=m_ok, other=0)
    x = tl.load(X + src[:, None].to(tl.int64) * s_xm + rc[None, :], mask=m_ok[:, None] & c_ok[None, :], other=0.0)
    x = x.to(tl.float32)
    if ROWWISE:
        xb = tl.reshape(x, (BM, BC // 32, 32))
        e = _mx_exponent(tl.max(tl.abs(xb), 2))
        q = tl.reshape(xb * ((127 - e) << 23).to(tl.float32, bitcast=True)[:, :, None], (BM, BC)).to(tl.float8e4nv)
        tl.store(Q + rm[:, None].to(tl.int64) * C + rc[None, :], q, mask=m_ok[:, None] & c_ok[None, :])
        cb = tl.program_id(1) * (BC // 32) + tl.arange(0, BC // 32)
        tl.store(S + rm[:, None].to(tl.int64) * (C // 32) + cb[None, :], (e + 127).to(tl.uint8),
                 mask=m_ok[:, None] & (cb < C // 32)[None, :])
    if COLWISE:
        xb = tl.reshape(x, (BM // 32, 32, BC))
        e = _mx_exponent(tl.max(tl.abs(xb), 1))
        q = tl.reshape(xb * ((127 - e) << 23).to(tl.float32, bitcast=True)[:, None, :], (BM, BC)).to(tl.float8e4nv)
        tl.store(QT + rc[:, None].to(tl.int64) * MP + rm[None, :], tl.trans(q), mask=c_ok[:, None] & (rm < MP)[None, :])
        rb = tl.program_id(0) * (BM // 32) + tl.arange(0, BM // 32)
        tl.store(ST + rc[:, None].to(tl.int64) * (MP // 32) + rb[None, :], tl.trans((e + 127).to(tl.uint8)),
                 mask=c_ok[:, None] & (rb < MP // 32)[None, :])


def mx_cast(x, rows=None, rowwise=False, colwise=False):
    """MXFP8 casts of x [R, C] (C a multiple of 32), row i being x[rows[i]] when rows (int32 [M]) is given:
    (e4m3 [M, C], scales [M, C/32]) if rowwise, then (e4m3 [C, MP], scales [C, MP/32]) if colwise, MP = M rounded up
    to 32; None for those not asked for. Scales are uint8 e8m0 (exponent + 127)."""
    M, C = x.shape[0] if rows is None else rows.shape[0], x.shape[1]
    MP = triton.cdiv(M, 32) * 32
    new = lambda *shape, dtype=FP8: torch.empty(*shape, device=x.device, dtype=dtype)  # noqa: E731
    q, s = (new(M, C), new(M, C // 32, dtype=torch.uint8)) if rowwise else (None, None)
    qt, st = (new(C, MP), new(C, MP // 32, dtype=torch.uint8)) if colwise else (None, None)
    _mx_cast_kernel[(triton.cdiv(MP, 64), triton.cdiv(C, 128))](
        x, x if rows is None else rows, *(x if t is None else t for t in (q, s, qt, st)), M, C, MP, x.stride(0),
        ROWWISE=rowwise, COLWISE=colwise, GATHER=rows is not None, BM=64, BC=128)
    return q, s, qt, st


@torch.compile(dynamic=False)
def quantize_weight_mx(w):
    """Expert weights [E, N, K] -> MXFP8 copies for the forward (e4m3 [E, N, K], scales [E, N, K/32]: along K) and for
    dX (e4m3 [E, K, N], scales [E, K, N/32]: along N). Once per optimizer step."""
    w8, ws = mx_quantize(w)
    w8t, wts = mx_quantize(w.transpose(1, 2))
    return w8, ws, w8t.contiguous(), wts.contiguous()


class GroupedLinearMX(torch.autograd.Function):
    """grouped_linear in MXFP8, NVIDIA's recipe (arXiv 2506.08027): every operand of the forward, dX and dW in e4m3,
    gradients too, with an e8m0 scale per 32 elements along the dimension its matmul sums over (the weight along K,
    then N; x and the output gradient along their columns, then their rows). The block-scaled MMA (tl.dot_scaled: on
    sm_120 mma.sync kind::mxf8f6f4.block_scale) runs at up to twice the rate of the plain e4m3 mma.sync that
    grouped_linear_fp8 uses. Hopper has no block-scaled MMA: Triton emulates tl.dot_scaled there in bf16."""

    @staticmethod
    def forward(ctx, x, w, w8, ws, w8t, wts, offs, tile_expert, tile_row, gacc, x_rows, inv, y_rows):
        x8, xs, _, _ = mx_cast(x, rowwise=True)  # x's own rows: each token once, gathered by the matmul
        ctx.save_for_backward(x, w8t, wts, offs, tile_expert, tile_row, gacc, x_rows, inv, y_rows)
        return _gmm(x8, w8, offs, (tile_expert, tile_row), transpose_b=True, scales=(xs, ws), a_rows=x_rows,
                    c_rows=y_rows, mx=True)

    @staticmethod
    def backward(ctx, gy):
        x, w8t, wts, offs, tile_expert, tile_row, gacc, x_rows, inv, y_rows = ctx.saved_tensors
        dw = ctx.needs_input_grad[1]
        # the output gradient in expert order (y_rows gathers it), along N for dX and along the rows for dW: one pass
        g8, gs, g8t, gst = mx_cast(gy.contiguous(), y_rows, rowwise=True, colwise=dw)
        gx = _gmm(g8, w8t, offs, (tile_expert, tile_row), transpose_b=True, scales=(gs, wts), mx=True)
        if x_rows is not None:  # each row of x fed several product rows: add up their gradients, gathered by inv
            gx = gx[inv].view(x.shape[0], -1, x.shape[1]).sum(1)
        gw = None
        if dw:
            _, _, x8t, xst = mx_cast(x, x_rows, colwise=True)
            gw = _weight_grad(ctx, g8t.t(), x8t.t(), offs, w8t.shape[0], gacc, scales=(gst, xst), mx=True)
        return gx, gw, None, None, None, None, None, None, None, None, None, None, None


def grouped_linear_mx(x, w, wq, offs, tiles, gacc=None, x_rows=None, inv=None, y_rows=None):
    """grouped_linear with MXFP8 matmuls: wq = quantize_weight_mx(w), refreshed after each optimizer step; the rest as
    grouped_linear."""
    return GroupedLinearMX.apply(x.contiguous(), w, *wq, offs, *tiles, gacc, x_rows, inv, y_rows)
