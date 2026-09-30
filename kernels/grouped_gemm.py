"""K6: grouped GEMM for MoE experts (Triton): one launch computes every expert's matmul on its own rows.

Rows arrive sorted by expert, with offs[e]:offs[e+1] the rows of expert e. A tile map built on the GPU tells each
program its expert and first row, so nothing is padded, nothing is zero-filled, and the host never waits for the
per-expert counts. Why: cuBLAS batched bf16 GEMM on sm_120 always picks WMMA kernels (45-69 TFLOPS measured) and needs
padding to the largest expert; torch._grouped_mm on sm_120 is a 7 TFLOPS fallback. On sm_90/sm_100, where
torch._grouped_mm is native, the same interface can dispatch to it.

  y = grouped_linear(x_sorted, w, offs)   # x_sorted [M, K], w [E, N, K] (out x in, like nn.Linear), y [M, N]
"""
import torch
import triton
import triton.language as tl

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


@triton.autotune(configs=_configs(), key=["N", "K", "SCALED"], cache_results=True)  # cached: resumed runs pick the same kernels
@triton.jit
def _gmm_kernel(A, B, C, SA, SB, tile_expert, tile_row, offs, N, K,
                s_am, s_ak, s_be, s_bk, s_bn, s_cm, s_cn, SCALED: tl.constexpr,
                BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """C[rows of e] = A[rows of e] @ B_e, where B_e[k, n] = B + e*s_be + k*s_bk + n*s_bn.
    SCALED (FP8 inputs): C *= amax(A) * amax(B_e) / 448^2 (tensorwise scale for A, one per expert for B)."""
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    e = tl.load(tile_expert + pid_m)
    if e < 0:  # the tile map is sized for the worst case; spare tiles do nothing
        return
    row0 = tl.load(tile_row + pid_m)
    row_end = tl.load(offs + e + 1)
    rows = row0 + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)
    m_ok, n_ok = rows < row_end, cols < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    b_base = B + e.to(tl.int64) * s_be
    for k0 in range(0, K, BLOCK_K):
        k_ok = (k0 + ks) < K
        a = tl.load(A + rows[:, None].to(tl.int64) * s_am + (k0 + ks)[None, :] * s_ak, mask=m_ok[:, None] & k_ok[None, :], other=0.0)
        b = tl.load(b_base + (k0 + ks)[:, None] * s_bk + cols[None, :] * s_bn, mask=k_ok[:, None] & n_ok[None, :], other=0.0)
        acc += tl.dot(a, b)
    if SCALED:
        acc = acc * (tl.load(SA) * tl.load(SB + e) / (FP8_MAX * FP8_MAX))
    tl.store(C + rows[:, None].to(tl.int64) * s_cm + cols[None, :] * s_cn, acc.to(C.dtype.element_ty), mask=m_ok[:, None] & n_ok[None, :])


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


@triton.autotune(configs=_wgrad_configs(), key=["N", "K", "ACCUMULATE", "SCALED"], cache_results=True,
                 restore_value=["W"])  # timing trials must not accumulate into the real gradient
@triton.jit
def _wgrad_kernel(G, X, W, SA, SB, offs, N, K, s_gm, s_gn, s_xm, s_xk, s_we, s_wn, s_wk, ACCUMULATE: tl.constexpr,
                  SCALED: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_R: tl.constexpr):
    """W[e] (+)= G[rows of e]^T @ X[rows of e]  ([N, K] per expert, fp32). Each program owns one output tile, so
    accumulating in place needs no atomics."""
    e, pid_n, pid_k = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    r0, r1 = tl.load(offs + e), tl.load(offs + e + 1)
    ns = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    rs = tl.arange(0, BLOCK_R)
    acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    for r in range(r0, r1, BLOCK_R):
        r_ok = (r + rs) < r1
        g = tl.load(G + (r + rs)[None, :].to(tl.int64) * s_gm + ns[:, None] * s_gn, mask=r_ok[None, :] & (ns[:, None] < N), other=0.0)
        x = tl.load(X + (r + rs)[:, None].to(tl.int64) * s_xm + ks[None, :] * s_xk, mask=r_ok[:, None] & (ks[None, :] < K), other=0.0)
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


def _gmm(a, b, offs, tiles, transpose_b, scales=None):
    """a [M, K] @ b_e for each expert's rows. b is [E, N, K] (use b_e^T) or, with transpose_b=False, [E, K, N].
    scales: (amax of a [1], amax of b per expert [E]) when a and b are FP8; the output is then bf16."""
    M, K = a.shape
    if transpose_b:  # b_e^T[k, n] = b[e, n, k]
        E, N, _ = b.shape
        s_bk, s_bn = b.stride(2), b.stride(1)
    else:
        E, _, N = b.shape
        s_bk, s_bn = b.stride(1), b.stride(2)
    c = torch.empty(M, N, device=a.device, dtype=a.dtype if scales is None else torch.bfloat16)
    tile_expert, tile_row = tiles
    sa, sb = scales if scales is not None else (c, c)  # unused without SCALED
    grid = lambda meta: (tile_expert.shape[0], triton.cdiv(N, meta["BLOCK_N"]))
    _gmm_kernel[grid](a, b, c, sa, sb, tile_expert, tile_row, offs, N, K,
                      a.stride(0), a.stride(1), b.stride(0), s_bk, s_bn, c.stride(0), c.stride(1),
                      SCALED=scales is not None, BLOCK_M=BLOCK_M)
    return c


def _wgrad(g, x, offs, E, out=None, scales=None):
    """[E, N, K] fp32: g[rows of e]^T @ x[rows of e], added into `out` when given. scales: (amax g, amax x) for FP8."""
    N, K = g.shape[1], x.shape[1]
    w = torch.empty(E, N, K, device=g.device, dtype=torch.float32) if out is None else out
    sa, sb = scales if scales is not None else (w, w)
    grid = lambda meta: (E, triton.cdiv(N, meta["BLOCK_N"]), triton.cdiv(K, meta["BLOCK_K"]))
    _wgrad_kernel[grid](g, x, w, sa, sb, offs, N, K, g.stride(0), g.stride(1), x.stride(0), x.stride(1),
                        w.stride(0), w.stride(1), w.stride(2), ACCUMULATE=out is not None, SCALED=scales is not None)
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


def _weight_grad(ctx, w, g, x, offs, E, scales=None):
    """dW_e = g_e^T @ x_e. fused: add it straight into w.grad in fp32 (as Megatron's grouped linear layers do) and
    return None; otherwise return it for autograd to accumulate. Every micro-batch touches every expert's full
    gradient, so fusing halves that traffic: ~5% of the step at 1024x16 (1B expert parameters). It runs outside
    torch.compile (a side effect on w.grad), and the extra launch time outweighs the saving below ~40M expert
    parameters per layer, so the MoE only fuses above that."""
    if not ctx.fuse:
        return _wgrad(g, x, offs, E, scales=scales)
    if w.grad is None:
        w.grad = _wgrad(g, x, offs, E, scales=scales)
    else:
        _wgrad(g, x, offs, E, out=w.grad, scales=scales)
    return None


class GroupedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, wb, offs, tile_expert, tile_row, fuse):
        """w: the fp32 parameter (receives the gradient); wb: its bf16 copy, used for the matmuls."""
        ctx.save_for_backward(x, wb, offs, tile_expert, tile_row)
        ctx.fuse, ctx.w = fuse, (w if fuse else None)
        return _gmm(x, wb, offs, (tile_expert, tile_row), transpose_b=True)

    @staticmethod
    def backward(ctx, gy):
        x, wb, offs, tile_expert, tile_row = ctx.saved_tensors
        gy = gy.contiguous()
        gx = _gmm(gy, wb, offs, (tile_expert, tile_row), transpose_b=False)  # dX = dY @ W_e
        return gx, _weight_grad(ctx, ctx.w, gy, x, offs, wb.shape[0]), None, None, None, None, None


def grouped_linear(x, w, offs, tiles, wb=None, fuse=False):
    """x [M, K] rows sorted by expert (bf16), w [E, N, K], offs [E+1] int32 row offsets, tiles from tile_map().
    wb: an optional cached bf16 copy of w (the MoE keeps one per optimizer step instead of casting per call).
    fuse: accumulate the weight gradient into w.grad in place (then torch.autograd.grad() does not see it)."""
    wb = w.to(x.dtype) if wb is None else wb
    if fuse:
        return _grouped_linear_fused(x.contiguous(), w, wb, offs, tiles)
    return GroupedLinear.apply(x.contiguous(), w, wb, offs, *tiles, False)


@torch.compiler.disable  # backward writes w.grad directly, a side effect compiled graphs cannot express
def _grouped_linear_fused(x, w, wb, offs, tiles):
    return GroupedLinear.apply(x, w, wb, offs, *tiles, True)


class GroupedLinearFP8(torch.autograd.Function):
    """The same layer with FP8 (e4m3, tensorwise-scaled) inputs to all three matmuls: forward, dX and dW. Pays off
    from ~1024 wide, where the matmul work per byte converted is large enough (measured on the 5090)."""

    @staticmethod
    def forward(ctx, x, w, w8, w8t, w_amax, offs, tile_expert, tile_row, fuse):
        x8, x8t, x_amax = _quantize(x, transpose=True)
        ctx.save_for_backward(x8t, x_amax, w8t, w_amax, offs, tile_expert, tile_row)  # FP8 activations: half the memory
        ctx.fuse, ctx.w = fuse, (w if fuse else None)
        return _gmm(x8, w8, offs, (tile_expert, tile_row), transpose_b=True, scales=(x_amax, w_amax))

    @staticmethod
    def backward(ctx, gy):
        x8t, x_amax, w8t, w_amax, offs, tile_expert, tile_row = ctx.saved_tensors
        g8, g8t, g_amax = _quantize(gy.contiguous(), transpose=True)
        gx = _gmm(g8, w8t, offs, (tile_expert, tile_row), transpose_b=True, scales=(g_amax, w_amax))
        gw = _weight_grad(ctx, ctx.w, g8t.t(), x8t.t(), offs, w8t.shape[0], scales=(g_amax, x_amax))
        return gx, gw, None, None, None, None, None, None, None


def grouped_linear_fp8(x, w, w8, w8t, w_amax, offs, tiles, fuse=False):
    """grouped_linear with FP8 matmuls: w8, w8t, w_amax from quantize_weight(w), refreshed after each optimizer step."""
    if fuse:
        return _grouped_linear_fp8_fused(x.contiguous(), w, w8, w8t, w_amax, offs, tiles)
    return GroupedLinearFP8.apply(x.contiguous(), w, w8, w8t, w_amax, offs, *tiles, False)


@torch.compiler.disable
def _grouped_linear_fp8_fused(x, w, w8, w8t, w_amax, offs, tiles):
    return GroupedLinearFP8.apply(x, w, w8, w8t, w_amax, offs, *tiles, True)


def reference(x, w, offs):
    """Per-expert matmuls in fp32."""
    out = torch.empty(x.shape[0], w.shape[1], device=x.device, dtype=torch.float32)
    for e in range(w.shape[0]):
        s, t = int(offs[e]), int(offs[e + 1])
        out[s:t] = x[s:t].float() @ w[e].float().T
    return out
