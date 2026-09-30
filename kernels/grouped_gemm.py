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


def _configs():
    out = []
    for bn in (64, 128):
        for bk in (32, 64):
            for stages in (2, 3):
                for warps in (4, 8):
                    if (BLOCK_M * bk + bk * bn) * 2 * stages <= 96 * 1024:  # sm_120: 99 KB of shared memory per block
                        out.append(triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_stages=stages, num_warps=warps))
    return out


@triton.autotune(configs=_configs(), key=["N", "K"], cache_results=True)  # cached: resumed runs pick the same kernels
@triton.jit
def _gmm_kernel(A, B, C, tile_expert, tile_row, offs, N, K,
                s_am, s_ak, s_be, s_bk, s_bn, s_cm, s_cn,
                BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """C[rows of e] = A[rows of e] @ B_e, where B_e[k, n] = B + e*s_be + k*s_bk + n*s_bn."""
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
    tl.store(C + rows[:, None].to(tl.int64) * s_cm + cols[None, :] * s_cn, acc.to(C.dtype.element_ty), mask=m_ok[:, None] & n_ok[None, :])


def _wgrad_configs():
    out = []
    for bn in (64, 128):
        for bk in (64, 128):
            for br in (32, 64):
                for warps in (4, 8):
                    if (br * bn + br * bk) * 2 * 2 <= 96 * 1024:
                        out.append(triton.Config({"BLOCK_N": bn, "BLOCK_K": bk, "BLOCK_R": br}, num_stages=2, num_warps=warps))
    return out


@triton.autotune(configs=_wgrad_configs(), key=["N", "K"], cache_results=True)
@triton.jit
def _wgrad_kernel(G, X, W, offs, N, K, s_gm, s_gn, s_xm, s_xk, s_we, s_wn, s_wk,
                  BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_R: tl.constexpr):
    """W[e] = G[rows of e]^T @ X[rows of e]  ([N, K] per expert, fp32 out)."""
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
    tl.store(W + e.to(tl.int64) * s_we + ns[:, None] * s_wn + ks[None, :] * s_wk, acc, mask=(ns[:, None] < N) & (ks[None, :] < K))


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


def _gmm(a, b, offs, tiles, transpose_b):
    """a [M, K] @ b_e for each expert's rows. b is [E, N, K] (use b_e^T) or, with transpose_b=False, [E, K, N]."""
    M, K = a.shape
    if transpose_b:  # b_e^T[k, n] = b[e, n, k]
        E, N, _ = b.shape
        s_bk, s_bn = b.stride(2), b.stride(1)
    else:
        E, _, N = b.shape
        s_bk, s_bn = b.stride(1), b.stride(2)
    c = torch.empty(M, N, device=a.device, dtype=a.dtype)
    tile_expert, tile_row = tiles
    grid = lambda meta: (tile_expert.shape[0], triton.cdiv(N, meta["BLOCK_N"]))
    _gmm_kernel[grid](a, b, c, tile_expert, tile_row, offs, N, K,
                      a.stride(0), a.stride(1), b.stride(0), s_bk, s_bn, c.stride(0), c.stride(1), BLOCK_M=BLOCK_M)
    return c


def _wgrad(g, x, offs, E):
    """[E, N, K] fp32: g[rows of e]^T @ x[rows of e]."""
    N, K = g.shape[1], x.shape[1]
    w = torch.empty(E, N, K, device=g.device, dtype=torch.float32)
    grid = lambda meta: (E, triton.cdiv(N, meta["BLOCK_N"]), triton.cdiv(K, meta["BLOCK_K"]))
    _wgrad_kernel[grid](g, x, w, offs, N, K, g.stride(0), g.stride(1), x.stride(0), x.stride(1),
                        w.stride(0), w.stride(1), w.stride(2))
    return w


class GroupedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, wb, offs, tile_expert, tile_row):
        """w: the fp32 parameter (receives the gradient); wb: its bf16 copy, used for the matmuls."""
        ctx.save_for_backward(x, wb, offs, tile_expert, tile_row)
        return _gmm(x, wb, offs, (tile_expert, tile_row), transpose_b=True)

    @staticmethod
    def backward(ctx, gy):
        x, wb, offs, tile_expert, tile_row = ctx.saved_tensors
        gy = gy.contiguous()
        gx = _gmm(gy, wb, offs, (tile_expert, tile_row), transpose_b=False)  # dX = dY @ W_e
        gw = _wgrad(gy, x, offs, wb.shape[0])  # dW_e = dY_e^T @ X_e
        return gx, gw, None, None, None, None


def grouped_linear(x, w, offs, tiles, wb=None):
    """x [M, K] rows sorted by expert (bf16), w [E, N, K], offs [E+1] int32 row offsets, tiles from tile_map().
    wb: an optional cached bf16 copy of w (the MoE keeps one per optimizer step instead of casting per call)."""
    return GroupedLinear.apply(x.contiguous(), w, w.to(x.dtype) if wb is None else wb, offs, *tiles)


def reference(x, w, offs):
    """Per-expert matmuls in fp32."""
    out = torch.empty(x.shape[0], w.shape[1], device=x.device, dtype=torch.float32)
    for e in range(w.shape[0]):
        s, t = int(offs[e]), int(offs[e + 1])
        out[s:t] = x[s:t].float() @ w[e].float().T
    return out
