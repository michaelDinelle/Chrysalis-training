import torch
import triton
import triton.language as tl

from chrysalis.kernels.reference import mx_quantize

BLOCK_M = 128


def _configs():
    out = []
    for bn in (64, 128, 256):
        for bk in (32, 64, 128):
            for stages in (2, 3, 4):
                for warps in (4, 8):
                    if (BLOCK_M * bk + bk * bn) * stages <= 96 * 1024:
                        out.append(triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_stages=stages, num_warps=warps))
    return out


@triton.autotune(configs=_configs(), key=["N", "K", "MX", "GATHER_A", "SCATTER_C"],
                 cache_results=True)
@triton.jit
def _gmm_kernel(A, B, C, SA, SB, tile_expert, tile_row, offs, A_ROWS, C_ROWS, N, K,
                s_am, s_ak, s_be, s_bk, s_bn, s_cm, s_cn, MX: tl.constexpr,
                GATHER_A: tl.constexpr, SCATTER_C: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                BLOCK_K: tl.constexpr):
    pid_n, pid_m = tl.program_id(0), tl.program_id(1)
    e = tl.load(tile_expert + pid_m)
    if e < 0:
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
                        if (br * bn + br * bk) * stages <= 96 * 1024:
                            out.append(triton.Config({"BLOCK_N": bn, "BLOCK_K": bk, "BLOCK_R": br},
                                                     num_stages=stages, num_warps=warps))
    return out


@triton.autotune(configs=_wgrad_configs(), key=["N", "K", "ACCUMULATE", "STAGED", "MX", "GATHER_G", "GATHER_X"],
                 cache_results=True, restore_value=["W", "S"])
@triton.jit
def _wgrad_kernel(G, X, W, S, MODE, SA, SB, offs, G_ROWS, X_ROWS, N, K, s_gm, s_gn, s_xm, s_xk, s_we, s_wn, s_wk, s_s,
                  ACCUMULATE: tl.constexpr, STAGED: tl.constexpr, MX: tl.constexpr,
                  GATHER_G: tl.constexpr, GATHER_X: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                  BLOCK_R: tl.constexpr):
    pid, e = tl.program_id(0), tl.program_id(1)
    pid_n, pid_k = pid // tl.cdiv(K, BLOCK_K), pid % tl.cdiv(K, BLOCK_K)
    r0, r1 = tl.load(offs + e), tl.load(offs + e + 1)
    ns = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    rs = tl.arange(0, BLOCK_R)
    acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    if MX:
        for r in range(r0 // 32 * 32, r1, BLOCK_R):
            blk_ok = (r + rs) < (r1 + 31) // 32 * 32
            g = tl.load(G + (r + rs)[None, :].to(tl.int64) * s_gm + ns[:, None] * s_gn, mask=blk_ok[None, :] & (ns[:, None] < N), other=0.0)
            x = tl.load(X + (r + rs)[:, None].to(tl.int64) * s_xm + ks[None, :] * s_xk, mask=blk_ok[:, None] & (ks[None, :] < K), other=0.0)
            x = tl.where(((r + rs >= r0) & (r + rs < r1))[:, None], x, tl.zeros_like(x))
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
    off = e.to(tl.int64) * s_we + ns[:, None] * s_wn + ks[None, :] * s_wk
    w_mask = (ns[:, None] < N) & (ks[None, :] < K)
    if STAGED:
        mode = tl.load(MODE)
        if (mode == 1) | (mode == 2):
            acc += tl.load(S + off, mask=w_mask, other=0.0).to(tl.float32)
        if mode >= 2:
            acc += tl.load(W + off, mask=w_mask, other=0.0)
            tl.store(W + off, acc, mask=w_mask)
        else:
            tl.store(S + off, acc.to(S.dtype.element_ty), mask=w_mask)
    else:
        if ACCUMULATE:
            acc += tl.load(W + off, mask=w_mask, other=0.0)
        tl.store(W + off, acc, mask=w_mask)


def tile_map(counts, total_rows):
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
    M, K = a.shape[0] if a_rows is None else a_rows.shape[0], a.shape[1]
    if transpose_b:
        E, N, _ = b.shape
        s_bk, s_bn = b.stride(2), b.stride(1)
    else:
        E, _, N = b.shape
        s_bk, s_bn = b.stride(1), b.stride(2)
    c = torch.empty(M, N, device=a.device, dtype=a.dtype if scales is None else torch.bfloat16)
    tile_expert, tile_row = tiles
    sa, sb = scales if scales is not None else (c, c)
    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]), tile_expert.shape[0])
    _gmm_kernel[grid](a, b, c, sa, sb, tile_expert, tile_row, offs, offs if a_rows is None else a_rows,
                      offs if c_rows is None else c_rows, N, K, a.stride(0), a.stride(1), b.stride(0), s_bk, s_bn,
                      c.stride(0), c.stride(1), MX=mx,
                      GATHER_A=a_rows is not None, SCATTER_C=c_rows is not None, BLOCK_M=BLOCK_M)
    return c


WGRAD_GROUP = 8
_mode = {}


def wgrad_mode(i, last):
    m = 3 if i % WGRAD_GROUP == 0 and last else 0 if i % WGRAD_GROUP == 0 else 2 if last or i % WGRAD_GROUP == WGRAD_GROUP - 1 else 1
    if "t" not in _mode:
        _mode["t"] = torch.zeros(1, dtype=torch.int32, device="cuda")
    _mode["t"].fill_(m)


def _wgrad(g, x, offs, E, out=None, scales=None, g_rows=None, x_rows=None, mx=False, stage=None):
    N, K = g.shape[1], x.shape[1]
    w = torch.empty(E, N, K, device=g.device, dtype=torch.float32) if out is None else out
    sa, sb = scales if scales is not None else (w, w)
    staged = stage is not None and "t" in _mode
    if staged:
        assert stage.stride() == w.stride()
    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]) * triton.cdiv(K, meta["BLOCK_K"]), E)
    _wgrad_kernel[grid](g, x, w, stage if staged else w, _mode["t"] if staged else offs, sa, sb, offs,
                        offs if g_rows is None else g_rows, offs if x_rows is None else x_rows,
                        N, K, g.stride(0), g.stride(1), x.stride(0), x.stride(1), w.stride(0), w.stride(1), w.stride(2),
                        sa.stride(0) if mx else 0, ACCUMULATE=out is not None, STAGED=staged,
                        MX=mx, GATHER_G=g_rows is not None,
                        GATHER_X=x_rows is not None)
    return w


FP8 = torch.float8_e4m3fn


def _weight_grad(ctx, g, x, offs, E, gacc, scales=None, g_rows=None, x_rows=None, mx=False, stage=None):
    if not ctx.needs_input_grad[1]:
        return None
    if gacc is None:
        return _wgrad(g, x, offs, E, scales=scales, g_rows=g_rows, x_rows=x_rows, mx=mx)
    _wgrad(g, x, offs, E, out=gacc, scales=scales, g_rows=g_rows, x_rows=x_rows, mx=mx, stage=stage)
    return None


class GroupedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, wb, offs, tile_expert, tile_row, gacc, x_rows, inv, y_rows, stage):
        ctx.save_for_backward(x, wb, offs, tile_expert, tile_row, gacc, x_rows, inv, y_rows, stage)
        return _gmm(x, wb, offs, (tile_expert, tile_row), transpose_b=True, a_rows=x_rows, c_rows=y_rows)

    @staticmethod
    def backward(ctx, gy):
        x, wb, offs, tile_expert, tile_row, gacc, x_rows, inv, y_rows, stage = ctx.saved_tensors
        gy = gy.contiguous()
        gx = _gmm(gy, wb, offs, (tile_expert, tile_row), transpose_b=False, a_rows=y_rows)
        if x_rows is not None:
            gx = gx[inv].view(x.shape[0], -1, x.shape[1]).sum(1)
        gw = _weight_grad(ctx, gy, x, offs, wb.shape[0], gacc, g_rows=y_rows, x_rows=x_rows, stage=stage)
        return gx, gw, None, None, None, None, None, None, None, None, None


def grouped_linear(x, w, offs, tiles, wb=None, gacc=None, x_rows=None, inv=None, y_rows=None, stage=None):
    wb = w.to(x.dtype) if wb is None else wb
    return GroupedLinear.apply(x.contiguous(), w, wb, offs, *tiles, gacc, x_rows, inv, y_rows, stage)


@triton.jit
def _mx_exponent(amax):
    bits = amax.to(tl.int32, bitcast=True)
    return tl.maximum(((bits >> 23) & 0xFF) - 135 + ((bits & 0x7FFFFF) > 0x600000).to(tl.int32), -127)


@triton.jit
def _mx_cast_kernel(X, ROWS, Q, S, QT, ST, M, C, MP, s_xm, ROWWISE: tl.constexpr, COLWISE: tl.constexpr,
                    GATHER: tl.constexpr, BM: tl.constexpr, BC: tl.constexpr):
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
    M, C = x.shape[0] if rows is None else rows.shape[0], x.shape[1]
    MP = triton.cdiv(M, 32) * 32
    new = lambda *shape, dtype=FP8: torch.empty(*shape, device=x.device, dtype=dtype)
    q, s = (new(M, C), new(M, C // 32, dtype=torch.uint8)) if rowwise else (None, None)
    qt, st = (new(C, MP), new(C, MP // 32, dtype=torch.uint8)) if colwise else (None, None)
    _mx_cast_kernel[(triton.cdiv(MP, 64), triton.cdiv(C, 128))](
        x, x if rows is None else rows, *(x if t is None else t for t in (q, s, qt, st)), M, C, MP, x.stride(0),
        ROWWISE=rowwise, COLWISE=colwise, GATHER=rows is not None, BM=64, BC=128)
    return q, s, qt, st


@torch.compile(dynamic=False)
def quantize_weight_mx(w):
    w8, ws = mx_quantize(w)
    w8t, wts = mx_quantize(w.transpose(1, 2))
    return w8, ws, w8t.contiguous(), wts.contiguous()


class GroupedLinearMX(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, w8, ws, w8t, wts, offs, tile_expert, tile_row, gacc, x_rows, inv, y_rows, stage):
        x8, xs, _, _ = mx_cast(x, rowwise=True)
        ctx.save_for_backward(x, w8t, wts, offs, tile_expert, tile_row, gacc, x_rows, inv, y_rows, stage)
        return _gmm(x8, w8, offs, (tile_expert, tile_row), transpose_b=True, scales=(xs, ws), a_rows=x_rows,
                    c_rows=y_rows, mx=True)

    @staticmethod
    def backward(ctx, gy):
        x, w8t, wts, offs, tile_expert, tile_row, gacc, x_rows, inv, y_rows, stage = ctx.saved_tensors
        dw = ctx.needs_input_grad[1]
        g8, gs, g8t, gst = mx_cast(gy.contiguous(), y_rows, rowwise=True, colwise=dw)
        gx = _gmm(g8, w8t, offs, (tile_expert, tile_row), transpose_b=True, scales=(gs, wts), mx=True)
        if x_rows is not None:
            gx = gx[inv].view(x.shape[0], -1, x.shape[1]).sum(1)
        gw = None
        if dw:
            _, _, x8t, xst = mx_cast(x, x_rows, colwise=True)
            gw = _weight_grad(ctx, g8t.t(), x8t.t(), offs, w8t.shape[0], gacc, scales=(gst, xst), mx=True, stage=stage)
        return gx, gw, None, None, None, None, None, None, None, None, None, None, None, None


def grouped_linear_mx(x, w, wq, offs, tiles, gacc=None, x_rows=None, inv=None, y_rows=None, stage=None):
    return GroupedLinearMX.apply(x.contiguous(), w, *wq, offs, *tiles, gacc, x_rows, inv, y_rows, stage)
