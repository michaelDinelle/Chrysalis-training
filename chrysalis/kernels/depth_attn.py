import torch
import triton
import triton.language as tl

from chrysalis.kernels.reference import (dar_attn as dar_reference, dar_layer as dar_layer_reference,
                               dar_read2 as dar_read2_reference, dar_write as dar_write_reference)


def _ptrs(tensors, device):
    return torch.tensor([0 if t is None else t.data_ptr() for t in tensors], dtype=torch.int64).pin_memory().to(
        device, non_blocking=True)


_SMS = torch.cuda.get_device_properties(0).multi_processor_count if torch.cuda.is_available() else 1


def _rows(D):
    return 4 if triton.next_power_of_2(D) <= 512 else 1


def _programs(n):
    return min(n, 2 * _SMS)


@triton.jit
def _dar_online(logit, xv, m, l, acc):
    m_new = tl.maximum(m, logit)
    scale, p = tl.exp(m - m_new), tl.exp(logit - m_new)
    return m_new, l * scale + p, acc * scale[:, None] + p[:, None] * xv


@triton.jit
def _dar_forward(PTRS, Q, LG, rows, rm, offs, mask, cm, D, S, eps: tl.constexpr, NQ: tl.constexpr,
                 SAVED: tl.constexpr, BF16: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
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
    return tl.load(W + k * 2 * D + s * D + cols, mask=cm, other=0.0)


@triton.jit
def _dar_dot(h0, h1, W, k, cols, cm, D):
    return (tl.sum(h0 * _dar_half(W, k, 0, cols, cm, D)[None, :], 1)
            + tl.sum(h1 * _dar_half(W, k, 1, cols, cm, D)[None, :], 1))


@triton.jit
def _dar_read_fwd(h0, h1, W, AB, SC, cols, cm, D, eps: tl.constexpr):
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
    return tl.load(ST + rows * n + k, mask=rm, other=0.0)


@triton.jit
def _dar_read_bwd(h0, h1, dx, db0, db1, W, AB, SC, ST, rows, rm, n: tl.constexpr, cols, cm, D):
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
    u0, u1, u2, u3 = g0 * s_pre * r, g1 * s_pre * r, g2 * s_post * r, g3 * s_post * r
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
        l00 = tl.load(LSE0 + 2 * rows, mask=rm, other=0.0)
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
            c00 = -tl.sum(do00 * o00, 1)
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
            gin = tl.load(GIN + j)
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
            gs0 = (dx0.to(dt).to(tl.float32) + gi0).to(dt)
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
    r = tl.rsqrt((tl.sum(p0 * p0, 1) + tl.sum(p1 * p1, 1)) / (2 * D) + eps / (2 * D))
    z = r * (tl.sum(p0 * tl.load(KW + cols, mask=cm, other=0.0)[None, :], 1)
             + tl.sum(p1 * tl.load(KW + D + cols, mask=cm, other=0.0)[None, :], 1))
    return tl.sigmoid(z * tl.load(KS) + tl.load(KB)), z, r


@triton.jit
def _dar_partial(U, B, Y, rows, rm, mask, cols, D, HAS_Y: tl.constexpr):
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
    tl.store(DU + offs1, (b0[:, None] * dp0 + b1[:, None] * dp1).to(DU.dtype.element_ty), mask=mask)
    tl.store(DB + 2 * rows, tl.sum(dp0 * u, 1), mask=rm)
    tl.store(DB + 2 * rows + 1, tl.sum(dp1 * u, 1), mask=rm)
    if HAS_Y:
        tl.store(DY + offs1, (dp0 + dp1).to(DY.dtype.element_ty), mask=mask)


def _dar_fwd(qs, eps, sources, read=None, dtype=torch.float32):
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
    saved = ctx.saved_tensors
    qs, W, AB, SC, ST, LG, out1, *saved = (saved[0] if t is None else t for t in saved)
    NQ, read = qs.shape[0], read_grads is not None
    lse, sources = saved[:NQ], saved[NQ:]
    (N, _, D), dev = sources[0].shape, qs.device
    fill = lambda g, shape: torch.zeros(shape, device=dev) if g is None else g.contiguous()
    dout = [qs if read and q == 0 else fill(douts[q], (N, 2, D)) for q in range(NQ)]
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
    return all(t.is_cuda and t.dtype != torch.float64 for t in ts)


def dar_attn(sources, qs, eps=1e-5):
    if not _fp32_cuda(sources[0], qs):
        return (*dar_reference(sources, qs, eps), sources)
    dt = torch.bfloat16 if all(s.dtype == torch.bfloat16 for s in sources) else torch.float32
    NQ = qs.shape[0]
    res = _DarAttn.apply(qs.float().contiguous(), eps, *[s.to(dt).contiguous() for s in sources])
    return res[:NQ], res[NQ:2 * NQ], list(res[2 * NQ:])


def dar_layer(sources, qs, w, bias, scale, dtype, eps=1e-5):
    if not _fp32_cuda(sources[0], qs):
        return (*dar_layer_reference(sources, qs, w, bias, scale, dtype, eps), sources)
    dt = torch.bfloat16 if all(s.dtype == torch.bfloat16 for s in sources) else torch.float32
    x, beta, out1, lse1, *passed = _DarLayer.apply(qs.float().contiguous(), w.float().contiguous(),
                                                   bias.float().contiguous(), scale.float().contiguous(), eps, dtype,
                                                   *[s.to(dt).contiguous() for s in sources])
    return x, beta, out1, lse1, passed


def dar_read2(out, lse, u, beta, y, q, w, bias, scale, kw, kbias, kscale, eps=1e-5):
    if not _fp32_cuda(out, q):
        return dar_read2_reference(out, lse, u, beta, y, q, w, bias, scale, kw, kbias, kscale, eps)
    return _DarRead2.apply(out.contiguous(), lse.contiguous(), u.contiguous(), beta.contiguous(),
                           None if y is None else y.contiguous(), q.contiguous(), w.contiguous(), bias, scale, kw, kbias,
                           kscale, eps)


def dar_write(u, beta, y, rho, beta2, m, dtype):
    if not _fp32_cuda(u, rho):
        return dar_write_reference(u, beta, y, rho, beta2, m, dtype)
    return _DarWrite.apply(u.contiguous(), beta.contiguous(), None if y is None else y.contiguous(), rho.contiguous(),
                           beta2.contiguous(), m.contiguous(), dtype)
