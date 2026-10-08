import torch
import triton
import triton.language as tl


def _configs():
    out = []
    for bm, bn, bk, warps, stages in ((128, 128, 64, 8, 3), (128, 128, 64, 4, 3), (128, 128, 32, 8, 4), (64, 128, 64, 4, 3),
                                      (128, 64, 64, 4, 3), (64, 64, 64, 4, 3), (64, 64, 32, 4, 4), (64, 64, 128, 4, 3)):
        out.append(triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk}, num_warps=warps, num_stages=stages))
    return out


def _prune(configs, named_args, **kwargs):
    sym = kwargs.get("SYM", named_args.get("SYM"))
    return [c for c in configs if not sym or c.kwargs["BLOCK_M"] == c.kwargs["BLOCK_N"]]


@triton.autotune(configs=_configs(), key=["M", "N", "K", "s_am", "s_bk", "s_bn", "SYM", "HAS_D", "SCALE_A"],
                 cache_results=True, prune_configs_by={"early_config_prune": _prune})
@triton.jit
def _bmm_kernel(A, B, C, D, M, N, K, scale_a, beta, s_ab, s_am, s_ak, s_bb, s_bk, s_bn, s_cb, s_cm, s_cn,
                SYM: tl.constexpr, HAS_D: tl.constexpr, SCALE_A: tl.constexpr, BLOCK_M: tl.constexpr,
                BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid, i = tl.program_id(0), tl.program_id(1).to(tl.int64)
    if SYM:
        nt = tl.cdiv(M, BLOCK_M)
        tm = pid * 0
        while pid >= nt - tm:
            pid -= nt - tm
            tm += 1
        tn = tm + pid
    else:
        tn_count = tl.cdiv(N, BLOCK_N)
        tm, tn = pid // tn_count, pid % tn_count
    rm = tm * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = tn * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    a_ptr = A + i * s_ab + (rm % M)[:, None] * s_am + rk[None, :] * s_ak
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
    nb, M, K = a.shape
    N = b.shape[2]
    if d is not None:
        assert d.stride() == out.stride()
    if sym:
        grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * (triton.cdiv(M, meta["BLOCK_M"]) + 1) // 2, nb)
    else:
        grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]), nb)
    _bmm_kernel[grid](a, b, out, out if d is None else d, M, N, K, 1.0 if scale_a is None else scale_a, beta,
                      *a.stride(), *b.stride(), *out.stride(), SYM=sym, HAS_D=d is not None, SCALE_A=scale_a is not None)
    return out


def newton_schulz(x, steps):
    assert x.dtype == torch.bfloat16 and x.dim() == 3
    x = x.contiguous()
    nb, m, n = x.shape
    tall = m > n
    r = min(m, n)
    s, y = x.new_empty(nb, r, r), x.new_empty(nb, r, r)
    bufs = (torch.empty_like(x), torch.empty_like(x))
    for i, (a, b, c) in enumerate(steps):
        nxt = bufs[i % 2]
        if tall:
            _bmm(x.mT, x, s, sym=True)
            _bmm(s, s, y, d=s, beta=b, scale_a=c)
            _bmm(x, y.mT, nxt, d=x, beta=a)
        else:
            _bmm(x, x.mT, s, sym=True)
            _bmm(s, s, y, d=s, beta=b, scale_a=c)
            _bmm(y, x, nxt, d=x, beta=a)
        x = nxt
    return x


@triton.jit
def _pre_kernel(G, MOM, X, n, w, alpha, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    ok = i < n
    g = tl.load(G + i, mask=ok, other=0.0)
    m = tl.load(MOM + i, mask=ok, other=0.0).to(tl.float32)
    m = m + w * (g.to(tl.bfloat16).to(tl.float32) - m)
    m = m.to(tl.bfloat16)
    tl.store(MOM + i, m, mask=ok)
    tl.store(X + i, (g + alpha * m.to(tl.float32)).to(tl.bfloat16), mask=ok)


@triton.jit
def _pre_vs_kernel(G, MOM, VAR, X, n, w, beta, k, alpha, c, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    ok = i < n
    g = tl.load(G + i, mask=ok, other=0.0)
    m = tl.load(MOM + i, mask=ok, other=0.0).to(tl.float32)
    d = m - g
    v = (beta * tl.load(VAR + i, mask=ok, other=0.0).to(tl.float32) + k * (d * d)).to(tl.bfloat16)
    tl.store(VAR + i, v, mask=ok)
    m = tl.fma(w, g.to(tl.bfloat16).to(tl.float32) - m, m).to(tl.bfloat16)
    tl.store(MOM + i, m, mask=ok)
    x = tl.div_rn(g + alpha * m.to(tl.float32), tl.sqrt_rn(c * v.to(tl.float32)) + 1e-8)
    tl.store(X + i, x.to(tl.bfloat16), mask=ok)


def muon_pre(g, m, x, mom, v=None, step=None):
    g = g.contiguous()
    assert g.dtype == torch.float32 and m.dtype == x.dtype == torch.bfloat16 and m.is_contiguous() and x.is_contiguous()
    n = g.numel()
    if v is None:
        _pre_kernel[(triton.cdiv(n, 4096),)](g, m, x, n, 1 - mom, mom / (1 - mom), BLOCK=4096, num_warps=8)
        return
    assert v.dtype == torch.bfloat16 and v.is_contiguous()
    bc = 1 - mom**step
    _pre_vs_kernel[(triton.cdiv(n, 4096),)](g, m, v, x, n, 1 - mom, mom, mom * (1 - mom), mom / (1 - mom) / bc, 1 / bc,
                                            BLOCK=4096, num_warps=8, enable_fp_fusion=False)


@triton.jit
def _post_kernel(P, O, n, scale, decay, neg_lr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    ok = i < n
    p = tl.load(P + i, mask=ok, other=0.0)
    o = tl.load(O + i, mask=ok, other=0.0).to(tl.float32) * scale
    shrink = tl.where(o * p > 0, decay * p, 0.0)
    tl.store(P + i, p + neg_lr * (o + shrink), mask=ok)


def muon_post(p, o, scale, lr, decay):
    assert p.dtype == torch.float32 and o.dtype == torch.bfloat16 and p.is_contiguous() and o.is_contiguous()
    n = p.numel()
    _post_kernel[(triton.cdiv(n, 4096),)](p, o, n, scale, decay, -lr, BLOCK=4096, num_warps=8)
    torch.autograd.graph.increment_version(p)
