import math
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
import torch.nn as nn
import torch.nn.functional as F

from chrysalis.kernels.reference import copy_mix
from chrysalis.kernels import fp8
import torch.nn.attention.varlen  # noqa: F401 - registers the varlen attention operators
from chrysalis.kernels.depth_attn import dar_attn, dar_layer, dar_read2, dar_write
from chrysalis.kernels.moe_balance import quantile_balance
from chrysalis.kernels.grouped_gemm import FP8, _gmm, _weight_grad, grouped_linear, grouped_linear_mx, quantize_weight_mx, tile_map
from chrysalis.kernels.linear_ce import linear_softcap_ce
from chrysalis.kernels.rows import add_rows
from chrysalis.kernels.copy import copy_pointer


VOCAB, HEADS, HEAD_DIM, KV_HEADS, ATTN_EVERY = 65536, 4, 128, 2, 4
ROPE_FRAC, ROPE_THETA, SOFTCAP = 0.5, 100_000.0, 15.0
EXPERTS, TOPK, MOE_SCALE, COPY_ID = 128, 3, 2.5, 1
MOME_ROWS, MOME_SLOTS, MOME_GROUP = 32768, 24, 2
TOKENIZER = "tokenizer"


@dataclass
class Config:
    d: int
    layers: int
    d_ff: int


CONFIG = Config(256, 8, 640)


def saved_config(c):
    return Config(c["d"], c["layers"], c["d_ff"])


@dataclass
class Seq:
    cu32: torch.Tensor
    cu64: torch.Tensor
    pos: torch.Tensor
    max_len: int
    cu_cpu: torch.Tensor | None = None
    chunks: torch.Tensor | None = None


class _Rows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, table, idx, rows):
        ctx.table = table
        ctx.save_for_backward(idx)
        return rows[idx]

    @staticmethod
    def backward(ctx, g):
        idx, = ctx.saved_tensors
        t = ctx.table
        if t.grad is None:
            t.grad = torch.zeros_like(t)
        t.grad.index_put_((idx.reshape(-1),), g.reshape(-1, *t.shape[1:]).to(t.dtype), accumulate=True)
        return None, None, None


class Embedding(nn.Embedding):
    def __init__(self, vocab, d):
        super().__init__(vocab, d)
        self.mult = None

    def forward(self, idx):
        rows = self.weight if self.mult is None else self.mult.eff
        if torch.is_grad_enabled() and self.weight.requires_grad:
            return _Rows.apply(self.weight, idx, rows)
        return F.embedding(idx, rows)


class _Eff(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, eff):
        return eff.view_as(eff)

    @staticmethod
    def backward(ctx, g):
        return g, None


class Linear(nn.Linear):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mult = None

    def forward(self, x):
        return F.linear(x, self.weight if self.mult is None else _Eff.apply(self.weight, self.mult.eff), self.bias)


class Proj(Linear):
    def __init__(self, din, dout, heads=1, zero=False):
        super().__init__(din, dout, bias=False)
        self.heads = heads
        if zero:
            nn.init.zeros_(self.weight)


def _fused(fn):
    compiled = torch.compile(fn, dynamic=True)
    return lambda *t: (compiled if t[0].is_cuda else fn)(*t)


@_fused
def _scale(core, r, c):
    return (1 + r)[..., None] * core * (1 + c)[..., None, :]


@_fused
def _mult_grads(g, core, r, c):
    rr, cc = (1 + r)[..., None], (1 + c)[..., None, :]
    k = g * core
    gr, gc = (k * cc).sum(-1), (k * rr).sum(-2)
    g.mul_(rr * cc)
    return gr, gc


class Mult(nn.Module):
    def __init__(self, of, shape):
        super().__init__()
        *lead, n, m = shape
        self.of = of
        self.r = nn.Parameter(torch.zeros(*lead, n))
        self.c = nn.Parameter(torch.zeros(*lead, m))
        self.register_buffer("eff", None, persistent=False)
        self._synced = None

    @torch.no_grad()
    def effective(self, w):
        n, m = w.shape[-2:]
        x = w.detach().reshape(-1, n, m).float()
        return _scale(x, self.r.view(-1, n), self.c.view(-1, m)).view(w.shape)

    def sync(self, w):
        key = (fp8._steps[0], w._version, w.data_ptr())
        if key != self._synced:
            eff = self.effective(w)
            if self.eff is None or self.eff.shape != eff.shape:
                self.eff = eff
            else:
                self.eff.copy_(eff)
            self._synced = key


@torch.no_grad()
def pull_backs(pairs):
    groups = {}
    for w, mu in pairs:
        if w.grad is not None:
            groups.setdefault(w.shape if w.dim() == 2 else id(w), []).append((w, mu))
    join = lambda ts: ts[0] if len(ts) == 1 else torch.cat(ts)
    for group in groups.values():
        n, m = group[0][0].shape[-2:]
        stack = lambda ts, *s: join([t.view(-1, *s) for t in ts])
        W, G = stack([w.detach() for w, _ in group], n, m), stack([w.grad for w, _ in group], n, m)
        r, c = stack([mu.r.detach() for _, mu in group], n), stack([mu.c.detach() for _, mu in group], m)
        gr, gc = _mult_grads(G, W.float(), r, c)
        sizes = [w.numel() // (n * m) for w, _ in group]
        dw, dr, dc = (t.split(sizes) for t in (G, gr, gc))
        for (w, mu), gw, gr, gc in zip(group, dw, dr, dc):
            if len(group) > 1:
                w.grad.copy_(gw.view_as(w))
            for p, d in ((mu.r, gr), (mu.c, gc)):
                if d is not None:
                    p.grad = d.view_as(p) if p.grad is None else p.grad + d.view_as(p)


def mults(model):
    return [(getattr(m, mu.of), mu) for m in model.modules() for mu in m.children() if isinstance(mu, Mult)]


def mult_ids(model):
    return {id(p) for _, mu in mults(model) for p in mu.parameters()}


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), eps=self.eps) * (1 + self.w).to(x.dtype)


class GatedNorm(nn.Module):
    def __init__(self, dim, rank):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.down = Linear(dim, rank, bias=False)
        self.up = Linear(rank, dim, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        n = self.norm(x)
        return n * 2 * torch.sigmoid(self.up(F.silu(self.down(n))))


def rope(x, pos, frac, theta):
    r = int(x.shape[-1] * frac) // 2 * 2
    inv = theta ** (-torch.arange(0, r, 2, device=x.device, dtype=torch.float32) / r)
    ang = pos[:, None].float() * inv
    cos, sin = ang.cos()[:, None], ang.sin()[:, None]
    a, b = x[..., : r // 2].float(), x[..., r // 2: r].float()
    return torch.cat([a * cos - b * sin, a * sin + b * cos, x[..., r:].float()], -1).to(x.dtype)


def _table_read(table, idx, rows, a):
    if idx.dim() == 2:
        ok = (idx >= 0)[..., None, None]
        mem = (table[idx.clamp(min=0).remainder(rows)] * ok).sum(1) / ok.sum(1).clamp(min=1)
    else:
        mem = table[idx.remainder(rows)]
    return torch.gather(mem.unsqueeze(1).expand(-1, a.shape[1], -1, -1), 2, a.unsqueeze(-1).expand(-1, -1, -1, mem.shape[-1]))


class _TableRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, table, idx, rows, a, gacc):
        ctx.save_for_backward(idx, a, gacc)
        return _table_read(table, idx, rows, a)

    @staticmethod
    def backward(ctx, g):
        idx, a, gacc = ctx.saved_tensors
        add_rows(gacc, idx, a, g)
        return None, None, None, None, None


class MoME(nn.Module):
    def __init__(self, c, heads, hd):
        super().__init__()
        self.rows, self.slots, self.heads = MOME_ROWS, MOME_SLOTS, heads
        self.table = nn.Parameter(torch.zeros(self.rows, self.slots, hd))
        self.post = Proj(heads * hd, c.d)
        with torch.no_grad():
            nn.init.eye_(self.post.weight).mul_(0.25)
        # Distinct routes are essential when a memory table starts at zero.
        self.gate = Proj(c.d, heads * self.slots)
        s = (3 / c.d) ** 0.5
        nn.init.uniform_(self.gate.weight, -s, s)
        self.gate.bias = nn.Parameter(torch.zeros(heads * self.slots))
        self.mix = Proj(32, heads, zero=True)
        self.register_buffer("row_of", torch.arange(VOCAB) // MOME_GROUP)

    def row(self, idx):
        return torch.where(idx < 0, idx, self.row_of[idx.clamp(min=0)])

    def logits(self, x):
        return self.gate(x), self.mix(x[:, :self.mix.in_features])

    def forward(self, x, idx):
        idx = self.row(idx)
        g, m = self.logits(x)
        top, a = g.view(-1, self.heads, self.slots).float().topk(2, dim=-1)
        w = torch.sigmoid(top)
        w = w / w.sum(-1, keepdim=True)
        if self.table.grad is not None and torch.is_grad_enabled() and x.is_cuda:
            picked = _TableRead.apply(self.table, idx, self.rows, a, self.table.grad)
        else:
            picked = _table_read(self.table, idx, self.rows, a)
        return 2 * torch.sigmoid(m.float()).unsqueeze(-1) * (w.unsqueeze(-1) * picked.float()).sum(2)


class _SinkAttn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, sink, cu, max_len):
        y, lse, rng = torch.ops.torch_attn._varlen_attn(q, k, v, cu, cu, max_len, max_len, True, None, [-1, 0], True,
                                                        None, None, None)
        s = torch.sigmoid(lse - sink[:, None]).T[..., None]
        y = y * s.to(y.dtype)
        ctx.save_for_backward(q, k, v, y, lse, s, cu, rng)
        ctx.max_len = max_len
        return y

    @staticmethod
    def backward(ctx, dy):
        q, k, v, y, lse, s, cu, rng = ctx.saved_tensors
        dq, dk, dv = torch.ops.torch_attn._varlen_attn_backward(dy * s.to(dy.dtype), q, k, v, y, lse, cu, cu,
                                                                ctx.max_len, ctx.max_len, True, rng, None, [-1, 0])
        dsink = -((dy.float() * y.float()).sum(-1, keepdim=True) * (1 - s)).sum(0)[:, 0]
        return dq, dk, dv, dsink, None, None


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.h, self.kvh, self.hd = HEADS, KV_HEADS, HEAD_DIM
        self.qkv = Proj(c.d, (self.h + 2 * self.kvh) * self.hd, heads=self.h + 2 * self.kvh)
        self.qn, self.kn = RMSNorm(self.hd), RMSNorm(self.hd)
        self.gate = Linear(c.d, self.h * self.hd, bias=False)
        self.sink = nn.Parameter(torch.zeros(self.h))
        self.o = Proj(self.h * self.hd, c.d)
        for w in (self.qkv.weight, self.o.weight):
            w.data.mul_((3 * w.shape[1] / c.d) ** 0.5 / 2)
        self.mome = MoME(c, self.kvh, self.hd)
        self.canon = Canon(self.kvh * self.hd)

    def forward(self, x, seq, idx=None):
        n = x.shape[0]
        g = self.gate(x)
        q, k, v = self.qkv(x).view(n, -1, self.hd).split([self.h, self.kvh, self.kvh], dim=1)
        k = self.canon(k.reshape(n, -1), seq).view_as(k)
        q = rope(self.qn(q), seq.pos, ROPE_FRAC, ROPE_THETA)
        k = rope(self.kn(k), seq.pos, ROPE_FRAC, ROPE_THETA)
        q, k = q.to(v.dtype), k.to(v.dtype)
        y = _SinkAttn.apply(q, k, v, self.sink, seq.cu32, seq.max_len)
        return self.o((y * torch.sigmoid(g).view_as(y)).reshape(n, -1))


class LinearAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        from fla.modules import ShortConvolution

        # Keep value bandwidth while halving key width and recurrent state.
        self.h, self.dk, self.hd = HEADS, HEAD_DIM // 2, HEAD_DIM
        dims = self.h * (2 * self.dk + self.hd)
        self.qkv = Proj(c.d, dims, heads=dims // self.hd)
        self.conv = ShortConvolution(dims, kernel_size=4, activation="silu")
        self.b = Linear(c.d, self.h, bias=False)
        self.a = Linear(c.d, self.h, bias=False)
        self.A_log = nn.Parameter(torch.empty(self.h).uniform_(1, 16).log())
        dt = torch.exp(torch.empty(self.h).uniform_(math.log(1e-3), math.log(1e-1)))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.onorm = RMSNorm(self.hd)
        self.gate = Linear(c.d, self.h * self.hd, bias=False)
        self.o = Proj(self.h * self.hd, c.d, zero=True)
        self.h0 = nn.Parameter(torch.zeros(self.h, self.dk, self.hd))

    def _gate(self, g):
        return torch.sigmoid(g.view(-1, self.h, self.hd))

    def initial(self, seq):
        # FLA requires contiguous state. Materialize it only once per block.
        return self.h0.expand(seq.cu64.shape[0] - 1, -1, -1, -1).contiguous()

    def forward(self, x, seq, idx=None, h0=None):
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        from chrysalis.kernels import gdn  # noqa: F401 - sets the FLA tile choices on first use.

        n = x.shape[0]
        gate = self.gate(x)
        qkv, _ = self.conv(self.qkv(x)[None], cu_seqlens=seq.cu64, cu_seqlens_cpu=seq.cu_cpu, chunk_indices=seq.chunks)
        q, k, v = qkv.split((self.h * self.dk, self.h * self.dk, self.h * self.hd), dim=-1)
        q, k, v = (z.view(1, n, self.h, -1) for z in (q, k, v))
        bf = torch.bfloat16
        q, k, v = F.normalize(q.float(), dim=-1).to(bf), F.normalize(k.float(), dim=-1).to(bf), v.to(bf)
        beta = torch.sigmoid(self.b(x).float())[None].to(bf)
        g = -self.A_log.exp() * F.softplus(self.a(x).float() + self.dt_bias)
        h0 = self.initial(seq) if h0 is None else h0
        o, _ = chunk_gated_delta_rule(q, k, v, g[None].to(bf), beta, initial_state=h0, cu_seqlens=seq.cu64,
                                      cu_seqlens_cpu=seq.cu_cpu)
        o = self.onorm(o[0]) * self._gate(gate)
        return self.o(o.reshape(n, -1))


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.up, self.down = Proj(c.d, 3 * c.d_ff // 2), Proj(3 * c.d_ff // 2, c.d, zero=True)

    def forward(self, x):
        return self.down(F.relu(self.up(x)).square())


def dual_query(d):
    u = F.normalize(torch.randn(d), dim=0)
    return torch.stack([u, -u]) * 2e-5


class DualRes(nn.Module):
    def __init__(self, d, keep):
        super().__init__()
        self.query = nn.Parameter(dual_query(d))
        self.w = nn.Parameter(torch.zeros(4, 2 * d))
        self.bias = nn.Parameter(torch.zeros(4))
        self.scale = nn.Parameter(torch.full((2,), 1e-2))
        if keep:
            self.keep_w = nn.Parameter(torch.zeros(2 * d))
            self.keep_bias, self.keep_scale = nn.Parameter(torch.tensor(4.0)), nn.Parameter(torch.tensor(1e-2))


def shift(x, j, pos, fill=0):
    if j == 0:
        return x
    rolled = torch.roll(x, j, 0)
    mask = (pos >= j).view(-1, *([1] * (x.dim() - 1)))
    return torch.where(mask, rolled, fill)


class Canon(nn.Module):
    K = 4

    def __init__(self, dim):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(self.K, dim))

    def forward(self, x, seq):
        if torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(self._conv, x, seq.pos, use_reentrant=False)
        return self._conv(x, seq.pos)

    def _conv(self, x, pos):
        w = self.w.float()
        return (x.float() * (1 + w[0]) + sum(shift(x, j, pos).float() * w[j] for j in range(1, self.K))).to(x.dtype)


def bigram_rows(x, prev, rows):
    wrap = lambda v: torch.where(v >= 2**31, v - 2**32, v)
    return torch.where(prev < 0, rows - 1, torch.bitwise_xor(wrap(36313 * x), wrap(27191 * prev)).remainder(rows - 1))


class Bigram(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.table = nn.Parameter(torch.zeros(3145728, c.d, dtype=torch.bfloat16))
        self.lam = nn.Parameter(torch.tensor(0.1))

    def forward(self, idx, seq):
        if idx.dim() == 2:
            prev = torch.cat([shift(idx[:, -1:], 1, seq.pos, -1), idx[:, :-1]], 1)
        else:
            prev = shift(idx, 1, seq.pos, -1)
        rows = bigram_rows(idx.clamp(min=0), prev, len(self.table))
        grad = torch.is_grad_enabled() and self.table.requires_grad
        e = (_Rows.apply(self.table, rows, self.table) if grad else self.table[rows]).float()
        if idx.dim() == 2:
            ok = (idx >= 0).unsqueeze(-1)
            e = (e * ok).sum(1) / ok.sum(1).clamp(min=1)
        return self.lam * e


# NVFP4 on SM120. Two E2M1 values per byte, E4M3 scales over groups of
# sixteen. The backward pass consumes the rounded operands in BF16.
WEIGHT_GAIN = 256.0


@triton.jit
def _round16(group, scale, GAIN: tl.constexpr, BLOCK: tl.constexpr):
    scaled = group * (GAIN / scale.to(tl.float32))[:, None]
    lo, hi = tl.split(tl.reshape(scaled, (BLOCK // 2, 2)))
    q, a, b = tl.inline_asm_elementwise(
        "{ .reg .b8 pair; .reg .b32 halves;"
        " cvt.rn.satfinite.e2m1x2.f32 pair, $4, $3; cvt.u32.u8 $0, pair;"
        " cvt.rn.f16x2.e2m1x2 halves, pair; mov.b32 {$1, $2}, halves; }",
        constraints="=r,=h,=h,f,f", args=[lo, hi],
        dtype=(tl.uint32, tl.float16, tl.float16), is_pure=True, pack=1,
    )
    vals = tl.reshape(tl.join(a, b), (BLOCK // 16, 16)).to(tl.float32)
    rounded = vals * (scale.to(tl.float32) / GAIN)[:, None]
    return q, rounded


@triton.jit
def _pack_nvfp4(X, Q, S, Rounded, count, GAIN: tl.constexpr, BLOCK: tl.constexpr, SQUARE: tl.constexpr):
    block = tl.program_id(0)
    ix = block * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + ix, mask=ix < count, other=0.).to(tl.float32)
    if SQUARE:
        x = tl.maximum(0.0, x)
        x = (x * x).to(tl.bfloat16).to(tl.float32)
    group = tl.reshape(x, (BLOCK // 16, 16))
    peak = tl.max(tl.abs(group), 1) * GAIN
    scale = tl.clamp(peak / 6., 2.**-9, 448.).to(tl.float8e4nv)
    q, rounded = _round16(group, scale, GAIN, BLOCK)
    if GAIN == 256.0:
        # Four Over Six on weights. Reuse the choice for all microbatches.
        s4 = tl.clamp(peak / 4., 2.**-9, 448.).to(tl.float8e4nv)
        q4, r4 = _round16(group, s4, GAIN, BLOCK)
        err4, err6 = r4 - group, rounded - group
        better = tl.sum(err4 * err4, 1) < tl.sum(err6 * err6, 1)
        scale = tl.where(better, s4.to(tl.float32), scale.to(tl.float32)).to(tl.float8e4nv)
        rounded = tl.where(better[:, None], r4, rounded)
        pairs = tl.where(better[:, None], tl.reshape(q4, (BLOCK // 16, 8)), tl.reshape(q, (BLOCK // 16, 8)))
        q = tl.reshape(pairs, (BLOCK // 2,))
    tl.store(Rounded + ix, tl.reshape(rounded, (BLOCK,)), mask=ix < count)
    iq = block * (BLOCK // 2) + tl.arange(0, BLOCK // 2)
    iscale = block * (BLOCK // 16) + tl.arange(0, BLOCK // 16)
    tl.store(Q + iq, q.to(tl.uint8), mask=iq < count // 2)
    tl.store(S + iscale, scale, mask=iscale < count // 16)


def pack_nvfp4(x, gain, square=False):
    assert x.is_contiguous() and x.shape[-1] % 16 == 0
    q = torch.empty(x.numel() // 2, device=x.device, dtype=torch.uint8)
    s = torch.empty(x.numel() // 16, device=x.device, dtype=torch.float8_e4m3fn)
    rounded = torch.empty_like(x, dtype=torch.bfloat16)
    _pack_nvfp4[(triton.cdiv(x.numel(), 2048),)](x, q, s, rounded, x.numel(), gain, 2048, square, num_warps=4)
    return q, s, rounded


@triton.jit
def _expert_nvfp4(A, B, SA, SB, C, Experts, Row, Offsets, Order, N: tl.constexpr, K: tl.constexpr,
             GATHER: tl.constexpr, INV: tl.constexpr, BK: tl.constexpr):
    tile = tl.program_id(1)
    e = tl.load(Experts + tile)
    if e < 0:
        return
    m = tl.load(Row + tile) + tl.arange(0, 128)
    valid = m < tl.load(Offsets + e + 1)
    n = tl.program_id(0) * 128 + tl.arange(0, 128)
    order = tl.load(Order + m, mask=valid, other=0)
    src = order if GATHER else tl.where(valid, m, 0)
    dst = m if GATHER else order
    w = e * N + tl.minimum(n, N - 1)
    acc = tl.zeros((128, 128), tl.float32)
    for i in range(0, K, BK):
        k = i // 2 + tl.arange(0, BK // 2)
        s = i // 16 + tl.arange(0, BK // 16)
        a = tl.load(A + src[:, None] * (K // 2) + k[None, :], k[None, :] < K // 2, other=0)
        b = tl.load(B + w[:, None] * (K // 2) + k[None, :], k[None, :] < K // 2, other=0)
        sa = tl.load(SA + src[:, None] * (K // 16) + s[None, :], s[None, :] < K // 16, other=0.)
        sb = tl.load(SB + w[:, None] * (K // 16) + s[None, :], s[None, :] < K // 16, other=0.)
        acc = tl.dot_scaled(a, sa, "e2m1", tl.trans(b), sb, "e2m1", acc)
    tl.store(C + dst[:, None] * N + n[None, :], acc * INV, mask=valid[:, None] & (n[None, :] < N))


class ExpertLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, cache, offsets, experts, rows, grad, x_rows, inverse, y_rows, stage):
        weight, ws, wb = cache
        # Squared ReLU in the down projection has a much larger range.
        gain = 32.0 if x_rows is not None else 2.0
        a, sa, xb = pack_nvfp4(x.contiguous(), gain, x_rows is None)
        ctx.save_for_backward(xb, wb, offsets, experts, rows, grad, x_rows, inverse, y_rows, stage,
                              x if x_rows is None else None)
        n, k = w.shape[1:]
        order = x_rows if x_rows is not None else y_rows
        out = torch.empty(order.shape[0], n, device=x.device, dtype=torch.bfloat16)
        _expert_nvfp4[(triton.cdiv(n, 128), experts.numel())](
            a, weight, sa, ws, out, experts, rows, offsets, order, n, k, x_rows is not None,
            1.0 / (gain * WEIGHT_GAIN), 256, num_warps=4, num_stages=1,
        )
        return out

    @staticmethod
    def backward(ctx, grad):
        xb, wb, offs, experts, rows, gacc, x_rows, inv, y_rows, stage, gu = ctx.saved_tensors
        g = grad.contiguous()
        gx = _gmm(g, wb, offs, (experts, rows), transpose_b=False, a_rows=y_rows)
        if x_rows is not None:
            gx = gx[inv].view(xb.shape[0], -1, xb.shape[1]).sum(1)
        else:
            gx = gx * (2 * F.relu(gu))
        gw = _weight_grad(ctx, g, xb, offs, wb.shape[0], gacc, g_rows=y_rows, x_rows=x_rows, stage=stage)
        return gx, gw, None, None, None, None, None, None, None, None, None


class MoE(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.E, self.k, self.scale, self._step_scores = EXPERTS, TOPK, MOE_SCALE, []
        f = c.d_ff // (TOPK + 1)
        self.router = nn.Linear(c.d, self.E, bias=False)
        self.register_buffer("bias", torch.zeros(self.E))
        self.register_buffer("load", torch.zeros(self.E))
        bound = 1 / math.sqrt(c.d)
        self.hid = 3 * f // 2
        self.w_gu = nn.Parameter(torch.empty(self.E, self.hid, c.d).uniform_(-bound, bound))
        self.w_down = nn.Parameter(torch.zeros(self.E, c.d, self.hid))
        self.register_buffer("wb_gu", torch.empty(self.w_gu.shape, dtype=torch.bfloat16), persistent=False)
        self.register_buffer("wb_down", torch.empty(self.w_down.shape, dtype=torch.bfloat16), persistent=False)
        self._synced = None
        self.stage = {"gu": None, "down": None}
        self.mult_gu = self.mult_down = None
        self.fp8 = self.nv4 = False
        self.shared = MLP(Config(c.d, c.layers, f))

    def _act(self, gu):
        return F.relu(gu).square().to(torch.bfloat16)

    @torch.no_grad()
    def sync(self, grad=False):
        if grad:
            for name in ("gu", "down"):
                w = getattr(self, "w_" + name)
                if w.grad is None and w.requires_grad:
                    w.grad = torch.zeros_like(w)
                    self.stage[name] = torch.empty_like(w, dtype=torch.bfloat16) if w.is_cuda else None
        # Inner dense updates leave the routed parameters unchanged.
        key = tuple((w._version, w.data_ptr()) for w in (self.w_gu, self.w_down))
        if self.mult_gu is not None:
            key += tuple(p._version for mu in (self.mult_gu, self.mult_down) for p in (mu.r, mu.c))
        if key != self._synced:
            for name in ("gu", "down"):
                self.cache(name, getattr(self, "w_" + name))
            self._synced = key

    @torch.no_grad()
    def cache(self, name, w):
        mu = getattr(self, "mult_" + name)
        w = w if mu is None else mu.effective(w)
        if self.nv4:
            vals = pack_nvfp4(w.contiguous(), WEIGHT_GAIN)
            for buf, val in zip(("w4_", "s4_", "wb_"), vals):
                getattr(self, buf + name).copy_(val)
        elif self.fp8:
            for buf, val in zip(("w8_", "ws_", "w8t_", "wts_"), quantize_weight_mx(w)):
                getattr(self, buf + name).copy_(val)
        else:
            getattr(self, "wb_" + name).copy_(w)

    def use_nvfp4(self):
        self.nv4, self._synced = True, None
        for name in ("gu", "down"):
            w = getattr(self, "w_" + name)
            for key, width, dtype in (("w4_", 2, torch.uint8), ("s4_", 16, FP8)):
                buf = torch.empty(w.numel() // width, dtype=dtype, device=w.device)
                self.register_buffer(key + name, buf, persistent=False)

    def use_fp8(self):
        self.fp8, self._synced = True, None
        for name in ("gu", "down"):
            w = getattr(self, "w_" + name)
            E, N, K = w.shape
            self.register_buffer("w8_" + name, torch.empty(E, N, K, dtype=FP8, device=w.device), persistent=False)
            self.register_buffer("w8t_" + name, torch.empty(E, K, N, dtype=FP8, device=w.device), persistent=False)
            self.register_buffer("ws_" + name, torch.empty(E, N, K // 32, dtype=torch.uint8, device=w.device),
                                 persistent=False)
            self.register_buffer("wts_" + name, torch.empty(E, K, N // 32, dtype=torch.uint8, device=w.device),
                                 persistent=False)
            self.register_buffer("wb_" + name, torch.empty(0, device=w.device), persistent=False)

    def forward(self, x):
        if not torch.compiler.is_compiling():
            self.sync(torch.is_grad_enabled())
        n, d = x.shape
        scores = torch.sqrt(F.softplus(self.router(x).float()))
        idx = (scores + self.bias).topk(self.k, dim=-1).indices
        w = scores.gather(1, idx)
        w = w / w.sum(-1, keepdim=True) * self.scale
        e = idx.flatten()
        order = torch.argsort(e.to(torch.uint8) if self.E <= 256 else e, stable=True)
        inv = torch.empty_like(order).scatter_(0, order, torch.arange(order.numel(), device=order.device))
        counts = torch.zeros(self.E, dtype=e.dtype, device=e.device).scatter_add_(0, e, torch.ones_like(e))
        if self.training:
            self._pending = (counts, scores[::4].clone())
        offs = F.pad(counts.cumsum(0), (1, 0)).to(torch.int32)
        tiles = tile_map(counts, n * self.k)
        xb = x.to(torch.bfloat16)
        out = self._experts(xb, order, inv, offs, tiles)
        y = (out.view(n, self.k, d).float() * w[..., None]).sum(1)
        return y.to(x.dtype) + self.shared(x)

    def _experts(self, xb, order, inv, offs, tiles):
        gu = self._grouped("gu", xb, offs, tiles, x_rows=(order // self.k).int(), inv=inv)
        return self._grouped("down", gu if self.nv4 else self._act(gu), offs, tiles, y_rows=order.int())

    def _grouped(self, name, x, offs, tiles, **rows):
        w = getattr(self, "w_" + name)
        if self.nv4:
            cached = tuple(getattr(self, key + name) for key in ("w4_", "s4_", "wb_"))
            return ExpertLinear.apply(x, w, cached, offs, *tiles, w.grad, rows.get("x_rows"),
                                      rows.get("inv"), rows.get("y_rows"), self.stage[name])
        if self.fp8:
            wq = tuple(getattr(self, buf + name) for buf in ("w8_", "ws_", "w8t_", "wts_"))
            return grouped_linear_mx(x, w, wq, offs, tiles, w.grad, stage=self.stage[name], **rows)
        return grouped_linear(x, w, offs, tiles, getattr(self, "wb_" + name), w.grad, stage=self.stage[name], **rows)

    @torch.no_grad()
    def commit(self):
        if getattr(self, "_pending", None) is not None:
            counts, out = self._pending
            self.load += counts
            self._step_scores.append(out.clone())
            self._pending = None

    @torch.no_grad()
    def step_balance(self, iters=4):
        if self._step_scores:
            self.bias.copy_(quantile_balance(torch.cat(self._step_scores), self.bias, self.k, iters, 1))
            self._step_scores = []

    @torch.no_grad()
    def balance(self):
        load = self.load / self.load.sum().clamp_min(1)
        self.load.zero_()
        return load.max() / load.mean().clamp_min(1e-9)


class Block(nn.Module):
    def __init__(self, c, full, moe=False):
        super().__init__()
        self.n1, self.n2 = GatedNorm(c.d, c.d // 8), GatedNorm(c.d, c.d // 8)
        self.mix = Attention(c) if full else LinearAttention(c)
        self.loop = False
        self.mlp = MoE(c) if moe else MLP(c)
        self.canon = Canon(c.d)
        self.dar1, self.dar2 = DualRes(c.d, keep=False), DualRes(c.d, keep=True)

    def queries(self):
        return torch.stack([self.dar1.query, self.dar2.query])

    def forward(self, x, seq, idx, depth):
        beta, o, lse, q, dtype = depth
        d = self.dar2
        if self.loop:
            # Two tied half-steps. Each visit restarts at the document boundary.
            h0 = self.mix.initial(seq)
            u = self.mix(self.n1(x), seq, idx, h0)
            v = self.mix(self.n1(x + 0.5 * u), seq, idx, h0)
            u = 0.5 * (u + v)
        else:
            u = self.mix(self.n1(x), seq, idx)
        x, beta2, rho = dar_read2(o, lse, u, beta, None, q, d.w, d.bias, d.scale, d.keep_w, d.keep_bias, d.keep_scale)
        h = self.n2(x)
        ff = self.canon(self.mlp(h), seq)
        if isinstance(self.mix, Attention) and idx is not None:
            # Read lexical memory using this token's context after global attention.
            memory = self.mix.mome
            ff = ff + memory.post(memory(h, idx).flatten(1)).to(ff.dtype)
        return dar_write(u, beta, None, rho, beta2, ff, dtype)


class Pointer(nn.Module):
    def __init__(self, d, copy_id, dim=128):
        super().__init__()
        self.copy_id = copy_id
        self.qk = nn.Parameter(torch.empty(2 * dim, d).uniform_(-(3 / d) ** 0.5, (3 / d) ** 0.5))
        self.sink = nn.Parameter(torch.randn(dim) * dim ** -0.5)
        self.gain = nn.Parameter(torch.ones(()))
        self.mult = None

    def project(self, h):
        qk = self.qk if self.mult is None else _Eff.apply(self.qk, self.mult.eff)
        q, k = F.linear(h.to(torch.bfloat16), qk.to(torch.bfloat16)).chunk(2, -1)
        q = (F.rms_norm(q.float(), (q.shape[-1],)) * self.gain).to(torch.bfloat16)
        return q, F.rms_norm(k.float(), (k.shape[-1],)).to(torch.bfloat16)

    def forward(self, h, idx, y, seq):
        q, k = self.project(h)
        return copy_pointer(q, k, self.sink, idx, y, seq.cu32)

    def log_mix(self, logits, q, k, tok, valid):
        with torch.autocast(q.device.type, enabled=False):
            D = q.shape[1]
            s = (q.float() @ k.float().T * D ** -0.5).masked_fill(~valid, float("-inf"))
            a = torch.cat([s, (q.float() @ self.sink.float() * D ** -0.5)[:, None]], 1).softmax(1)
            p_copy = torch.zeros(logits.shape, device=logits.device).scatter_add_(1, tok.expand(len(q), -1), a[:, :-1])
            lp = logits.float().log_softmax(-1)
            c = self.copy_id
            p = copy_mix(lp.exp(), lp[:, c:c + 1].exp(), p_copy, a[:, -1:])
            p[:, c] = 0
            return p.clamp(min=1e-30).log()


class Model(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.embed = Embedding(VOCAB, c.d)
        self.blocks = nn.ModuleList(Block(c, full=i % ATTN_EVERY == ATTN_EVERY - 1, moe=i >= 1 and i % 2 == 1)
                                    for i in range(c.layers))
        # Refine the state immediately before each global attention layer.
        for i in range(ATTN_EVERY - 2, c.layers - 1, ATTN_EVERY):
            self.blocks[i].loop = True
        self.final_dar = nn.Parameter(dual_query(c.d))
        self._blocks = list(self.blocks)
        self.norm = RMSNorm(c.d)
        self.head = nn.Linear(c.d, VOCAB, bias=False)
        nn.init.zeros_(self.head.weight)
        self.pointer = Pointer(c.d, COPY_ID)
        self.moes = [b.mlp for b in self.blocks if isinstance(b.mlp, MoE)]
        self.momes = [b.mix.mome for b in self.blocks if isinstance(b.mix, Attention)]
        self.fp8_layers = []
        self.bigram = Bigram(c)
        for parent in list(self.modules()):
            for name, m in list(parent.named_children()):
                if isinstance(m, (Linear, Embedding)):
                    m.mult = Mult("weight", m.weight.shape)
            if isinstance(parent, MoE):
                parent.mult_gu = Mult("w_gu", parent.w_gu.shape)
                parent.mult_down = Mult("w_down", parent.w_down.shape)
            if isinstance(parent, Pointer):
                parent.mult = Mult("qk", parent.qk.shape)
        self.eff_layers = [m for m in self.modules() if isinstance(m, (Linear, Embedding, Pointer)) and m.mult is not None]

    def forward(self, idx, seq, targets=None):
        # Finish the full-vocabulary phase with higher-precision experts.
        if isinstance(targets, dict) and targets.get("fp8", False):
            for m in self.moes:
                if m.nv4:
                    m.nv4, m._synced = False, None
        h = self.trunk(idx, seq)
        if targets is None:
            return self.predict(h, idx, seq)
        t = targets if isinstance(targets, dict) else {"ids": targets, "y": targets}
        opts = dict(weights=t.get("weights"), candidates=t.get("candidates"), copy=COPY_ID)
        if t["y"].dim() == 1:
            opts["p_copy"], opts["a_sink"] = self.pointer(h, idx, t["y"], seq)
        if opts["candidates"] is not None:
            return self.sampled_head(h, t["ids"], opts)
        fp8 = t.get("fp8", False)
        return linear_softcap_ce(h.to(torch.bfloat16), self.head.weight, t["ids"], SOFTCAP, accumulate=True, chunk=4096,
                                 fp8=fp8, fp8_weight=self._head8() if fp8 else None, **opts)

    def sampled_head(self, h, ids, opts):
        # Reuse the full head scale for all eight microbatches. Rotate the copy
        # column to slot zero on device, keeping masked targets out of the loss.
        cand = opts.pop("candidates")
        n = cand.numel()
        pos = torch.arange(n, device=h.device)
        col = pos.new_full((VOCAB,), -1).scatter_(0, cand, pos)
        copy = col[COPY_ID]
        torch._assert_async(copy >= 0, "copy token missing")
        selected = cand[(pos + copy) % n]
        lookup = col[ids.clamp_min(0)]
        mapped = torch.where((ids < 0) | (lookup < 0), -1, (lookup - copy) % n)
        opts["copy"] = 0
        w = self.head.weight
        sub = _Rows.apply(w, selected, w)
        w8, _, inv = self._head8()
        block = w8.view(torch.uint8).index_select(0, selected).view(w8.dtype)
        return linear_softcap_ce(h.to(torch.bfloat16), sub, mapped, SOFTCAP, chunk=4096, fp8=True,
                                 fp8_weight=(block, block.t().contiguous(), inv), **opts)

    @torch.no_grad()
    def merge(self):
        for m in list(self.modules()):
            for name, mu in list(m.named_children()):
                if isinstance(mu, Mult):
                    w = getattr(m, mu.of)
                    w.copy_(mu.effective(w))
                    setattr(m, name, None)
        self.eff_layers = []
        return self

    @torch.no_grad()
    def _head8(self):
        w = self.head.weight
        key = (fp8._steps[0], w._version, w.data_ptr())
        if getattr(self, "_head8_key", None) != key:
            self._head8_w, self._head8_key = fp8._quantize_weight(w.detach()), key
        return self._head8_w

    def logits(self, h):
        logits = self.head(h).float()
        return SOFTCAP * torch.tanh(logits / SOFTCAP)

    def predict(self, h, idx, seq, rows=None):
        mix, rows = self.mixture(h, idx, seq), torch.arange(len(h), device=h.device) if rows is None else rows
        return torch.cat([mix(self.logits(h[r]), r) for r in rows.split(256)])

    def mixture(self, h, idx, seq):
        q, k = self.pointer.project(h)
        cu = seq.cu_cpu if seq.cu_cpu is not None else seq.cu64.cpu()
        lengths = cu.long().diff()
        seg = torch.repeat_interleave(torch.arange(len(lengths)), lengths).to(idx.device)
        at = torch.arange(len(idx), device=idx.device)

        def valid(rows):
            return (seg[None, :] == seg[rows, None]) & (at[None, :] < rows[:, None])

        return lambda logits, rows: self.pointer.log_mix(logits, q[rows], k, idx, valid(rows))

    def trunk(self, idx, seq):
        if not torch.compiler.is_compiling():
            for m in self.moes:
                m.sync(torch.is_grad_enabled())
            for m in self.fp8_layers:
                m.sync()
            for m in self.eff_layers:
                m.mult.sync(getattr(m, m.mult.of))
            for m in self.momes:
                if torch.is_grad_enabled() and m.table.requires_grad and m.table.grad is None and m.table.is_cuda:
                    m.table.grad = torch.zeros_like(m.table)
            if seq.chunks is None and idx.is_cuda:
                from fla.ops.utils.index import prepare_chunk_indices
                seq.chunks = prepare_chunk_indices(seq.cu64, 64, cu_seqlens_cpu=seq.cu_cpu)
                torch._dynamo.maybe_mark_dynamic(seq.chunks, 0)
        if idx.dim() == 2:
            m = (idx >= 0).unsqueeze(-1)
            x = (self.embed(idx.clamp(min=0)) * m).sum(1) / m.sum(1).clamp(min=1)
        else:
            x = self.embed(idx)
        x = x + self.bigram(idx, seq)
        dt = torch.bfloat16
        dev = x.device.type
        act = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else x.dtype
        qs = self.queries()
        sources = [x.to(dt)[:, None].expand(-1, 2, -1)]
        for i, b in enumerate(self.blocks):
            d = self._blocks[i].dar1
            x, beta, o, lse, sources = dar_layer(sources, qs[i], d.w, d.bias, d.scale, act)
            x = b(x, seq, idx, (beta, o, lse, qs[i][1], dt))
            sources = sources + [x]
        o, lse, _ = dar_attn(sources, qs[-1])
        return self.tail(o)

    def queries(self):
        return [b.queries() for b in self._blocks] + [self.final_dar[None]]

    def tail(self, o):
        return self.norm(o[0].sum(1))


def soft_targets(y, prefix=None, lam=0.0):
    ids, w = [y[:, None]], [torch.ones_like(y, dtype=torch.float32)[:, None]]
    if prefix is not None and lam > 0:
        ids.append(torch.where(y >= 0, prefix[y.clamp(min=0)], -1)[:, None])
        w.append(torch.full_like(w[0], lam))
    ids, w = torch.cat(ids, 1), torch.cat(w, 1)
    ids = torch.where(y[:, None] >= 0, ids, -1)
    return ids, torch.where(ids >= 0, w, 0.0)


def matmul_params(model, blocks_only=False):
    total, merged = 0, mult_ids(model)
    for n, p in model.named_parameters():
        if (n.startswith("embed") or n.endswith(("mome.table", "bigram.table"))
                or (blocks_only and not n.startswith("blocks")) or id(p) in merged):
            continue
        share = TOPK / EXPERTS if n.split(".")[-1] in ("w_gu", "w_down") else 1
        total += p.numel() * share
    # Count repeated mixer work once more, without increasing stored parameters.
    for b in model.blocks:
        if b.loop:
            total += sum(p.numel() for mod in (b.n1, b.mix) for p in mod.parameters() if id(p) not in merged)
    return int(total)


def flops_per_token(model, seq_len):
    n_full = sum(isinstance(b.mix, Attention) for b in model.blocks)
    return 6 * matmul_params(model) + 6 * n_full * HEADS * HEAD_DIM * seq_len


FP8_MIN_ELEMS = 512 * 1024


def to_fp8(model):
    before = [p for p in model.parameters()]
    for parent in list(model.modules()):
        for name, m in list(parent.named_children()):
            if (type(m) in (nn.Linear, Linear, Proj) and m is not model.head and name != "router" and m.bias is None
                    and min(m.in_features, m.out_features) >= 256 and m.in_features * m.out_features >= FP8_MIN_ELEMS
                    and m.in_features % 16 == 0 and m.out_features % 16 == 0):
                setattr(parent, name, fp8.Linear.from_linear(m))
    model.fp8_layers = [m for m in model.modules() if isinstance(m, fp8.Linear)]
    model.eff_layers = [m for m in model.modules() if isinstance(m, (Linear, Embedding, Pointer)) and m.mult is not None]
    after = {id(p) for p in model.parameters()}
    assert all(id(p) in after for p in before), "FP8 conversion replaced parameters; optimizers would go stale"
    for m in model.modules():
        if isinstance(m, MoE) and m.w_gu.shape[2] >= 768:
            m.use_fp8()
    # Keep the final routed block, routers, updates and scoring in higher precision.
    if model.head.weight.is_cuda and torch.cuda.get_device_capability() == (12, 0):
        for m in model.moes[:-1]:
            if not m.fp8:
                m.use_nvfp4()
    return model


def tune_gemms(path, per_solution_ms=10):
    import os

    tun = torch.cuda.tunable
    tun.set_filename(path)
    if os.path.exists(path):
        tun.read_file(path)
    tun.set_numerical_check_tolerances(True, 1e-30, 1e-30)
    tun.set_max_tuning_duration(per_solution_ms)
    tun.set_rotating_buffer_size(0)
    tun.enable(True)
    tun.tuning_enable(True)


def compile_blocks(model, graphs):
    import torch._dynamo.config as dc

    for name in ("recompile_limit", "cache_size_limit"):
        if hasattr(dc, name):
            setattr(dc, name, max(getattr(dc, name), 4 * len(model.blocks) + 16))
    for name in ("accumulated_recompile_limit", "accumulated_cache_size_limit"):
        if hasattr(dc, name):
            setattr(dc, name, max(getattr(dc, name), 1024))
    mode = "reduce-overhead" if graphs else None
    for i, b in enumerate(model.blocks):
        model.blocks[i] = torch.compile(b, mode=mode)
    model.queries, model.tail = torch.compile(model.queries, mode=mode), torch.compile(model.tail, mode=mode)
    return model
