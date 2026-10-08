import math
import re
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from kernels.reference import copy_mix
from kernels import fp8, metal

try:
    from torch.nn.attention.varlen import varlen_attn
    from kernels.depth_attn import dar_attn, dar_layer, dar_read2, dar_write
    from kernels.moe_balance import quantile_balance
    from kernels.grouped_gemm import FP8, grouped_linear, grouped_linear_mx, quantize_weight_mx, tile_map
    from kernels.linear_ce import linear_softcap_ce
    from kernels.rows import add_rows
    from kernels.copy import copy_pointer
except ImportError:
    from kernels.reference import dar_attn as _dar_attn, dar_read, dar_read2 as _dar_read2, dar_write as _dar_write

    def dar_metal(*ts):
        return (METAL and not torch.compiler.is_compiling()
                and all(t is None or torch.is_tensor(t) and metal.dar_fits(t) for t in ts))

    def dar_attn(sources, qs, rows=2048):
        if dar_metal(sources):
            return (*metal.dar_attn(sources, qs, 1e-5), sources)
        n = sources[0].shape[0]
        if n <= rows:
            return (*_dar_attn(sources, qs), sources)
        parts = [_dar_attn([s[a:a + rows] for s in sources], qs) for a in range(0, n, rows)]
        return torch.cat([o for o, _ in parts], 1), torch.cat([lse for _, lse in parts], 1), sources

    def dar_layer(sources, qs, w, bias, scale, dtype):
        if dtype == torch.bfloat16 and dar_metal(sources):
            return (*metal.dar_layer(sources, qs, w, bias, scale, 1e-5), sources)
        out, lse, sources = dar_attn(sources, qs)
        x, beta = dar_read(out[0], w, bias, scale)
        return x.to(dtype), beta, out[1].to(dtype), lse[1], sources

    def dar_read2(out, lse, u, beta, y, q, w, bias, scale, kw, kbias, kscale):
        if dar_metal(out, u, y):
            return metal.dar_read2(out, lse, u, beta, y, q, w, bias, scale, kw, kbias, kscale, 1e-5)
        return _dar_read2(out, lse, u, beta, y, q, w, bias, scale, kw, kbias, kscale)

    def dar_write(u, beta, y, rho, beta2, m, dtype):
        if dtype == torch.bfloat16 and m.dtype in (torch.bfloat16, torch.float32) and dar_metal(u, y):
            return metal.dar_write(u, beta, y, rho, beta2, m)
        return _dar_write(u, beta, y, rho, beta2, m, dtype)

METAL = metal.available()


def as_bf16(x):
    xb = getattr(x, "_bf16", None)
    return xb if xb is not None else x.to(torch.bfloat16)


def fast_mps(x):
    return (METAL and x.is_mps and torch.is_autocast_enabled("mps") and not torch.is_grad_enabled()
            and torch.get_autocast_dtype("mps") == torch.bfloat16 and not torch.compiler.is_compiling())


VOCAB, HEADS, HEAD_DIM, KV_HEADS, ATTN_EVERY = 65536, 6, 128, 2, 4
ROPE_FRAC, ROPE_THETA, SOFTCAP = 0.5, 100_000.0, 10.0
EXPERTS, TOPK, MOE_SCALE, COPY_ID = 128, 3, 2.5, 1
MOME_ROWS, MOME_SLOTS, MOME_GROUP = 32768, 24, 2
TOKENIZER = "tokenizer"


@dataclass
class Config:
    d: int
    layers: int
    d_ff: int


WIDE, NARROW = Config(768, 12, 2048), Config(384, 8, 1024)


def saved_config(c):
    return Config(c["d"], c["layers"], c["d_ff"])


@dataclass
class Seq:
    cu32: torch.Tensor
    cu64: torch.Tensor
    pos: torch.Tensor
    max_len: int
    cu_cpu: torch.Tensor | None = None
    parent: list | None = None
    prefix: dict | None = None
    capture: dict | None = None
    plans: dict = field(default_factory=dict, repr=False)
    chunks: torch.Tensor | None = None
    recompute: bool = False


def _segments(seq):
    cu = (seq.cu_cpu if seq.cu_cpu is not None else seq.cu64.cpu()).long()
    parent = torch.tensor(seq.parent, dtype=torch.long) if seq.parent is not None else torch.full((len(cu) - 1,), -1)
    return cu[:-1], cu[1:] - cu[:-1], parent


def tree_taps(seq, dists, tail=0):
    start, length, parent = _segments(seq)
    n = int(start[-1] + length[-1])
    seg = torch.repeat_interleave(torch.arange(len(start)), length)
    loc, up = torch.arange(n) - start[seg], parent[seg]
    pstart, plen = start[up.clamp(min=0)], torch.where(up >= 0, length[up.clamp(min=0)], 0)
    out = []
    for d in dists:
        before = d - plen - loc
        out.append(torch.where(loc >= d, torch.arange(n) - d, torch.where(before <= 0, pstart + plen + loc - d,
                                                                          torch.where(before <= tail, n + 1 + tail - before, n))))
    return torch.stack(out)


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
        if fast_mps(x) and x.dtype == torch.float32 and x.dim() == 2 and x.shape[1] % 4 == 0:
            n, nb = metal.gated_norm_in(x, self.norm.w, self.norm.eps)
            out, out._bf16 = metal.gated_norm_out(n, self.up(F.silu(self.down(nb))))
            return out
        n = self.norm(x)
        return n * 2 * torch.sigmoid(self.up(F.silu(self.down(n))))


def rope_angles(seq, frac, theta, D):
    key = ("rope", frac, theta, D)
    if key not in seq.plans:
        r = int(D * frac) // 2 * 2
        inv = theta ** (-torch.arange(0, r, 2, device=seq.pos.device, dtype=torch.float32) / r)
        ang = seq.pos[:, None].float() * inv
        seq.plans[key] = (ang.cos().contiguous(), ang.sin().contiguous())
    return seq.plans[key]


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
        s = (3 / c.d) ** 0.5
        self.table = nn.Parameter(torch.empty(self.rows, self.slots, hd).uniform_(-s, s))
        self.gate = Proj(c.d, heads * self.slots, zero=True)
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
        x = as_bf16(x) if fast_mps(x) else x
        g = self.gate(x)
        q, k, v = self.qkv(x).view(n, -1, self.hd).split([self.h, self.kvh, self.kvh], dim=1)
        k = self.canon(k.reshape(n, -1), seq).view_as(k)
        if idx is not None:
            if fast_mps(x) and idx.dim() == 1:
                v = metal.mome_values(self.mome.table, self.mome.row(idx), *self.mome.logits(x), v)
            else:
                v = v + self.mome(x, idx).to(v.dtype)
        if fast_mps(x) and q.dtype == torch.bfloat16:
            cos, sin = rope_angles(seq, ROPE_FRAC, ROPE_THETA, self.hd)
            q = metal.qk_norm_rope(q, self.qn.w, cos, sin, self.qn.eps)
            k = metal.qk_norm_rope(k, self.kn.w, cos, sin, self.kn.eps)
        else:
            q = rope(self.qn(q), seq.pos, ROPE_FRAC, ROPE_THETA)
            k = rope(self.kn(k), seq.pos, ROPE_FRAC, ROPE_THETA)
        q, k = q.to(v.dtype), k.to(v.dtype)
        if x.is_cuda:
            y = _SinkAttn.apply(q, k, v, self.sink, seq.cu32, seq.max_len)
            return self.o((y * torch.sigmoid(g).view_as(y)).reshape(n, -1))
        y, lse = self._attend_packed(q, k, v, seq)
        if seq.capture is not None:
            seq.capture[self] = (k[: seq.capture["n"]], v[: seq.capture["n"]])
        if seq.prefix is not None:
            y, lse = self._prefix(q, y, lse, *seq.prefix[self])
        if fast_mps(x):
            return self.o(metal.attn_gates(y, lse, self.sink, g).reshape(n, -1))
        y = y * torch.sigmoid(lse - self.sink[:, None]).T[..., None].to(y.dtype)
        return self.o((y * torch.sigmoid(g).view_as(y)).reshape(n, -1))

    def _prefix(self, q, y, lse, pk, pv, rows=1024):
        n, rep, D = q.shape[0], self.h // self.kvh, self.hd
        k32, vt = pk.float().permute(1, 2, 0), pv.transpose(0, 1)
        out, out_lse = torch.empty_like(y), torch.empty_like(lse)
        for a in range(0, n, rows):
            b = min(rows, n - a)
            qb = q[a:a + b].view(b, self.kvh, rep, D).permute(1, 2, 0, 3).reshape(self.kvh, rep * b, D)
            with torch.autocast(q.device.type, enabled=False):
                s = (qb.float() @ k32) / math.sqrt(D)
                m = s.logsumexp(-1)
                y2 = (s.sub_(m[..., None]).exp_().to(pv.dtype) @ vt).float()
            y2 = y2.view(self.kvh, rep, b, D).permute(2, 0, 1, 3).reshape(b, self.h, D)
            l1, l2 = lse[:, a:a + b], m.reshape(self.h, b)
            tot = torch.logaddexp(l1, l2)
            out[a:a + b] = (y[a:a + b].float() * (l1 - tot).exp().T[..., None] + y2 * (l2 - tot).exp().T[..., None]).to(y.dtype)
            out_lse[:, a:a + b] = tot
        return out, out_lse

    def _attend_packed(self, q, k, v, seq):
        n, rep, D = q.shape[0], self.h // self.kvh, self.hd
        if METAL and q.is_mps and q.dtype == k.dtype == v.dtype == torch.bfloat16:
            return metal.attend_pack(q, k, v, attn_work(seq, q.device))
        y, lse = torch.empty_like(q), torch.empty(self.h, n, device=q.device)
        q, k, v = (torch.cat([t, t.new_zeros(1, *t.shape[1:])]) for t in (q, k, v))
        pos = torch.cat([seq.pos, seq.pos.new_full((1,), 1 << 30)])
        for qrows, krows, sel, dst in attn_plan(seq, q.device):
            B, Gq, Gk = qrows.shape[0], qrows.shape[1], krows.shape[1]
            qb = q[qrows].view(B, Gq, self.kvh, rep, D).permute(0, 2, 3, 1, 4).reshape(B, self.kvh, rep * Gq, D)
            kb, vb = k[krows].transpose(1, 2), v[krows].transpose(1, 2)
            with torch.autocast(q.device.type, enabled=False):
                s = (qb.float() @ kb.float().transpose(-1, -2)) / math.sqrt(D)
            late = pos[krows][:, None, :] > pos[qrows][:, :, None]
            s = s.view(B, self.kvh, rep, Gq, Gk)
            if torch.is_grad_enabled():
                s = s.masked_fill(late[:, None, None], float("-inf"))
                m = s.logsumexp(-1)
                p = (s - m[..., None]).exp()
            else:
                s.masked_fill_(late[:, None, None], float("-inf"))
                m = s.logsumexp(-1)
                p = s.sub_(m[..., None]).exp_()
            p = p.to(v.dtype).view(B, self.kvh, rep * Gq, Gk)
            del s
            o = (p @ vb).view(B, self.kvh, rep, Gq, D).permute(0, 3, 1, 2, 4).reshape(B * Gq, self.h, D)
            y[dst] = o[sel].to(y.dtype)
            lse[:, dst] = m.permute(1, 2, 0, 3).reshape(self.h, B * Gq)[:, sel]
        return y, lse


def attn_work(seq, dev):
    if "attn_work" not in seq.plans:
        start, length, parent = _segments(seq)
        up = parent.clamp(min=0)
        pstart, plen = torch.where(parent >= 0, start[up], 0), torch.where(parent >= 0, length[up], 0)
        nb = (length + 31) // 32
        s = torch.repeat_interleave(torch.arange(len(start)), nb)
        b = torch.arange(len(s)) - torch.repeat_interleave(nb.cumsum(0) - nb, nb)
        work = torch.stack([start[s] + 32 * b, (length[s] - 32 * b).clamp(max=32), start[s], pstart[s], plen[s]], 1)
        seq.plans["attn_work"] = work.int().to(dev)
    return seq.plans["attn_work"]


def attn_plan(seq, dev, budget=1 << 22, split=1 << 25):
    if "attn" not in seq.plans:
        start, length, parent = _segments(seq)
        n, groups = int(start[-1] + length[-1]), ([], [])
        pad = lambda m: -(-m // 64) * 64
        for i in range(len(start)):
            own, up = torch.arange(start[i], start[i] + length[i]), int(parent[i])
            past = own[:0] if up < 0 else torch.arange(start[up], start[up] + length[up])
            keys = pad(len(past) + len(own))
            rows = len(own) if pad(len(own)) * keys <= split else max(64, split // keys // 64 * 64)
            for a in range(0, len(own), max(1, rows)):
                groups[up >= 0].append((own[a:a + rows], torch.cat([past, own[:a + rows]])))
        batches = []
        for group in groups:
            group = sorted((d for d in group if len(d[0])), key=lambda d: -len(d[1]))
            i = 0
            while i < len(group):
                Gk, Gq, j = pad(len(group[i][1])), pad(len(group[i][0])), i + 1
                while j < len(group) and (j + 1 - i) * max(Gq, pad(len(group[j][0]))) * Gk <= budget:
                    Gq, j = max(Gq, pad(len(group[j][0]))), j + 1
                qrows, krows = torch.full((j - i, Gq), n), torch.full((j - i, Gk), n)
                for b, (qr, kr) in enumerate(group[i:j]):
                    qrows[b, :len(qr)], krows[b, :len(kr)] = qr, kr
                real = qrows.flatten() < n
                batches.append(tuple(t.to(dev) for t in (qrows, krows, torch.nonzero(real).flatten(), qrows.flatten()[real])))
                i = j
        seq.plans["attn"] = batches
    return seq.plans["attn"]


@torch.library.custom_op("chrysalis::unit_lower_inverse", mutates_args=())
def unit_lower_inverse(lower: torch.Tensor) -> torch.Tensor:
    if METAL and lower.is_mps and lower.shape[-1] == lower.shape[-2] == 64 and lower.dtype == torch.float32:
        return metal.unit_lower_inverse(lower)
    eye = torch.eye(lower.shape[-1], device=lower.device, dtype=lower.dtype).expand_as(lower)
    return torch.linalg.solve_triangular(eye + lower, eye, upper=False, unitriangular=True).contiguous()


@unit_lower_inverse.register_fake
def _(lower):
    return torch.empty_like(lower, memory_format=torch.contiguous_format)


def _unit_lower_inverse_setup(ctx, inputs, output):
    ctx.save_for_backward(output)


def _unit_lower_inverse_backward(ctx, grad):
    inv, = ctx.saved_tensors
    return -(inv.mT @ grad @ inv.mT)


unit_lower_inverse.register_autograd(_unit_lower_inverse_backward, setup_context=_unit_lower_inverse_setup)


def lay(x, plan, chunk=64):
    x = torch.cat([x, x.new_zeros(1, *x.shape[1:])])[plan["rows"]]
    return x.view(-1, chunk, *x.shape[1:]).transpose(1, 2)


def _within_chunks(q, k, v, g, beta):
    kb, v = k * beta[..., None], v * beta[..., None]
    g = g.cumsum(-1)
    decay = (g[..., :, None] - g[..., None, :]).tril().exp().tril()
    A = unit_lower_inverse(((kb @ k.transpose(-1, -2)) * decay).tril(-1))
    u, w = A @ v, A @ (kb * g.exp()[..., None])
    del A, kb, v
    qg, kd = q * g.exp()[..., None], k * (g[..., -1:] - g).exp()[..., None]
    P, gl = ((q @ k.transpose(-1, -2)) * decay).tril(), g[..., -1].exp()
    bf = torch.bfloat16
    return u.float(), w.float(), qg.to(bf).float(), kd.to(bf).float(), P.to(bf).float(), gl


_within_chunks_fused = None


def within_chunks(*args):
    global _within_chunks_fused
    if _within_chunks_fused is None:
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        _within_chunks_fused = torch.compile(_within_chunks, dynamic=False)
    return _within_chunks_fused(*args)


def chunk_gated_delta_packed(q, k, v, g, beta, plan, init=None, keep=False):
    H, D = q.shape[1], q.shape[3]
    if METAL and q.is_mps and D == 128 and torch.is_autocast_enabled("mps"):
        u, w, qg, kd, P, gl = within_chunks(q, k, v, g, beta)
        o = torch.empty_like(u)
        first, nch, src = plan["root_kernel"]
        S = metal.gdn_recurrence(w, u, qg, kd, P, gl, first, nch, src if init is None else torch.zeros_like(src),
                                 w if init is None else init, o, keep=bool(plan["child_steps"]) or keep)
        metal.gdn_recurrence(w, u, qg, kd, P, gl, *plan["child_kernel"], S, o, keep=False)
        return (o, S) if keep else o
    kb, v = k * beta[..., None], v * beta[..., None]
    g = g.cumsum(-1)
    decay = (g[..., :, None] - g[..., None, :]).tril().exp().tril()
    A = unit_lower_inverse(((kb @ k.transpose(-1, -2)) * decay).tril(-1))
    u, w = A @ v, A @ (kb * g.exp()[..., None])
    del A, kb, v
    qg, kd = q * g.exp()[..., None], k * (g[..., -1:] - g).exp()[..., None]
    P, gl = ((q @ k.transpose(-1, -2)) * decay).tril(), g[..., -1].exp()
    del decay
    o = torch.empty_like(u)

    def run(S, steps):
        for off, c in steps:
            i = slice(off, off + c)
            vn = u[i] - w[i] @ S[:c]
            o[i] = qg[i] @ S[:c] + P[i] @ vn
            S = torch.cat([S[:c] * gl[i, :, None, None] + kd[i].transpose(-1, -2) @ vn, S[c:]])
        return S

    S = run(q.new_zeros(plan["roots"], H, D, D) if init is None else init.expand(plan["roots"], H, D, D).contiguous(),
            plan["root_steps"])
    run(S[plan["child_state"]], plan["child_steps"])
    return (o, S) if keep else o


def gdn_plan(seq, dev, chunk=64):
    if "gdn" not in seq.plans:
        start, length, parent = _segments(seq)
        n = int(start[-1] + length[-1])
        tail = seq.prefix is not None
        taps = list(tree_taps(seq, (3, 2, 1), 3 if tail else 0))
        if tail:
            taps = [torch.cat([t, torch.full((4,), n)]) for t in taps]
        rows, rank, total, plan = [], torch.zeros(len(start), dtype=torch.long), 0, {}
        for name, ids in (("root", torch.nonzero(parent < 0).flatten()), ("child", torch.nonzero(parent >= 0).flatten())):
            nch, order = ((length[ids] + chunk - 1) // chunk).sort(descending=True, stable=True)
            ids, steps = ids[order], []
            rank[ids] = torch.arange(len(ids))
            if name == "root":
                plan["root_rank"] = rank.clone()
            for j in range(int(nch[0]) if len(ids) else 0):
                c, at = int((nch > j).sum()), j * chunk + torch.arange(chunk)
                rows.append(torch.where(at < length[ids[:c], None], start[ids[:c], None] + at, n).flatten())
                steps.append((total, c))
                total += c
            state = rank[parent[ids]] if name == "child" else torch.full((len(ids),), -1)
            plan[name + "_steps"] = steps
            plan[name + "_kernel"] = [torch.tensor([s for s, _ in steps], dtype=torch.int32).to(dev),
                                      nch.int().to(dev), state.int().to(dev)]
            if name == "child":
                plan["child_state"] = state.to(dev)
        rows = torch.cat(rows + [torch.full((-total % 64 * chunk,), n)])
        real = rows < n
        inv = torch.empty(n, dtype=torch.long)
        inv[rows[real]] = torch.nonzero(real).flatten()
        seq.plans["gdn"] = dict(plan, roots=int((parent < 0).sum()), rows=rows.to(dev), inv=inv.to(dev),
                                taps=torch.stack(taps).to(dev))
    return seq.plans["gdn"]


class ShortConv(nn.Conv1d):
    def __init__(self, hidden_size, kernel_size, activation="silu"):
        super().__init__(hidden_size, hidden_size, kernel_size, groups=hidden_size, bias=False, padding=kernel_size - 1)


class LinearAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        try:
            from fla.modules import ShortConvolution
        except ImportError:
            ShortConvolution = ShortConv

        self.h, self.hd = HEADS, HEAD_DIM
        self.qkv = Proj(c.d, 3 * self.h * self.hd, heads=3 * self.h)
        self.conv = ShortConvolution(3 * self.h * self.hd, kernel_size=4, activation="silu")
        self.b = Linear(c.d, self.h, bias=False)
        self.a = Linear(c.d, self.h, bias=False)
        self.A_log = nn.Parameter(torch.empty(self.h).uniform_(1, 16).log())
        dt = torch.exp(torch.empty(self.h).uniform_(math.log(1e-3), math.log(1e-1)))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.onorm = RMSNorm(self.hd)
        self.gate = Linear(c.d, self.h * self.hd, bias=False)
        self.o = Proj(self.h * self.hd, c.d, zero=True)
        self.h0 = nn.Parameter(torch.zeros(self.h, self.hd, self.hd))

    def _gate(self, g):
        return torch.sigmoid(g.view(-1, self.h, self.hd))

    def forward(self, x, seq, idx=None):
        if not x.is_cuda:
            return self._packed(x, seq)
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        from kernels import gdn

        n = x.shape[0]
        gate = self.gate(x)
        qkv, _ = self.conv(self.qkv(x)[None], cu_seqlens=seq.cu64, cu_seqlens_cpu=seq.cu_cpu, chunk_indices=seq.chunks)
        q, k, v = qkv.view(1, n, 3, self.h, self.hd).unbind(2)
        bf = torch.bfloat16
        q, k, v = F.normalize(q.float(), dim=-1).to(bf), F.normalize(k.float(), dim=-1).to(bf), v.to(bf)
        beta = torch.sigmoid(self.b(x).float())[None].to(bf)
        g = -self.A_log.exp() * F.softplus(self.a(x).float() + self.dt_bias)
        h0 = self.h0.expand(seq.cu64.shape[0] - 1, -1, -1, -1)
        o, _ = chunk_gated_delta_rule(q, k, v, g[None].to(bf), beta, initial_state=h0, cu_seqlens=seq.cu64,
                                      cu_seqlens_cpu=seq.cu_cpu)
        o = self.onorm(o[0]) * self._gate(gate)
        return self.o(o.reshape(n, -1))

    @torch.no_grad()
    def _gate_tables(self):
        if getattr(self, "_tables", None) is None:
            every = metal.bf16_values(self.A_log.device).float()
            decay = (-self.A_log.exp() * F.softplus(every.view(-1, 1).expand(-1, self.h) + self.dt_bias)).to(torch.bfloat16)
            self._tables = (decay.float().T.contiguous(), torch.sigmoid(every.view(-1, 1)).to(torch.bfloat16).float().flatten())
        return self._tables

    def _packed(self, x, seq):
        plan, n, bf = gdn_plan(seq, x.device), x.shape[0], torch.bfloat16
        fast = fast_mps(x)
        x = as_bf16(x) if fast else x
        u = self.qkv(x)
        if seq.capture is not None:
            seq.capture[self] = {"tail": u[seq.capture["n"] - 3: seq.capture["n"]]}
        uc = u if seq.prefix is None else torch.cat([u, u.new_zeros(1, u.shape[1]), seq.prefix[self]["tail"]])
        if fast:
            g, beta = metal.gdn_gates(self.a(x), self.b(x), *self._gate_tables(), plan["rows"])
        else:
            beta = torch.sigmoid(self.b(x).float()).to(bf).float()
            decay = (-self.A_log.exp() * F.softplus(self.a(x).float() + self.dt_bias)).to(bf).float()
            g, beta = lay(decay, plan), lay(beta, plan)
        if METAL and x.is_mps:
            q, k, v = metal.gdn_prep(uc, self.conv.weight.float(), plan["taps"], plan["rows"])
        else:
            w, ue = self.conv.weight.float()[:, 0], uc if seq.prefix is not None else torch.cat([u, u.new_zeros(1, u.shape[1])])
            y = F.silu(sum(ue[t[:n]].float() * w[:, j] for j, t in enumerate(plan["taps"])) + u.float() * w[:, 3]).to(bf)
            q, k, v = y.view(n, 3, self.h, self.hd).unbind(1)
            q = F.normalize(q.float(), dim=-1).to(bf).float() * self.hd ** -0.5
            k, v = F.normalize(k.float(), dim=-1).to(bf).float(), v.to(bf).float()
            q, k, v = lay(q, plan), lay(k, plan), lay(v, plan)
        init = seq.prefix[self]["S"] if seq.prefix is not None else self.h0.float()[None]
        o = chunk_gated_delta_packed(q, k, v, g, beta, plan, init, keep=seq.capture is not None)
        if seq.capture is not None:
            o, S = o
            seq.capture[self]["S"] = S[int(plan["root_rank"][0])][None]
        if fast_mps(x):
            return self.o(metal.gdn_out_norm(o, plan["inv"], self.gate(x), self.onorm.w, self.onorm.eps))
        o = o.transpose(1, 2).reshape(-1, self.h, self.hd)[plan["inv"]]
        o = self.onorm(o.to(bf)) * self._gate(self.gate(x))
        return self.o(o.reshape(n, -1))


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.up, self.down = Proj(c.d, 3 * c.d_ff // 2), Proj(3 * c.d_ff // 2, c.d, zero=True)

    def forward(self, x):
        return self.down(F.relu(self.up(as_bf16(x) if fast_mps(x) else x)).square())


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
        back, w = self.K - 1, self.w.float()
        pre = seq.prefix[self] if seq.prefix is not None else None
        if seq.capture is not None:
            seq.capture[self] = x[seq.capture["n"] - back: seq.capture["n"]]
        if seq.parent is not None or pre is not None:
            key = ("canon", back)
            if key not in seq.plans:
                seq.plans[key] = tree_taps(seq, range(1, self.K), back if pre is not None else 0).to(x.device)
            xx = torch.cat([x, x.new_zeros(1, x.shape[1])] + ([pre] if pre is not None else []))
            taps = [xx[r] for r in seq.plans[key]]
        elif torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(self._conv, x, seq.pos, use_reentrant=False)
        else:
            return self._conv(x, seq.pos)
        return (x.float() * (1 + w[0]) + sum(t.float() * w[j + 1] for j, t in enumerate(taps))).to(x.dtype)

    def _conv(self, x, pos):
        w = self.w.float()
        return (x.float() * (1 + w[0]) + sum(shift(x, j, pos).float() * w[j] for j in range(1, self.K))).to(x.dtype)


def bigram_rows(x, prev, rows):
    wrap = lambda v: torch.where(v >= 2**31, v - 2**32, v)
    return torch.where(prev < 0, rows - 1, torch.bitwise_xor(wrap(36313 * x), wrap(27191 * prev)).remainder(rows - 1))


class Bigram(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.table = nn.Parameter(torch.zeros(5 * VOCAB, c.d, dtype=torch.bfloat16))
        self.lam = nn.Parameter(torch.tensor(0.1))

    def forward(self, idx, seq):
        pre = seq.prefix[self] if seq.prefix is not None else None
        if seq.capture is not None:
            seq.capture[self] = idx[seq.capture["n"] - 1: seq.capture["n"]]
        if idx.dim() == 2:
            prev = torch.cat([shift(idx[:, -1:], 1, seq.pos, -1), idx[:, :-1]], 1)
        elif seq.parent is not None or pre is not None:
            if "bigram" not in seq.plans:
                seq.plans["bigram"] = tree_taps(seq, [1], 1 if pre is not None else 0)[0].to(idx.device)
            prev = torch.cat([idx, idx.new_full((1,), -1)] + ([pre] if pre is not None else []))[seq.plans["bigram"]]
        else:
            prev = shift(idx, 1, seq.pos, -1)
        rows = bigram_rows(idx.clamp(min=0), prev, len(self.table))
        grad = torch.is_grad_enabled() and self.table.requires_grad
        e = (_Rows.apply(self.table, rows, self.table) if grad else self.table[rows]).float()
        if idx.dim() == 2:
            ok = (idx >= 0).unsqueeze(-1)
            e = (e * ok).sum(1) / ok.sum(1).clamp(min=1)
        return self.lam * e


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
        self.fp8 = False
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
        if self._synced == "lean":
            return
        key = (fp8._steps[0],) + tuple((w._version, w.data_ptr()) for w in (self.w_gu, self.w_down))
        if key != self._synced:
            for name in ("gu", "down"):
                self.cache(name, getattr(self, "w_" + name))
            self._synced = key

    @torch.no_grad()
    def cache(self, name, w):
        mu = getattr(self, "mult_" + name)
        w = w if mu is None else mu.effective(w)
        if self.fp8:
            for buf, val in zip(("w8_", "ws_", "w8t_", "wts_"), quantize_weight_mx(w)):
                getattr(self, buf + name).copy_(val)
        else:
            getattr(self, "wb_" + name).copy_(w)

    @torch.no_grad()
    def drop_masters(self):
        self.sync()
        for w in (self.w_gu, self.w_down):
            w.data = torch.empty(0, dtype=w.dtype, device=w.device)
        self._synced = "lean"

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
        xb = as_bf16(x) if fast_mps(x) else x
        scores = torch.sqrt(F.softplus(self.router(xb).float()))
        idx = (scores + self.bias).topk(self.k, dim=-1).indices
        w = scores.gather(1, idx)
        w = w / w.sum(-1, keepdim=True) * self.scale
        if not x.is_cuda:
            return self._experts_portable(x, idx, w, xb) + self.shared(xb)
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

    def _experts_portable(self, x, idx, w, xb=None):
        xb = (x if xb is None else xb).to(torch.bfloat16)
        if idx.numel() <= 64:
            h = self._act(torch.einsum("nd,nkfd->nkf", xb, self.wb_gu[idx]))
            return (torch.einsum("nkf,nkdf->nkd", h, self.wb_down[idx]).float() * w[..., None]).sum(1).to(x.dtype)
        n = x.shape[0]
        if n * self.E <= 65536:
            h = self._act((xb @ self.wb_gu.view(-1, x.shape[1]).T).view(n, self.E, -1))
            out = torch.bmm(h.transpose(0, 1), self.wb_down.transpose(1, 2))
            weight = torch.zeros(n, self.E, device=x.device).scatter(1, idx, w)
            return (out.float() * weight.T[..., None]).sum(0).to(x.dtype)
        e = idx.flatten()
        order = torch.argsort(e, stable=True)
        count = torch.zeros(self.E, dtype=e.dtype, device=e.device).scatter_add_(0, e, torch.ones_like(e))
        padded = (count + 255) // 256 * 256
        offs, es = padded.cumsum(0), e[order]
        if x.is_mps:
            host, ready = offs.int().to("cpu", non_blocking=True), torch.mps.Event()
            ready.record()
        dest = torch.arange(len(e), device=e.device) - (count.cumsum(0) - count)[es] + (offs - padded)[es]
        pos, src = torch.empty_like(dest), torch.full((len(e) + 256 * self.E,), n, device=e.device)
        pos[order], src[dest] = dest, order // self.k
        xs = torch.cat([xb, xb.new_zeros(1, x.shape[1])])[src]
        if x.is_mps:
            torch.mps.Event().record()
            ready.synchronize()
            offs = host
        else:
            offs = offs.int()
        gu = torch._grouped_mm(xs, self.wb_gu.transpose(1, 2), offs=offs)
        if x.is_mps:
            torch.mps.Event().record()
        h = self._act(gu)
        out = torch._grouped_mm(h, self.wb_down.transpose(1, 2), offs=offs)
        if METAL and x.is_mps:
            return metal.moe_combine(out, pos, w).to(x.dtype)
        y = 0
        for j in idx.argsort(-1).unbind(1):
            y = y + w.gather(1, j[:, None]) * out[pos.view(n, self.k).gather(1, j[:, None])[:, 0]].float()
        return y.to(x.dtype)

    def _experts(self, xb, order, inv, offs, tiles):
        gu = self._grouped("gu", xb, offs, tiles, x_rows=(order // self.k).int(), inv=inv)
        return self._grouped("down", self._act(gu), offs, tiles, y_rows=order.int())

    def _grouped(self, name, x, offs, tiles, **rows):
        w = getattr(self, "w_" + name)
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
        self.mlp = MoE(c) if moe else MLP(c)
        self.canon = Canon(c.d)
        self.dar1, self.dar2 = DualRes(c.d, keep=False), DualRes(c.d, keep=True)

    def queries(self):
        return torch.stack([self.dar1.query, self.dar2.query])

    def forward(self, x, seq, idx, depth):
        beta, o, lse, q, dtype = depth
        u, d = self.mix(self.n1(x), seq, idx), self.dar2
        x, beta2, rho = dar_read2(o, lse, u, beta, None, q, d.w, d.bias, d.scale, d.keep_w, d.keep_bias, d.keep_scale)
        return dar_write(u, beta, None, rho, beta2, self.canon(self.mlp(self.n2(x)), seq), dtype)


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
        h = self.trunk(idx, seq)
        if targets is None:
            return self.predict(h, idx, seq)
        t = targets if isinstance(targets, dict) else {"ids": targets, "y": targets}
        opts = dict(weights=t.get("weights"), candidates=t.get("candidates"), copy=COPY_ID)
        if t["y"].dim() == 1:
            opts["p_copy"], opts["a_sink"] = self.pointer(h, idx, t["y"], seq)
        fp8 = t.get("fp8", False)
        return linear_softcap_ce(h.to(torch.bfloat16), self.head.weight, t["ids"], SOFTCAP, accumulate=True, chunk=4096,
                                 fp8=fp8, fp8_weight=self._head8() if fp8 else None, **opts)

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
        keys, tok, n = k, idx, len(idx)
        if seq.prefix is not None:
            keys, tok = (torch.cat([a, b]) for a, b in zip(seq.prefix[self.pointer], (k, idx)))
        _, length, parent = _segments(seq)
        seg = torch.repeat_interleave(torch.arange(len(length)), length).to(idx.device)
        up, at, P = parent.to(idx.device), torch.arange(n, device=idx.device), len(tok) - n

        def valid(rows):
            s = seg[rows][:, None]
            own = ((seg[None, :] == s) & (at[None, :] < rows[:, None])) | (seg[None, :] == up[s])
            return torch.cat([own.new_ones(len(rows), P), own], 1)
        return lambda logits, rows: self.pointer.log_mix(logits, q[rows], keys, tok, valid(rows))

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
        ck = seq.recompute and self.training and torch.is_grad_enabled()
        run = (lambda b, *a: torch.utils.checkpoint.checkpoint(b, *a, use_reentrant=False)) if ck else (lambda b, *a: b(*a))
        dt = torch.bfloat16
        dev = x.device.type
        act = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else x.dtype
        qs = self.queries()
        buf = (x.new_empty(len(self.blocks) + 1, x.shape[0], 2, x.shape[1], dtype=dt)
               if not x.is_cuda and not torch.is_grad_enabled() else None)

        def add(sources, x):
            if buf is None:
                return sources + [x]
            buf[len(sources)] = x
            return buf[:len(sources) + 1]

        sources = add([], x.to(dt)[:, None].expand(-1, 2, -1))
        for i, b in enumerate(self.blocks):
            d = self._blocks[i].dar1
            x, beta, o, lse, sources = dar_layer(sources, qs[i], d.w, d.bias, d.scale, act)
            x = run(b, x, seq, idx, (beta, o, lse, qs[i][1], dt))
            sources = add(sources, x)
        o, lse, _ = dar_attn(sources, qs[-1])
        h = self.tail(o)
        if seq.capture is not None:
            seq.capture[self.pointer] = (self.pointer.project(h)[1][:seq.capture["n"]], idx[:seq.capture["n"]])
        return h

    def queries(self):
        return [b.queries() for b in self._blocks] + [self.final_dar[None]]

    def tail(self, o):
        return self.norm(o[0].sum(1))


def soft_targets(y, kd_ids=None, kd_cnt=None, alpha=0.0, prefix=None, lam=0.0):
    ids, w = [y[:, None]], [torch.ones_like(y, dtype=torch.float32)[:, None]]
    if kd_ids is not None and alpha > 0:
        total = kd_cnt.sum(1, keepdim=True)
        has = total > 0
        w[0] = torch.where(has, 1 - alpha, 1.0)
        ids.append(torch.where(kd_cnt > 0, kd_ids, -1))
        w.append(alpha * kd_cnt / total.clamp(min=1))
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
    return int(total)


def flops_per_token(model, seq_len):
    n_full = sum(isinstance(b.mix, Attention) for b in model.blocks)
    return 6 * matmul_params(model) + 6 * n_full * HEADS * HEAD_DIM * seq_len


WIDEN_ROWS = ("embed.weight", "bigram.table", "canon.w")


def width_axes(name, old, new, c):
    axes = [a for a in range(len(new)) if new[a] != old[a]]
    assert len(new) == len(old) and all(new[a] == 2 * old[a] for a in axes), (name, old, new)
    mult = re.fullmatch(r"(.*)\.mult(_gu|_down)?\.([rcuv])", name)
    out = []
    for a in axes:
        if mult:
            mat = mult[1] + (f".w{mult[2]}" if mult[2] else ".qk" if mult[1].endswith("pointer") else ".weight")
            at, fan_in = -2 if mult[3] in "ru" else -1, False
        else:
            mat, at = name, a - len(new)
            fan_in = (name.endswith((".query", ".keep_w")) if len(new) == 1
                      else at == -1 and not name.endswith(WIDEN_ROWS))
        blocks = 2 if at == -1 and mat.endswith((".dar1.w", ".dar2.w", ".keep_w")) else 1
        out.append((a, blocks, fan_in))
    return out


def widen(name, t, shape, c, fresh=False):
    axes = width_axes(name, t.shape, shape, c)
    for a, b, fan_in in axes:
        s = list(t.shape)
        h = t.reshape(s[:a] + [b, 1, s[a] // b] + s[a + 1:])
        h = h / 2 if fan_in and not fresh else h
        t = torch.cat([h, torch.zeros_like(h) if fresh else h], a + 1).reshape(s[:a] + [2 * s[a]] + s[a + 1:])
    if axes and not fresh and re.search(r"\.mult\.[uv]$", name):
        t = t * 2**-0.5
    return t


def widen_state(state, name, old, new, c):
    return {k: (widen(name, v, new, c, fresh=True) if v.shape == old != new else v.clone()) if torch.is_tensor(v) else v
            for k, v in state.items()}


def widened_views(t, axes):
    shape, at = [], {}
    for i, n in enumerate(t.shape):
        b = dict(axes).get(i)
        at[i] = len(shape) + (b is not None and b > 1)
        shape += [n] if b is None else [2, n // 2] if b == 1 else [b, 2, n // (2 * b)]
    v, out = t.view(shape), []
    for a, _ in axes:
        idx = [slice(None)] * len(shape)
        for i, _ in axes:
            if i <= a:
                idx[at[i]] = int(i == a)
        out.append(v[tuple(idx)])
    return out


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
