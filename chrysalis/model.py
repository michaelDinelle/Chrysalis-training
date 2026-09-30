"""Chrysalis model: repeating [linear, linear, linear, full attention] layer groups over a packed token stream.

Tokens arrive flat ([N]) with `Seq.cu*` marking document/row boundaries; every mixer is document-masked.
Design and evidence: RECIPE.md / ROADMAP.md §2 (Qwen3.8-Next, Kimi K3, DeepSeek V4).
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.varlen import AuxRequest, varlen_attn

from kernels.linear_ce import linear_softcap_ce


@dataclass
class Config:
    vocab: int = 65536
    d: int = 512
    layers: int = 8
    d_ff: int = 1408
    head_dim: int = 128
    kv_heads: int = 2
    attn_every: int = 4          # one full-attention layer closes each group of this many; 1 = all full attention
    linear: str = "gdn"          # linear-attention mixer: gdn (Qwen3.8-Next) | kda (Kimi K3)
    rope_frac: float = 0.5       # share of each head's dims that RoPE rotates (full attention only; never NoPE)
    rope_theta: float = 100_000.0
    attn_gate: bool = True       # sigmoid output gate on full attention
    sink: bool = True            # learned per-head softmax sink on full attention
    gated_norm: bool = True      # GatedNorm (Qwen3.8-Next) instead of RMSNorm before each sublayer
    softcap: float = 15.0        # logits = c * tanh(logits / c)
    clamp: float = 10.0          # SwiGLU pre-activation clamp (DeepSeek V4, GLM-5)


RUNGS = {  # RECIPE.md size ladder: (d, layers, d_ff)
    "A": (512, 8, 1408), "B": (768, 12, 2048), "C": (1024, 16, 2816),
    "D": (1280, 20, 3456), "E": (1536, 24, 4096), "F": (2048, 24, 5504),
}


@dataclass
class Seq:
    """Boundaries of the packed stream: segments are documents clipped to rows."""
    cu32: torch.Tensor  # [S+1] int32, for varlen attention
    cu64: torch.Tensor  # [S+1] int64, for FLA
    pos: torch.Tensor   # [N] position within its segment
    max_len: int


class Proj(nn.Linear):
    """A hidden-layer matrix trained by Muon. `heads` > 1: each head's block of rows is orthogonalized separately."""

    def __init__(self, din, dout, heads=1, zero=False):
        super().__init__(din, dout, bias=False)
        self.heads = heads
        if zero:
            nn.init.zeros_(self.weight)


class RMSNorm(nn.Module):
    """Zero-centred gain (scale = 1 + w, w starts at 0), so weight decay pulls the scale toward 1 (Qwen3.8-Next)."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), eps=self.eps) * (1 + self.w).to(x.dtype)


class GatedNorm(nn.Module):
    """RMSNorm(u) * gate(RMSNorm(u)), low-rank gate (Qwen3.8-Next Eq. 29; cut loss spikes 10x).

    The paper's gate is sigmoid; we use 2*sigmoid with the up-projection zero-initialized so the gate starts at 1.
    """

    def __init__(self, dim, rank):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.down = nn.Linear(dim, rank, bias=False)
        self.up = nn.Linear(rank, dim, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        n = self.norm(x)
        return n * 2 * torch.sigmoid(self.up(F.silu(self.down(n))))


def rope(x, pos, frac, theta):
    """Rotate the first `frac` of each head's dims by position. x [N, H, D], pos [N]."""
    r = int(x.shape[-1] * frac) // 2 * 2
    inv = theta ** (-torch.arange(0, r, 2, device=x.device, dtype=torch.float32) / r)
    ang = pos[:, None].float() * inv
    cos, sin = ang.cos()[:, None], ang.sin()[:, None]
    a, b = x[..., : r // 2].float(), x[..., r // 2: r].float()
    return torch.cat([a * cos - b * sin, a * sin + b * cos, x[..., r:].float()], -1).to(x.dtype)


class Attention(nn.Module):
    """GQA over documents (varlen flash), QK-norm, partial RoPE, sigmoid output gate, softmax sink."""

    def __init__(self, c):
        super().__init__()
        self.c, self.h, self.kvh, self.hd = c, c.d // c.head_dim, c.kv_heads, c.head_dim
        self.qkv = Proj(c.d, (self.h + 2 * self.kvh) * self.hd, heads=self.h + 2 * self.kvh)
        self.qn, self.kn = RMSNorm(self.hd), RMSNorm(self.hd)
        self.gate = nn.Linear(c.d, self.h * self.hd, bias=False) if c.attn_gate else None
        self.sink = nn.Parameter(torch.zeros(self.h)) if c.sink else None
        self.o = Proj(self.h * self.hd, c.d, zero=True)

    def forward(self, x, seq):
        n = x.shape[0]
        q, k, v = self.qkv(x).view(n, -1, self.hd).split([self.h, self.kvh, self.kvh], dim=1)
        q = rope(self.qn(q), seq.pos, self.c.rope_frac, self.c.rope_theta)
        k = rope(self.kn(k), seq.pos, self.c.rope_frac, self.c.rope_theta)
        q, k = q.to(v.dtype), k.to(v.dtype)  # autocast leaves rms_norm outputs in fp32
        y, lse = varlen_attn(q, k, v, seq.cu32, seq.cu32, seq.max_len, seq.max_len, window_size=(-1, 0),
                             enable_gqa=True, return_aux=AuxRequest(lse=True))
        if self.sink is not None:
            # A sink logit s joins each softmax: out * sum(e^a) / (sum(e^a) + e^s) = out * sigmoid(lse - s).
            y = y * torch.sigmoid(lse - self.sink[:, None]).T[..., None].to(y.dtype)  # lse is [H, N]
        if self.gate is not None:
            y = y * torch.sigmoid(self.gate(x)).view_as(y)
        return self.o(y.reshape(n, -1))


class LinearAttention(nn.Module):
    """Gated DeltaNet (Qwen3.8-Next) or Kimi Delta Attention (Kimi K3) via FLA's chunked kernels.

    q, k = L2Norm(SiLU(ShortConv(W x))), v = SiLU(ShortConv(W x)), output = W_o[sigmoid(W_g x) * RMSNorm(o)].
    KDA's gate is computed here in PyTorch: FLA's in-kernel version had 4-7% dt_bias gradient error on sm_120.
    """

    def __init__(self, c):
        super().__init__()
        from fla.modules import ShortConvolution

        self.kind, self.h, self.hd = c.linear, c.d // c.head_dim, c.head_dim
        self.qkv = Proj(c.d, 3 * self.h * self.hd, heads=3 * self.h)
        self.conv = ShortConvolution(3 * self.h * self.hd, kernel_size=4, activation="silu")
        self.b = nn.Linear(c.d, self.h, bias=False)  # beta
        if self.kind == "gdn":  # per-head decay, Mamba2-style: g = -exp(A_log) * softplus(a x + dt_bias)
            self.a = nn.Linear(c.d, self.h, bias=False)
            self.A_log = nn.Parameter(torch.empty(self.h).uniform_(1, 16).log())
            dt = torch.exp(torch.empty(self.h).uniform_(math.log(1e-3), math.log(1e-1)))
            self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))  # inverse softplus
        else:  # per-channel decay from a low-rank projection: g = -5 * sigmoid(exp(A_log) * (z + dt_bias))
            self.a = nn.Sequential(nn.Linear(c.d, self.hd, bias=False), nn.Linear(self.hd, self.h * self.hd, bias=False))
            self.A_log = nn.Parameter(torch.zeros(self.h))
            self.dt_bias = nn.Parameter(torch.zeros(self.h * self.hd))
        self.onorm = RMSNorm(self.hd)
        self.gate = nn.Linear(c.d, self.h * self.hd, bias=False)
        self.o = Proj(self.h * self.hd, c.d, zero=True)

    def forward(self, x, seq):
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        from fla.ops.kda import chunk_kda

        n = x.shape[0]
        qkv, _ = self.conv(self.qkv(x)[None], cu_seqlens=seq.cu64)
        q, k, v = qkv.view(1, n, 3, self.h, self.hd).unbind(2)
        bf = torch.bfloat16  # FLA's kernels need one dtype; autocast would leave normalize() outputs in fp32
        q, k, v = F.normalize(q.float(), dim=-1).to(bf), F.normalize(k.float(), dim=-1).to(bf), v.to(bf)
        beta = torch.sigmoid(self.b(x).float())[None].to(bf)
        if self.kind == "gdn":
            g = -self.A_log.exp() * F.softplus(self.a(x).float() + self.dt_bias)
            o, _ = chunk_gated_delta_rule(q, k, v, g[None].to(bf), beta, cu_seqlens=seq.cu64)
        else:
            z = self.a(x).float().view(n, self.h, self.hd) + self.dt_bias.view(self.h, self.hd)
            g = -5.0 * torch.sigmoid(self.A_log.exp()[:, None] * z)
            o, _ = chunk_kda(q, k, v, g[None].to(bf), beta, cu_seqlens=seq.cu64)
        o = self.onorm(o[0]) * torch.sigmoid(self.gate(x)).view(n, self.h, self.hd)
        return self.o(o.reshape(n, -1))


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate, self.up = Proj(c.d, c.d_ff), Proj(c.d, c.d_ff)
        self.down = Proj(c.d_ff, c.d, zero=True)
        self.clamp = c.clamp

    def forward(self, x):
        return self.down(F.silu(self.gate(x).clamp(max=self.clamp)) * self.up(x).clamp(-self.clamp, self.clamp))


class Block(nn.Module):
    def __init__(self, c, full):
        super().__init__()
        norm = (lambda: GatedNorm(c.d, c.d // 8)) if c.gated_norm else (lambda: RMSNorm(c.d))
        self.n1, self.n2 = norm(), norm()
        self.mix = Attention(c) if full else LinearAttention(c)
        self.mlp = MLP(c)

    def forward(self, x, seq):
        x = x + self.mix(self.n1(x), seq)
        return x + self.mlp(self.n2(x))


class Model(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.embed = nn.Embedding(c.vocab, c.d)
        self.blocks = nn.ModuleList(Block(c, full=i % c.attn_every == c.attn_every - 1) for i in range(c.layers))
        self.norm = RMSNorm(c.d)
        self.head = nn.Linear(c.d, c.vocab, bias=False)
        nn.init.zeros_(self.head.weight)

    def forward(self, idx, seq, targets=None):
        x = self.embed(idx)
        for b in self.blocks:
            x = b(x, seq)
        h = self.norm(x)
        if targets is not None:  # K1: never materializes the [N, vocab] logits
            return linear_softcap_ce(h.to(torch.bfloat16), self.head.weight, targets, self.c.softcap)
        logits = self.head(h).float()
        return self.c.softcap * torch.tanh(logits / self.c.softcap)


def matmul_params(model):
    """Parameters that cost FLOPs per token (everything but the embedding lookup)."""
    return sum(p.numel() for n, p in model.named_parameters() if not n.startswith("embed"))


def flops_per_token(model, seq_len):
    """6 x matmul params, plus causal attention in the full-attention layers (fwd + bwd)."""
    c = model.c
    n_full = sum(isinstance(b.mix, Attention) for b in model.blocks)
    return 6 * matmul_params(model) + 6 * n_full * (c.d // c.head_dim) * c.head_dim * seq_len


def to_fp8(model):
    """Run the big hidden-layer GEMMs in FP8 (torchao, tensorwise scaling: 2.0-2.9x BF16 on the 5090).

    Call after building the optimizers: the swapped modules keep the same weight Parameters, which is checked.
    The LM head is excluded (K1 handles it); so are low-rank gates narrower than 256.
    """
    from torchao.float8 import Float8LinearConfig, convert_to_float8_training

    before = [p for p in model.parameters()]
    convert_to_float8_training(model, config=Float8LinearConfig.from_recipe_name("tensorwise"),
                               module_filter_fn=lambda m, fqn: isinstance(m, nn.Linear) and fqn != "head"
                               and min(m.in_features, m.out_features) >= 256
                               and m.in_features % 16 == 0 and m.out_features % 16 == 0)
    after = {id(p) for p in model.parameters()}
    assert all(id(p) in after for p in before), "FP8 conversion replaced parameters; optimizers would go stale"
    return model


def compile_blocks(model):
    """torch.compile each block: fuses norms, gates, clamps and FP8 casts; FLA/varlen ops stay as calls."""
    for i, b in enumerate(model.blocks):
        model.blocks[i] = torch.compile(b)
    return model
