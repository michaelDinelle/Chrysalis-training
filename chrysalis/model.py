"""Chrysalis model: repeating [linear, linear, linear, full attention] layer groups over a packed token stream.

Tokens arrive flat ([N]) with `Seq.cu*` marking document/row boundaries; every mixer is document-masked.
Design and evidence: RECIPE.md / ROADMAP.md §2 (Qwen3.8-Next, Kimi K3, DeepSeek V4).
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from kernels.reference import linear_softcap_ce as softcap_ce_reference, quantile_balance as quantile_balance_reference
from kernels import metal

try:  # the Triton kernels (CUDA machines). Without Triton (a Mac) the model still runs, on the PyTorch paths below:
    # inference and evaluation, with the same outputs (tests/test_generate.py, eval/core.py cross-checks).
    from torch.nn.attention.varlen import AuxRequest, varlen_attn
    from kernels.depth_attn import depth_attn, merge
    from kernels.moe_balance import quantile_balance
    from kernels.grouped_gemm import FP8, grouped_linear, grouped_linear_fp8, quantize_weight, tile_map
    from kernels.linear_ce import linear_softcap_ce
except ImportError:
    from kernels.reference import depth_attn, merge

METAL = metal.available()  # decode one token with the Metal kernels (kernels/metal.py) on a Mac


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
    residual: str = "prenorm"    # prenorm | attnres (Block Attention Residuals, Kimi; arXiv 2603.15031)
    attnres_bf16: bool = True    # store AttnRes sources (embedding, block sums) in bf16: half the depth-attention traffic
    attnres_blocks: int = 8      # target number of AttnRes blocks (the paper: ~8 recovers most of the gain)
    engram_rows: int = 0         # rows per Engram hash table; 0 = off (DeepSeek Engram; arXiv 2601.07372)
    engram_orders: tuple = (2, 3)
    engram_heads: int = 8        # hash heads per n-gram order
    engram_layers: tuple = (1,)  # blocks that get an Engram sublayer (early placement wins in the paper)
    tokenizer: str = "tokenizer/tokenizer.json"  # for Engram's canonical token ids
    moe_experts: int = 0         # routed experts per MoE layer; 0 = dense MLP everywhere
    moe_topk: int = 3            # routed experts per token (+ the shared expert: compute matches the dense MLP)
    moe_shared: int = 1          # shared experts, always active
    moe_dense_layers: int = 1    # the first layers stay dense (DeepSeek, Kimi, MiniMax)
    moe_recompute: bool = False  # recompute the expert FFN in backward instead of storing it (memory for compute)
    moe_fp8: bool = True         # with --fp8, expert matmuls in FP8 too from 1024 wide (results/2026-09-30_moe_fp8)
    recompute: bool = False      # activation checkpointing per block: store block inputs, recompute the rest in backward
    nitp: float = 0.0            # NITP auxiliary loss weight (arXiv 2605.24956, research/10); 0 = off
    mome_rows: int = 0           # MoME memory rows per full-attention layer (arXiv 2609.15126); 0 = off
    mome_slots: int = 6          # memory slots per row; the gate reads 2 per head
    mome_bags: bool = True       # token superposition: bags read the mean of their tokens' rows (False: Chrysalis 3, off)
    moe_global_balance: bool = False  # Quantile Balancing once per optimizer step over the whole batch (False: per micro-batch)


RUNGS = {  # RECIPE.md size ladder: (d, layers, d_ff)
    "A": (512, 8, 1408), "B": (768, 12, 2048), "C": (1024, 16, 2816),
    "D": (1280, 20, 3456), "E": (1536, 24, 4096), "F": (2048, 24, 5504),
}

ARCHS = {  # presets; every chrysalis piece has a frontier-lab precedent (README / ROADMAP)
    # Engram: 16 tables x 81929 rows = 20x the vocabulary in slots; Qwen3.8-Next found loss keeps falling with more
    # slots but benchmarks saturate beyond ~20x (research/03). MoE experts are sized per rung by make_config.
    "chrysalis": dict(residual="attnres", engram_rows=81929, moe_experts=32),
    "plain": dict(attn_every=1, attn_gate=False, sink=False, gated_norm=False),  # a strong standard transformer
    "custom": {},
}


def make_config(rung, arch="chrysalis", overrides=""):
    """Config for a ladder rung and preset, then "key=value,key=value" overrides of any Config field."""
    d, layers, d_ff = RUNGS[rung]
    c = dict(d=d, layers=layers, d_ff=d_ff, **ARCHS[arch])
    if arch == "chrysalis" and rung in "DEF":  # one 32 GB GPU: 32 experts at rung E alone would be 3.5B parameters.
        # A-C (the ablation ladder) keep 32 experts; on a cluster, expert parallelism removes this limit.
        c.update(moe_experts={"D": 16, "E": 8, "F": 8}[rung])
    if arch == "chrysalis" and rung in "CDEF":
        c.update(moe_recompute=True)
    fields = Config.__dataclass_fields__
    for kv in filter(None, overrides.split(",")):
        k, v = kv.split("=")
        t = type(fields[k].default)
        c[k] = (v.lower() in ("1", "true", "yes")) if t is bool else tuple(int(x) for x in v.split("/")) if t is tuple else t(v)
    return Config(**c)


@dataclass
class Seq:
    """Boundaries of the packed stream: segments are documents clipped to rows."""
    cu32: torch.Tensor  # [S+1] int32, for varlen attention
    cu64: torch.Tensor  # [S+1] int64, for FLA
    pos: torch.Tensor   # [N] position within its segment
    max_len: int
    cu_cpu: torch.Tensor | None = None  # cu64 on the host: FLA then builds its chunk indices without a device sync
    valid: torch.Tensor | None = None  # decoding a padded prompt chunk (Model.chunk): which tokens are real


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


class MoME(nn.Module):
    """MoME (arXiv 2609.15126): a token-indexed memory, `slots` vectors per row (token id modulo the row count). A gate on
    the hidden state picks 2 slots per head (sigmoid weights, normalized); their mix is added to that head's attention
    values through a per-head gate 2*sigmoid(W h), which starts at 1."""

    def __init__(self, c, heads, hd):
        super().__init__()
        self.rows, self.slots, self.heads = c.mome_rows, c.mome_slots, heads
        self.table = nn.Parameter(torch.randn(self.rows, self.slots, hd) * 0.02)
        self.gate = nn.Linear(c.d, heads * self.slots)
        self.mix = nn.Linear(c.d, heads)
        nn.init.zeros_(self.mix.weight)
        nn.init.zeros_(self.mix.bias)

    def forward(self, x, idx):
        if idx.dim() == 2:  # a bag of tokens (token superposition) reads the mean of its tokens' rows, as its input is the
            ok = (idx >= 0)[..., None, None]  # mean of their embeddings: the memory trains through the bag phase too
            mem = (self.table[idx.clamp(min=0).remainder(self.rows)] * ok).sum(1) / ok.sum(1).clamp(min=1)
        else:
            mem = self.table[idx.remainder(self.rows)]  # [N, slots, hd]
        top, a = self.gate(x).view(-1, self.heads, self.slots).float().topk(2, dim=-1)  # [N, heads, 2]
        w = torch.sigmoid(top)
        w = w / w.sum(-1, keepdim=True)
        picked = torch.gather(mem.unsqueeze(1).expand(-1, self.heads, -1, -1), 2,
                              a.unsqueeze(-1).expand(-1, -1, -1, mem.shape[-1]))  # [N, heads, 2, hd]
        return 2 * torch.sigmoid(self.mix(x).float()).unsqueeze(-1) * (w.unsqueeze(-1) * picked.float()).sum(2)


class Attention(nn.Module):
    """GQA over documents (varlen flash), QK-norm, partial RoPE, sigmoid output gate, softmax sink; MoME memory on the
    values if configured."""

    def __init__(self, c):
        super().__init__()
        self.c, self.h, self.kvh, self.hd = c, c.d // c.head_dim, c.kv_heads, c.head_dim
        self.qkv = Proj(c.d, (self.h + 2 * self.kvh) * self.hd, heads=self.h + 2 * self.kvh)
        self.qn, self.kn = RMSNorm(self.hd), RMSNorm(self.hd)
        self.gate = nn.Linear(c.d, self.h * self.hd, bias=False) if c.attn_gate else None
        self.sink = nn.Parameter(torch.zeros(self.h)) if c.sink else None
        self.o = Proj(self.h * self.hd, c.d, zero=True)
        self.mome = MoME(c, self.kvh, self.hd) if c.mome_rows else None

    def forward(self, x, seq, cache=None, idx=None):
        n = x.shape[0]
        q, k, v = self.qkv(x).view(n, -1, self.hd).split([self.h, self.kvh, self.kvh], dim=1)
        if self.mome is not None and idx is not None and (idx.dim() == 1 or self.c.mome_bags):
            v = v + self.mome(x, idx).to(v.dtype)
        q = rope(self.qn(q), seq.pos, self.c.rope_frac, self.c.rope_theta)
        k = rope(self.kn(k), seq.pos, self.c.rope_frac, self.c.rope_theta)
        q, k = q.to(v.dtype), k.to(v.dtype)  # autocast leaves rms_norm outputs in fp32
        if cache is None and x.is_cuda:
            y, lse = varlen_attn(q, k, v, seq.cu32, seq.cu32, seq.max_len, seq.max_len, window_size=(-1, 0),
                                 enable_gqa=True, return_aux=AuxRequest(lse=True))
        elif cache is not None:  # decoding: keys and values in fixed-size buffers (static shapes compile); slots past
            if "k" not in cache:  # the current position are masked by position
                cache["k"] = k.new_zeros(cache["cap"], self.kvh, self.hd)
                cache["v"] = v.new_zeros(cache["cap"], self.kvh, self.hd)
                cache["kpos"] = torch.arange(cache["cap"], device=k.device)
            cache["k"].index_copy_(0, seq.pos, k)
            cache["v"].index_copy_(0, seq.pos, v)
            if n == 1 and METAL and q.is_mps and not torch.is_grad_enabled() and self.hd == 128 and q.dtype == torch.bfloat16:
                sink = self.sink if self.sink is not None else q.new_zeros(self.h, dtype=torch.float32)
                y = metal.attend_decode(q, cache["k"], cache["v"], seq.pos, sink, self.sink is not None)
                return self.o((y * torch.sigmoid(self.gate(x)).view_as(y) if self.gate is not None else y).reshape(n, -1))
            nk = seq.max_len  # keys that can exist: the sequence so far (eager), or the whole buffer (compiled steps)
            y, lse = self._attend(q, cache["k"][:nk], cache["v"][:nk], seq.pos, cache["kpos"][:nk])
        else:  # no flash attention here (a Mac): one document at a time
            cu = seq.cu64.tolist()
            parts = [self._attend(q[s:e], k[s:e], v[s:e], seq.pos[s:e], seq.pos[s:e]) for s, e in zip(cu, cu[1:])]
            y, lse = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts], 1)
        if self.sink is not None:
            # A sink logit s joins each softmax: out * sum(e^a) / (sum(e^a) + e^s) = out * sigmoid(lse - s).
            y = y * torch.sigmoid(lse - self.sink[:, None]).T[..., None].to(y.dtype)  # lse is [H, N]
        if self.gate is not None:
            y = y * torch.sigmoid(self.gate(x)).view_as(y)
        return self.o(y.reshape(n, -1))

    def _attend(self, q, k, v, qpos, kpos):
        """Causal GQA attention in PyTorch, as flash attention computes it: scores and softmax in fp32, then the
        probabilities times v in bf16 (fp32 accumulation). q [T, H, D] at positions qpos over k, v [S, KVH, D] at kpos.
        Returns (y [T, H, D], lse [H, T]) as varlen_attn does."""
        rep = self.h // self.kvh
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        with torch.autocast(q.device.type, enabled=False):  # autocast would round the scores to bf16. (Only the scores:
            s = torch.einsum("thd,shd->hts", q.float(), k.float()) / math.sqrt(self.hd)  # torch.compile mis-types
        s = s.masked_fill(kpos[None, None, :] > qpos[None, :, None], float("-inf"))  # the rest after a longer block.)
        lse = s.logsumexp(-1)
        return torch.einsum("hts,shd->thd", (s - lse[..., None]).exp().to(v.dtype), v).to(q.dtype), lse


@torch.library.custom_op("chrysalis::unit_lower_inverse", mutates_args=())
def unit_lower_inverse(lower: torch.Tensor) -> torch.Tensor:
    """(I + lower)^-1 for strictly lower-triangular [..., c, c] matrices, by forward substitution (a triangular solve).
    An op of its own so torch.compile treats it as one opaque call: its stand-in for solve_triangular gets the output
    strides wrong (LAPACK's column-major result)."""
    eye = torch.eye(lower.shape[-1], device=lower.device, dtype=lower.dtype).expand_as(lower)
    return torch.linalg.solve_triangular(eye + lower, eye, upper=False, unitriangular=True).contiguous()


@unit_lower_inverse.register_fake
def _(lower):
    return torch.empty_like(lower, memory_format=torch.contiguous_format)


def _unit_lower_inverse_setup(ctx, inputs, output):
    ctx.save_for_backward(output)


def _unit_lower_inverse_backward(ctx, grad):  # d(X^-1) = -X^-1 dX X^-1
    inv, = ctx.saved_tensors
    return -(inv.mT @ grad @ inv.mT)


unit_lower_inverse.register_autograd(_unit_lower_inverse_backward, setup_context=_unit_lower_inverse_setup)


def chunk_gated_delta(q, k, v, g, beta, S, chunk=64):
    """The gated delta rule over one sequence, 64 tokens per step: FLA's naive_chunk_gated_delta_rule (fla 0.5.2), with
    its token-by-token forward substitution replaced by one triangular solve. q (already scaled), k, v: [T, H, D];
    g (log decay), beta: [T, H]; S: the state [H, D, D] entering. Returns (o [T, H, D], S leaving). fp32."""
    T, pad = q.shape[0], -q.shape[0] % chunk
    q, k, v = (F.pad(x.transpose(0, 1), (0, 0, 0, pad)) for x in (q, k, v))  # [H, L, D]; padding decays by 1, adds 0
    g, beta = F.pad(g.T, (0, pad)), F.pad(beta.T, (0, pad))
    H, L, D = q.shape
    n = L // chunk
    kb, v = (k * beta[..., None]).view(H, n, chunk, D), (v * beta[..., None]).view(H, n, chunk, D)
    q, k = q.view(H, n, chunk, D), k.view(H, n, chunk, D)
    g = g.view(H, n, chunk).cumsum(-1)
    decay = (g[..., :, None] - g[..., None, :]).tril().exp().tril()  # [H, n, c, c]
    # A = (I + tril(beta k k^T * decay, -1))^-1 by a triangular solve: forward substitution, stable. (Its finite
    # Neumann product (I - L)(I + L^2)(I + L^4)... is exact on paper but cancels catastrophically in fp32 on real text,
    # where consecutive keys are nearly parallel: NaN by the 4th chunk.)
    A = unit_lower_inverse(((kb @ k.transpose(-1, -2)) * decay).tril(-1))
    u, w = A @ v, A @ (kb * g.exp()[..., None])
    o = torch.empty_like(u)
    for i in range(n):
        qi, ki = q[:, i], k[:, i]
        vn = u[:, i] - w[:, i] @ S
        o[:, i] = (qi * g[:, i, :, None].exp()) @ S + ((qi @ ki.transpose(-1, -2)) * decay[:, i]).tril() @ vn
        S = S * g[:, i, -1, None, None].exp() + (ki * (g[:, i, -1, None] - g[:, i]).exp()[..., None]).transpose(-1, -2) @ vn
    return o.view(H, L, D)[:, :T].transpose(0, 1), S


class ShortConv(nn.Conv1d):
    """FLA's ShortConvolution parameters without FLA (weight [C, 1, K], no bias): LinearAttention._recurrent runs it."""

    def __init__(self, hidden_size, kernel_size, activation="silu"):
        super().__init__(hidden_size, hidden_size, kernel_size, groups=hidden_size, bias=False, padding=kernel_size - 1)


class LinearAttention(nn.Module):
    """Gated DeltaNet (Qwen3.8-Next) or Kimi Delta Attention (Kimi K3) via FLA's chunked kernels.

    q, k = L2Norm(SiLU(ShortConv(W x))), v = SiLU(ShortConv(W x)), output = W_o[sigmoid(W_g x) * RMSNorm(o)].
    KDA's gate is computed here in fp32 and the full-precision kernel is called: FLA's safe_gate fast mode (with or
    without its in-kernel gate) leaves dt_bias gradients 7% off (bench/fla_gradcheck.py --kinds kda-kimi-fast).
    """

    def __init__(self, c):
        super().__init__()
        try:
            from fla.modules import ShortConvolution
        except ImportError:  # no FLA (a Mac): the same parameters, run by _recurrent
            ShortConvolution = ShortConv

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

    def forward(self, x, seq, cache=None, idx=None):
        if cache is not None or not x.is_cuda:
            return self._recurrent(x, seq, cache)
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        from fla.ops.kda import chunk_kda

        n = x.shape[0]
        qkv, _ = self.conv(self.qkv(x)[None], cu_seqlens=seq.cu64, cu_seqlens_cpu=seq.cu_cpu)
        q, k, v = qkv.view(1, n, 3, self.h, self.hd).unbind(2)
        bf = torch.bfloat16  # FLA's kernels need one dtype; autocast would leave normalize() outputs in fp32
        q, k, v = F.normalize(q.float(), dim=-1).to(bf), F.normalize(k.float(), dim=-1).to(bf), v.to(bf)
        beta = torch.sigmoid(self.b(x).float())[None].to(bf)
        if self.kind == "gdn":
            g = -self.A_log.exp() * F.softplus(self.a(x).float() + self.dt_bias)
            o, _ = chunk_gated_delta_rule(q, k, v, g[None].to(bf), beta, cu_seqlens=seq.cu64, cu_seqlens_cpu=seq.cu_cpu)
        else:
            z = self.a(x).float().view(n, self.h, self.hd) + self.dt_bias.view(self.h, self.hd)
            g = -5.0 * torch.sigmoid(self.A_log.exp()[:, None] * z)
            o, _ = chunk_kda(q, k, v, g[None].to(bf), beta, cu_seqlens=seq.cu64, cu_seqlens_cpu=seq.cu_cpu)
        o = self.onorm(o[0]) * torch.sigmoid(self.gate(x)).view(n, self.h, self.hd)
        return self.o(o.reshape(n, -1))

    def _recurrent(self, x, seq, cache):
        """The layer in plain PyTorch: the causal short convolution, then the delta rule, chunked for a prompt or a
        document (chunk_gated_delta) and as FLA's naive recurrence for a single token or KDA (naive_recurrent_gated_delta_rule
        / naive_recurrent_kda: the same step with a per-head or a per-channel decay). Inputs are rounded to bf16 as for
        FLA's kernels. With a cache (decoding) it continues this sequence's convolution window and state; without one,
        each document starts from zeros."""
        n, K = x.shape[0], self.conv.weight.shape[-1]
        u = self.qkv(x)
        bf = torch.bfloat16
        if (n == 1 and cache is not None and seq.valid is None and METAL and x.is_mps and not torch.is_grad_enabled()
                and self.kind == "gdn" and self.hd == 128 and K == 4 and x.dtype == torch.float32
                and u.dtype == self.b.weight.dtype == self.a.weight.dtype == bf):  # decoding on a Mac
            conv = cache.get("conv", u.new_zeros(K - 1, u.shape[1]))
            state = cache.get("state", x.new_zeros(self.h, self.hd, self.hd))
            o, cache["conv"], cache["state"] = metal.gdn_decode(x, u, self.b.weight, self.a.weight, self.conv.weight,
                                                                conv, state, self.A_log, self.dt_bias, self.onorm.w)
            return self.o((o * torch.sigmoid(self.gate(x)).view(1, self.h, self.hd)).reshape(1, -1))
        beta = torch.sigmoid(self.b(x).float()).to(bf).float()
        if self.kind == "gdn":
            decay = (-self.A_log.exp() * F.softplus(self.a(x).float() + self.dt_bias)).to(bf).float()[:, :, None]  # [n, H, 1]
        else:
            z = self.a(x).float().view(n, self.h, self.hd) + self.dt_bias.view(self.h, self.hd)
            decay = (-5.0 * torch.sigmoid(self.A_log.exp()[:, None] * z)).to(bf).float()  # [n, H, D]
        if seq.valid is not None:  # a padded prompt chunk: pad tokens neither decay nor update the state
            beta, decay = beta * seq.valid[:, None], decay * seq.valid[:, None, None]
        cu = [0, n] if cache is not None else seq.cu64.tolist()
        outs = []
        for s, e in zip(cu, cu[1:]):
            st = cache if cache is not None else {}
            window = torch.cat([st.get("conv", u.new_zeros(K - 1, u.shape[1])), u[s:e]])  # zeros before a document
            real = e - s if seq.valid is None else seq.valid.sum()  # the window to keep ends at the last real token
            st["conv"] = window.index_select(0, real + torch.arange(K - 1, device=x.device))
            # the depthwise causal convolution as K shifted multiply-adds: fp32 weights and sums, bf16 out, as FLA's
            # kernel (and no convolution op, which torch.compile + autocast on MPS mis-types)
            w = self.conv.weight.float()[:, 0]  # [C, K]
            y = F.silu(sum(window[j:j + e - s].float() * w[:, j] for j in range(K))).to(bf)
            q, k, v = y.view(e - s, 3, self.h, self.hd).unbind(1)
            q = F.normalize(q.float(), dim=-1).to(bf).float() * self.hd ** -0.5
            k, v = F.normalize(k.float(), dim=-1).to(bf).float(), v.to(bf).float()
            S = st.get("state", x.new_zeros(self.h, self.hd, self.hd, dtype=torch.float32))
            if self.kind == "gdn" and e - s > 1:  # a prompt or a document: 64 tokens at a time
                o, S = chunk_gated_delta(q, k, v, decay[s:e, :, 0], beta[s:e], S)
            else:  # one token (decoding), or KDA's per-channel decay
                o = []
                for t in range(e - s):
                    S = S * decay[s + t].exp()[:, :, None]
                    S = S + (beta[s + t, :, None] * k[t])[:, :, None] * (v[t] - (k[t][:, :, None] * S).sum(1))[:, None, :]
                    o.append(torch.einsum("hk,hkv->hv", q[t], S))
                o = torch.stack(o)
            st["state"] = S
            outs.append(o)
        o = self.onorm(torch.cat(outs).to(bf)) * torch.sigmoid(self.gate(x)).view(n, self.h, self.hd)
        return self.o(o.reshape(n, -1))


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate, self.up = Proj(c.d, c.d_ff), Proj(c.d, c.d_ff)
        self.down = Proj(c.d_ff, c.d, zero=True)
        self.clamp = c.clamp

    def forward(self, x):
        return self.down(F.silu(self.gate(x).clamp(max=self.clamp)) * self.up(x).clamp(-self.clamp, self.clamp))


class DepthAttn(nn.Module):
    """AttnRes: a sublayer's input is softmax attention over depth sources, scored by a learned pseudo-query against
    RMSNorm(source) (Eqs. 2-4). The query starts at zero, so the mix starts uniform. Written without stacking the
    sources, so backward keeps only references to them plus one score per source per token."""

    def __init__(self, d):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(d))
        self.w = nn.Parameter(torch.zeros(d))  # zero-centred RMSNorm gain, as elsewhere

    def q(self):
        return (self.query * (1 + self.w)).float()

    def forward(self, sources):
        return depth_attn(sources, self.q()[None])[0][0]  # K7 (kernels/depth_attn.py)


def canonical_ids(path, vocab):
    """Engram's tokenizer compression: token -> smallest id with the same NFKC-lowercased, stripped text."""
    import unicodedata

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(path)
    first, out = {}, torch.arange(vocab)
    for i in range(vocab):
        key = unicodedata.normalize("NFKC", tok.decode([i], skip_special_tokens=False)).lower().strip()
        out[i] = first.setdefault(key, i)
    return out


def shift(x, j, pos, fill=0):
    """x[t - j] within the same document (pos = position in document), else `fill`."""
    if j == 0:
        return x
    rolled = torch.roll(x, j, 0)
    mask = (pos >= j).view(-1, *([1] * (x.dim() - 1)))
    return torch.where(mask, rolled, torch.as_tensor(fill, dtype=x.dtype, device=x.device))


class Engram(nn.Module):
    """DeepSeek Engram (arXiv 2601.07372, Eqs. 1-5): hashed suffix n-gram memory gated by the hidden state.

    e_t = concat over orders n and heads k of E_nk[hash_nk(canonical suffix n-gram)];
    alpha = sigmoid(RMSNorm(h) . RMSNorm(W_K e) / sqrt(d)); V~ = alpha * W_V e;
    Y = SiLU(causal depthwise Conv1D(RMSNorm(V~), kernel 4, dilation max order)) + V~.
    n-grams and the convolution never reach across a document boundary.
    """

    def __init__(self, c):
        super().__init__()
        self.orders, self.heads, self.rows = c.engram_orders, c.engram_heads, c.engram_rows
        n_tab = len(self.orders) * self.heads
        assert c.d % n_tab == 0, "d must split evenly across the hash tables"
        self.table = nn.Parameter(torch.randn(n_tab * self.rows, c.d // n_tab) * 0.02)
        g = torch.Generator().manual_seed(0)
        mult = torch.randint(1, 2**31 - 1, (n_tab, max(self.orders)), generator=g) * 2 + 1  # odd multipliers
        self.register_buffer("mult", mult, persistent=False)
        self.register_buffer("offset", torch.arange(n_tab) * self.rows, persistent=False)
        self.register_buffer("canon", canonical_ids(c.tokenizer, c.vocab), persistent=False)
        self.pad = c.vocab  # stands in for tokens before the document start
        self.wk, self.wv = Proj(c.d, c.d), Proj(c.d, c.d, zero=True)
        self.hn, self.kn, self.vn = RMSNorm(c.d), RMSNorm(c.d), RMSNorm(c.d)
        self.conv = nn.Parameter(torch.zeros(4, c.d))  # starts at zero: Y = V~ at init
        self.dilation = max(self.orders)
        self.d = c.d

    def forward(self, h, idx, seq, cache=None):
        """cache (decoding): this sequence's last tokens and convolution inputs, which new n-grams and taps reach."""
        tok, pos, past = self.canon[idx], seq.pos, 0
        back, taps = max(self.orders) - 1, 3 * self.dilation
        if cache is not None:  # fixed-size history (static shapes compile); rows before the sequence start are never
            if not cache:  # read, as shift() masks any tap that reaches back past position 0
                cache.update(tok=tok.new_full((back,), self.pad), pos=pos.new_full((back,), -1))
            past, tok, pos = back, torch.cat([cache["tok"], tok]), torch.cat([cache["pos"], pos])
        z = []
        for oi, n in enumerate(self.orders):
            hk = torch.zeros(tok.shape[0], self.heads, dtype=torch.int64, device=idx.device)
            for j in range(n):  # multiplicative-XOR hash over the suffix n-gram (int64 products wrap)
                hk = hk ^ (shift(tok, j, pos, self.pad)[:, None] * self.mult[oi * self.heads:(oi + 1) * self.heads, j])
            z.append(torch.remainder(hk, self.rows))
        e = F.embedding(torch.cat(z, 1)[past:] + self.offset, self.table).flatten(1)  # [N, d]
        k, v = self.wk(e), self.wv(e)
        alpha = torch.sigmoid((self.hn(h).float() * self.kn(k).float()).sum(-1, keepdim=True) / math.sqrt(self.d))
        vt = alpha.to(v.dtype) * v
        u, upos, upast = self.vn(vt), seq.pos, 0
        if cache is not None:
            if "u" not in cache:
                cache.update(u=u.new_zeros(taps, u.shape[1]), upos=upos.new_full((taps,), -1))
            upast, u, upos = taps, torch.cat([cache["u"], u]), torch.cat([cache["upos"], upos])
            real = idx.shape[0] if seq.valid is None else seq.valid.sum()  # windows end at the last real token
            rows = lambda x, n: x.index_select(0, real + torch.arange(n, device=x.device))  # noqa: E731
            cache.update(tok=rows(tok, back), pos=rows(pos, back), u=rows(u, taps), upos=rows(upos, taps))
        conv = sum(self.conv[j].to(u.dtype) * shift(u, j * self.dilation, upos) for j in range(4))[upast:]
        return F.silu(conv) + vt


class MoE(nn.Module):
    """Fine-grained MoE: sqrt(softplus) router scores (DeepSeek V4), top-k of E routed experts plus shared experts,
    no token dropping. A sigmoid router saturates to ties at 1.0 that no balancing bias can split (measured).

    Expert width is d_ff / (topk + shared), so active compute equals the dense MLP. Balancing is auxiliary-loss-free:
    a selection bias picks experts but never weights them. It is set by Kimi K3's Quantile Balancing, an exact dual
    step on the balanced-assignment problem (research/01): with alpha_t the (k+1)-th largest biased score of token t,
    b_j = -quantile_{1-k/E}(s_tj - alpha_t) over the batch's tokens, then mean-centred; so each expert would have taken
    exactly k/E of this batch. Each step moves every alpha_t, so it is iterated (warm-started, every micro-batch).
    DeepSeek's sign-step (gamma 1e-3) left 5x imbalance after 30 steps here.
    Experts run on K6, a Triton grouped GEMM: cuBLAS batched GEMM on sm_120 uses WMMA kernels (45-69 TFLOPS) and
    needs padding; torch._grouped_mm on sm_120 is a 7 TFLOPS fallback.
    """

    def __init__(self, c):
        super().__init__()
        self.E, self.k, self.clamp, self.recompute = c.moe_experts, c.moe_topk, c.clamp, c.moe_recompute
        self.global_balance, self._step_scores = c.moe_global_balance, []
        f = c.d_ff // (c.moe_topk + c.moe_shared)
        self.router = nn.Linear(c.d, self.E, bias=False)  # AdamW: Muon destabilized the router in Qwen's runs
        self.register_buffer("bias", torch.zeros(self.E))
        self.register_buffer("load", torch.zeros(self.E))
        bound = 1 / math.sqrt(c.d)
        # gate and up stored together, [E, 2f, d] (rows 0..f-1 gate, f..2f-1 up): one grouped GEMM, no per-call concat.
        # Muon still orthogonalizes each expert's gate and up blocks separately (block shape (f, d)).
        self.w_gu = nn.Parameter(torch.empty(self.E, 2 * f, c.d).uniform_(-bound, bound))
        self.w_down = nn.Parameter(torch.zeros(self.E, c.d, f))
        self.f = f
        # bf16 copies for the kernels, refreshed by sync() once per optimizer step instead of cast every micro-batch
        self.register_buffer("wb_gu", torch.empty(self.w_gu.shape, dtype=torch.bfloat16), persistent=False)
        self.register_buffer("wb_down", torch.empty(self.w_down.shape, dtype=torch.bfloat16), persistent=False)
        self._synced = None
        self.fp8, self.fp8_ok = False, c.moe_fp8  # to_fp8() switches the expert matmuls to FP8 (kernels/grouped_gemm.py)
        self.fuse_wgrad = self.w_gu.numel() + self.w_down.numel() >= 40e6  # see kernels/grouped_gemm._weight_grad
        shared = Config(**{**c.__dict__, "d_ff": f * c.moe_shared})
        self.shared = MLP(shared)

    @torch.no_grad()
    def sync(self):
        """Refresh the bf16 expert weights if the fp32 ones changed: an optimizer step or checkpoint load bumps their
        version, .cuda() moves their storage. Runs eagerly (Model.forward calls it before the compiled blocks), so
        compiled code sees buffers that never change identity. Writes through .data bypass the version counter."""
        if self._synced == "lean":  # drop_masters(): the bf16 copies are all there is
            return
        key = tuple((w._version, w.data_ptr()) for w in (self.w_gu, self.w_down))
        if key != self._synced:
            if self.fp8:
                for name in ("gu", "down"):
                    for buf, val in zip(("w8_", "w8t_", "amax_"), quantize_weight(getattr(self, "w_" + name))):
                        getattr(self, buf + name).copy_(val)
            else:
                self.wb_gu.copy_(self.w_gu)
                self.wb_down.copy_(self.w_down)
            self._synced = key

    @torch.no_grad()
    def drop_masters(self):
        """Inference only: keep the bf16 copies the kernels compute from and free the fp32 weights, which only training
        reads. A scorer sharing the GPU with a trainer needs ~1.7 GB less on Chrysalis 4; its scores are unchanged."""
        self.sync()
        for w in (self.w_gu, self.w_down):
            w.data = torch.empty(0, dtype=w.dtype, device=w.device)
        self._synced = "lean"

    def use_fp8(self):
        """Switch the expert matmuls to FP8: e4m3 weight caches (and their transposes) replace the bf16 ones."""
        self.fp8, self._synced = True, None
        for name in ("gu", "down"):
            w = getattr(self, "w_" + name)
            E, N, K = w.shape
            self.register_buffer("w8_" + name, torch.empty(E, N, K, dtype=FP8, device=w.device), persistent=False)
            self.register_buffer("w8t_" + name, torch.empty(E, K, N, dtype=FP8, device=w.device), persistent=False)
            self.register_buffer("amax_" + name, torch.empty(E, device=w.device), persistent=False)
            self.register_buffer("wb_" + name, torch.empty(0, device=w.device), persistent=False)

    def forward(self, x):
        if not torch.compiler.is_compiling():
            self.sync()
        n, d = x.shape
        if (n == 1 and METAL and x.is_mps and not torch.is_grad_enabled() and x.dtype == torch.float32  # decoding on a Mac
                and self.router.weight.dtype == self.shared.gate.weight.dtype == torch.bfloat16
                and metal.moe_fits(self.E, self.k, d, self.f)):
            return metal.moe_decode(x, self.router.weight, self.bias, self.wb_gu, self.wb_down, self.shared.gate.weight,
                                    self.shared.up.weight, self.shared.down.weight, self.k, self.clamp)
        scores = torch.sqrt(F.softplus(self.router(x).float()))  # DeepSeek V4: unbounded, so no ties at saturation
        idx = (scores + self.bias).topk(self.k, dim=-1).indices
        w = scores.gather(1, idx)
        w = w / w.sum(-1, keepdim=True)
        if not x.is_cuda:  # no Triton (a Mac)
            return self._experts_portable(x, idx, w) + self.shared(x)
        e = idx.flatten()  # assignment a = token * k + j
        order = torch.argsort(e, stable=True)
        counts = torch.zeros(self.E, dtype=e.dtype, device=e.device).scatter_add_(0, e, torch.ones_like(e))  # bincount syncs
        if self.training:  # no state changes here: a recomputed forward (activation checkpointing) must route identically
            self._pending = (counts, scores[::4].clone() if self.global_balance else self._rebalance(scores))
        # K6 grouped GEMM over expert-sorted rows: no padding, no zero-fill, no host sync (kernels/grouped_gemm.py).
        offs = F.pad(counts.cumsum(0), (1, 0)).to(torch.int32)
        tiles = tile_map(counts, n * self.k)
        bf = torch.bfloat16
        xs = x.to(bf).unsqueeze(1).expand(n, self.k, d).reshape(n * self.k, d)[order]  # unique indices: deterministic
        out = (torch.utils.checkpoint.checkpoint(self._experts, xs, offs, tiles, use_reentrant=False)
               if self.recompute and self.training else self._experts(xs, offs, tiles))
        per_assignment = torch.empty_like(out)
        per_assignment[order] = out
        y = (per_assignment.view(n, self.k, d).float() * w[..., None]).sum(1)
        return y.to(x.dtype) + self.shared(x)

    def _experts_portable(self, x, idx, w):
        """The routed experts in plain PyTorch: the kernels' bf16 matmuls, fp32 mixing. Decoding gathers the chosen
        experts' weights; a prompt runs every expert densely; an evaluation pack goes one active expert at a time."""
        xb, bf = x.to(torch.bfloat16), torch.bfloat16
        if idx.numel() <= 64:
            g, u = torch.einsum("nd,nkfd->nkf", xb, self.wb_gu[idx]).split(self.f, dim=-1)
            h = (F.silu(g.clamp(max=self.clamp)) * u.clamp(-self.clamp, self.clamp)).to(bf)
            return (torch.einsum("nkf,nkdf->nkd", h, self.wb_down[idx]).float() * w[..., None]).sum(1).to(x.dtype)
        n = x.shape[0]
        if n <= 2048:  # a prompt: every expert on every token as two large matmuls, the unchosen ones weighted 0.
            # ~E/k times the expert FLOPs, but no host sync and no per-expert launches
            g, u = (xb @ self.wb_gu.view(-1, x.shape[1]).T).view(n, self.E, 2 * self.f).split(self.f, dim=-1)
            h = (F.silu(g.clamp(max=self.clamp)) * u.clamp(-self.clamp, self.clamp)).to(bf)  # [n, E, f]
            out = torch.bmm(h.transpose(0, 1), self.wb_down.transpose(1, 2))  # [E, n, d]
            weight = torch.zeros(n, self.E, device=x.device).scatter(1, idx, w)  # [n, E]
            return (out.float() * weight.T[..., None]).sum(0).to(x.dtype)
        y = torch.zeros(x.shape, dtype=torch.float32, device=x.device)  # an evaluation pack: one expert at a time
        for e in idx.unique().tolist():
            rows, slot = (idx == e).nonzero(as_tuple=True)
            g, u = (xb[rows] @ self.wb_gu[e].T).split(self.f, dim=-1)
            h = (F.silu(g.clamp(max=self.clamp)) * u.clamp(-self.clamp, self.clamp)).to(torch.bfloat16)
            y[rows] += w[rows, slot, None] * (h @ self.wb_down[e].T).float()
        return y.to(x.dtype)

    def _experts(self, xs, offs, tiles):
        """Routed experts on expert-sorted rows: gate and up as one grouped GEMM, then down."""
        if self.fp8:
            gu = grouped_linear_fp8(xs, self.w_gu, self.w8_gu, self.w8t_gu, self.amax_gu, offs, tiles, self.fuse_wgrad)
        else:
            gu = grouped_linear(xs, self.w_gu, offs, tiles, self.wb_gu, self.fuse_wgrad)
        g, u = gu.split(self.f, dim=-1)
        h = (F.silu(g.clamp(max=self.clamp)) * u.clamp(-self.clamp, self.clamp)).to(torch.bfloat16)
        if self.fp8:
            return grouped_linear_fp8(h, self.w_down, self.w8_down, self.w8t_down, self.amax_down, offs, tiles,
                                      self.fuse_wgrad)
        return grouped_linear(h, self.w_down, offs, tiles, self.wb_down, self.fuse_wgrad)

    @torch.no_grad()
    def _rebalance(self, scores, iters=4, stride=4):
        """Quantile Balancing, warm-started from the current bias: 4 dual steps per micro-batch on every 4th token.
        Two Triton kernels per step, exact (kernels/moe_balance.py). Returns the next bias."""
        if scores.is_cuda:
            return quantile_balance(scores, self.bias, self.k, iters, stride)
        return quantile_balance_reference(scores, self.bias, self.k, iters, stride)

    @torch.no_grad()
    def commit(self):
        """After a micro-batch's backward: count its routing and apply the balancing bias for the next micro-batch (or,
        with global balancing, keep its sampled scores for step_balance)."""
        if getattr(self, "_pending", None) is not None:
            counts, out = self._pending
            self.load += counts
            if self.global_balance:
                self._step_scores.append(out)
            else:
                self.bias.copy_(out)  # the bias is not a trained parameter
            self._pending = None

    @torch.no_grad()
    def step_balance(self, iters=4):
        """Global-batch balancing (Kimi K3): one Quantile Balancing solve per optimizer step over every micro-batch's
        sampled scores, applied from the next step. Balancing each 4-sequence micro-batch instead forces every few
        sequences onto all experts, the worst setting in Qwen's study (arXiv 2501.11873)."""
        if self._step_scores:
            self.bias.copy_(self._rebalance(torch.cat(self._step_scores), iters, stride=1))
            self._step_scores = []

    @torch.no_grad()
    def balance(self):
        """Max load / mean load since the last call (1.0 = perfectly balanced), as a tensor (no host sync); resets."""
        load = self.load / self.load.sum().clamp_min(1)
        self.load.zero_()
        return load.max() / load.mean().clamp_min(1e-9)


class Block(nn.Module):
    def __init__(self, c, full, engram=False, moe=False):
        super().__init__()
        norm = (lambda: GatedNorm(c.d, c.d // 8)) if c.gated_norm else (lambda: RMSNorm(c.d))
        self.n1, self.n2 = norm(), norm()
        self.mix = Attention(c) if full else LinearAttention(c)
        self.mlp = MoE(c) if moe else MLP(c)
        self.engram = Engram(c) if engram else None
        self.attnres = c.residual == "attnres"
        if self.attnres:
            self.res1, self.res2 = DepthAttn(c.d), DepthAttn(c.d)

    def forward(self, x, seq, idx, sources=None, cache=None):
        """prenorm: x is the residual stream. attnres: x is this AttnRes block's partial sum (None at a block start)
        and `sources` are the completed block sums, embedding first; returns the updated partial sum.
        cache: this block's decoding state (Model.step), None in training."""
        ec = mc = None
        if cache is not None:
            ec, mc = cache.setdefault("engram", {}), cache.setdefault("mix", {})
        engram = self.engram is not None and idx.dim() == 1  # off for bags of tokens (token superposition)
        if not self.attnres:
            if engram:
                x = x + self.engram(x, idx, seq, ec)
            x = x + self.mix(self.n1(x), seq, mc, idx)
            return x + self.mlp(self.n2(x))
        # Both AttnRes calls attend over the completed sources: one K7 pass for the two queries, then each folds in
        # its own partial sum (the block's running sum before the mixer, and after it).
        qs = torch.stack([self.res1.q(), self.res2.q()])
        o, lse = depth_attn(sources, qs)
        h = o[0] if x is None else merge(o[0], lse[0], x, qs[0])
        if engram:
            y = self.engram(h, idx, seq, ec)
            h, x = h + y, y if x is None else x + y
        a = self.mix(self.n1(h), seq, mc, idx)
        x = a if x is None else x + a
        return x + self.mlp(self.n2(merge(o[1], lse[1], x, qs[1])))


class Cache:
    """One sequence's decoding state: its length so far and each block's state (the attention layers' keys and values,
    the linear-attention layers' delta-rule state and convolution window, Engram's recent tokens), so a new token
    costs one step instead of a pass over the whole context. Model.step fills it."""

    CHUNKS = (256, 64)  # prompt tokens per compiled prefill step (Model.chunk): long prompts in 256s, the tail in 64s

    def __init__(self, layers, max_len=4096):
        """max_len: the longest sequence it can hold (4096 = the training context). The attention layers' key and value
        buffers have a chunk more, for the pads of a prompt's last chunk."""
        self.pos, self.max_len, self.slots = 0, max_len, max_len + max(self.CHUNKS)
        self.blocks = [{"mix": {"cap": self.slots}} for _ in range(layers)]


class Model(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.embed = nn.Embedding(c.vocab, c.d)
        self.blocks = nn.ModuleList(Block(c, full=i % c.attn_every == c.attn_every - 1,
                                          engram=c.engram_rows > 0 and i in c.engram_layers,
                                          moe=c.moe_experts > 0 and i >= c.moe_dense_layers) for i in range(c.layers))
        self.per_block = max(1, c.layers // c.attnres_blocks)  # layers per AttnRes block
        self.final_res = DepthAttn(c.d) if c.residual == "attnres" else None
        self.norm = RMSNorm(c.d)
        self.head = nn.Linear(c.d, c.vocab, bias=False)
        nn.init.zeros_(self.head.weight)
        self.moes = [b.mlp for b in self.blocks if isinstance(b.mlp, MoE)]
        # NITP: from the final hidden state at t, predict the residual stream after the first ~20% of layers at t+1
        # (the paper's best target depth), by cosine, against a stop-gradient target. Training only.
        self.nitp_at = max(1, round(0.2 * c.layers)) if c.nitp else 0
        self.nitp = nn.Sequential(nn.Linear(c.d, c.d, bias=False), nn.SiLU(), nn.Linear(c.d, c.d, bias=False)) if c.nitp else None

    def forward(self, idx, seq, targets=None):
        """Loss if targets are given, else logits. idx [N] tokens, or [N, s] bags of tokens (token superposition: each
        position's input is the mean embedding of its bag's tokens, -1 marking an empty slot). targets [N] or [N, s]."""
        h = self.trunk(idx, seq)
        if targets is None:
            return self.logits(h)
        if not h.is_cuda:
            loss = softcap_ce_reference(h, self.head.weight, targets, self.c.softcap)
        else:  # fused LM head + loss: never materializes the [N, vocab] logits
            loss = linear_softcap_ce(h.to(torch.bfloat16), self.head.weight, targets, self.c.softcap)
        if self.nitp is not None and self.training:
            z, self._nitp_target = self._nitp_target.float(), None
            cos = F.cosine_similarity(self.nitp(h[:-1]).float(), z[1:], dim=-1)
            same = seq.pos[1:] != 0  # the next position continues this document
            loss = loss + self.c.nitp * ((1 - cos) * same).sum() / same.sum().clamp(min=1)
        return loss

    @torch.no_grad()
    def step(self, idx, cache):
        """Logits for the tokens `idx` appended to the sequence in `cache` (a whole prompt at once, or one token while
        decoding); updates the cache."""
        n = idx.shape[0]
        cu = torch.tensor([0, n], device=idx.device)
        pos = torch.arange(cache.pos, cache.pos + n, device=idx.device)
        logits = self.logits(self.trunk(idx, Seq(cu.int(), cu, pos, cache.pos + n), cache))
        cache.pos += n
        return logits

    def decode(self, idx, pos, cache):
        """Logits for one token (idx, pos: [1] tensors) with every shape fixed, for torch.compile. The caller advances
        cache.pos."""
        cu = torch.tensor([0, 1], device=idx.device)
        return self.logits(self.trunk(idx, Seq(cu.int(), cu, pos, cache.slots), cache))

    def chunk(self, idx, pos, n, cache):
        """Logits after a prompt chunk of c tokens (one of Cache.CHUNKS) whose first n (a [1] tensor) are real and the rest pads (any
        token): pads leave the state as it was. Fixed shapes, for torch.compile. The caller advances cache.pos by n."""
        c = idx.shape[0]
        cu = torch.tensor([0, c], device=idx.device)
        seq = Seq(cu.int(), cu, pos, cache.slots, valid=torch.arange(c, device=idx.device) < n)
        return self.logits(self.trunk(idx, seq, cache).index_select(0, n - 1))

    def logits(self, h):
        """Softcapped logits for final hidden states (any subset of rows, so evaluation can go in chunks)."""
        logits = self.head(h).float()
        return self.c.softcap * torch.tanh(logits / self.c.softcap)

    def trunk(self, idx, seq, cache=None):
        """Final hidden states, after the last norm and before the LM head. cache: see Model.step."""
        if not torch.compiler.is_compiling():  # eager, before the compiled blocks: refresh bf16 expert weights after an
            for m in self.moes:  # optimizer step. (A compiled decoding step skips it: the eager prompt pass synced them.)
                m.sync()
        if idx.dim() == 2:  # bags of tokens: the mean of each bag's embeddings
            m = (idx >= 0).unsqueeze(-1)
            x = (self.embed(idx.clamp(min=0)) * m).sum(1) / m.sum(1).clamp(min=1)
        else:
            x = self.embed(idx)
        nitp = self.nitp is not None and self.training
        ck = self.c.recompute and self.training and torch.is_grad_enabled()
        run = (lambda b, *a: torch.utils.checkpoint.checkpoint(b, *a, use_reentrant=False)) if ck else (lambda b, *a: b(*a))
        if self.final_res is None:
            for i, b in enumerate(self.blocks):
                x = run(b, x, seq, idx, *(() if cache is None else (None, cache.blocks[i])))
                if nitp and i + 1 == self.nitp_at:
                    self._nitp_target = x.detach()
        else:  # Block AttnRes: sources = [embedding, completed block sums...], x = the current block's partial sum
            dt = torch.bfloat16 if self.c.attnres_bf16 else torch.float32  # one cast per source, not per use
            sources, x = [x.to(dt)], None
            for i, b in enumerate(self.blocks):
                if i > 0 and i % self.per_block == 0:
                    sources, x = sources + [x.to(dt)], None
                x = run(b, x, seq, idx, sources, *(() if cache is None else (cache.blocks[i],)))
                if nitp and i + 1 == self.nitp_at:  # the residual stream so far: embedding plus every layer's output
                    self._nitp_target = (sum(t.float() for t in sources) + x.float()).detach()
            q = self.final_res.q()
            o, lse = depth_attn(sources, q[None])
            x = merge(o[0], lse[0], x, q)
        return self.norm(x)


def matmul_params(model, blocks_only=False):
    """Parameters that cost FLOPs per token: no embedding or Engram lookups, and routed experts count only for the
    top-k share that each token actually runs. blocks_only drops the LM head (the ladder's non-embedding count)."""
    total = 0
    for n, p in model.named_parameters():
        if n.startswith("embed") or n.endswith(("engram.table", "mome.table")) or (blocks_only and not n.startswith("blocks")):
            continue
        share = model.c.moe_topk / model.c.moe_experts if n.split(".")[-1] in ("w_gu", "w_down") else 1
        total += p.numel() * share
    return int(total)


def flops_per_token(model, seq_len):
    """6 x matmul params, plus causal attention in the full-attention layers (fwd + bwd)."""
    c = model.c
    n_full = sum(isinstance(b.mix, Attention) for b in model.blocks)
    return 6 * matmul_params(model) + 6 * n_full * (c.d // c.head_dim) * c.head_dim * seq_len


# Smallest weight (in x out) that runs in FP8: below 512x1024 the scaling work costs more than the faster matmul saves
# (measured at 512 wide: best for both Chrysalis and the plain transformer).
FP8_MIN_ELEMS = 512 * 1024


def to_fp8(model):
    """Run the big hidden-layer GEMMs in FP8 (torchao, tensorwise scaling: 2.0-2.9x BF16 on the 5090).

    Call after building the optimizers: the swapped modules keep the same weight Parameters, which is checked.
    The LM head is excluded (K1 handles it); so are low-rank gates narrower than 256.
    """
    from torchao.float8 import Float8LinearConfig, convert_to_float8_training

    before = [p for p in model.parameters()]
    convert_to_float8_training(model, config=Float8LinearConfig.from_recipe_name("tensorwise"),
                               module_filter_fn=lambda m, fqn: isinstance(m, nn.Linear) and fqn != "head"
                               and not fqn.endswith("router")
                               and min(m.in_features, m.out_features) >= 256
                               and m.in_features * m.out_features >= FP8_MIN_ELEMS
                               and m.in_features % 16 == 0 and m.out_features % 16 == 0)
    after = {id(p) for p in model.parameters()}
    assert all(id(p) in after for p in before), "FP8 conversion replaced parameters; optimizers would go stale"
    for m in model.modules():  # expert matmuls in FP8 from 1024 wide, where they pay (results/2026-09-30_moe_fp8)
        if isinstance(m, MoE) and m.fp8_ok and m.w_gu.shape[2] >= 1024:
            m.use_fp8()
    return model


def compile_blocks(model):
    """torch.compile each block: fuses norms, gates, clamps and FP8 casts; FLA/varlen ops stay as calls.

    Blocks differ (linear vs full attention, MoE vs dense, Engram or not) and AttnRes passes a growing list of
    sources, so Dynamo compiles one variant per layout. Its default limit of 8 recompiles silently dropped the
    remaining blocks to eager at 16+ layers (2.7x slower at rung C), so the limit is raised to cover them all.
    """
    import torch._dynamo.config as dc

    for name in ("recompile_limit", "cache_size_limit"):
        if hasattr(dc, name):
            setattr(dc, name, max(getattr(dc, name), 4 * len(model.blocks) + 16))
    for name in ("accumulated_recompile_limit", "accumulated_cache_size_limit"):
        if hasattr(dc, name):
            setattr(dc, name, max(getattr(dc, name), 1024))
    for i, b in enumerate(model.blocks):
        model.blocks[i] = torch.compile(b)
    return model
