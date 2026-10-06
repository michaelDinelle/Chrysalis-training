"""Chrysalis model: repeating [linear, linear, linear, full attention] layer groups over a packed token stream.

Tokens arrive flat ([N]) with `Seq.cu*` marking document/row boundaries; every mixer is document-masked.
Design and evidence: RECIPE.md / ROADMAP.md §2 (Qwen3.8-Next, Kimi K3, DeepSeek V4).
"""
import contextlib
import math
import os
import re
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from kernels.reference import (copy_mix, copy_pointer as copy_pointer_reference,
                               linear_softcap_ce as softcap_ce_reference, quantile_balance as quantile_balance_reference)
from kernels import fp8, metal

try:  # the Triton kernels (CUDA machines). Without Triton (a Mac) the model still runs, on the PyTorch paths below:
    # inference and evaluation, with the same outputs (tests/test_generate.py, eval/core.py cross-checks).
    from torch.nn.attention.varlen import varlen_attn
    from kernels.depth_attn import dar_attn, dar_layer, dar_read2, dar_write, depth_attn, merge
    from kernels.moe_balance import quantile_balance
    from kernels.grouped_gemm import (FP8, grouped_linear, grouped_linear_fp8, grouped_linear_mx, quantize_weight,
                                      quantize_weight_mx, tile_map)
    from kernels.linear_ce import linear_softcap_ce
    from kernels.rows import add_rows
    from kernels.copy import copy_pointer
    from kernels.kha import kha
except ImportError:
    from kernels.reference import (dar_attn as _dar_attn, dar_read, dar_read2 as _dar_read2, dar_write as _dar_write,
                                   depth_attn as _depth_attn, kha, merge as _merge)

    def merge(out, lse, partial, q, eps=1e-6):
        """kernels/reference.merge; on the fast Mac path, one Metal kernel after autocast's matrix-vector product."""
        if fast_mps(partial) and partial.dim() == 2 and partial.shape[1] == q.shape[0]:
            return metal.merge_depth(out, lse, partial.float(), partial @ q, eps)
        return _merge(out, lse, partial, q, eps)

    def depth_attn(sources, qs, rows=2048):
        """A pack's sources, stacked by Model.trunk: on a Mac the Metal kernel, in fp32 as the CUDA path's K7; else the
        reference a few thousand rows at a time, which bounds its [NQ, S, rows, D] intermediate. Returns (out, lse,
        sources), the sources passed through, as kernels/depth_attn.depth_attn does."""
        if METAL and FAST_EVAL and metal.depth_attn_fits(sources, qs):
            return (*metal.depth_attn(sources, qs), sources)
        if not torch.is_tensor(sources) or sources.shape[1] <= rows:
            return (*_depth_attn(sources, qs), sources)
        parts = [_depth_attn(sources[:, a:a + rows], qs) for a in range(0, sources.shape[1], rows)]
        return torch.cat([o for o, _ in parts], 1), torch.cat([lse for _, lse in parts], 1), sources

    def dar_metal(*ts):
        """Whether the DAR Metal kernels run on these tensors (None: absent): eager on a Mac, with the fast scorer on
        (kernels/metal.dar_fits); the sources stacked."""
        return (METAL and FAST_EVAL and not torch.compiler.is_compiling()
                and all(t is None or torch.is_tensor(t) and metal.dar_fits(t) for t in ts))

    def dar_attn(sources, qs, rows=2048):
        """The sources, stacked by Model.trunk (a list where gradients flow): on a Mac the Metal kernel, in fp32 as the
        CUDA path's; else kernels/reference.dar_attn a few thousand rows at a time, which bounds its [NQ, rows, 2, D]
        intermediates on an evaluation pack. Returns (out, lse, sources), as kernels/depth_attn.dar_attn does."""
        if dar_metal(sources):
            return (*metal.dar_attn(sources, qs, 1e-5), sources)
        n = sources[0].shape[0]
        if n <= rows:
            return (*_dar_attn(sources, qs), sources)
        parts = [_dar_attn([s[a:a + rows] for s in sources], qs) for a in range(0, n, rows)]
        return torch.cat([o for o, _ in parts], 1), torch.cat([lse for _, lse in parts], 1), sources

    def dar_layer(sources, qs, w, bias, scale, dtype):
        """kernels/reference.dar_layer: on a Mac in bf16 one Metal kernel, the mixer's read fused in; else its attention
        a few thousand rows at a time (dar_attn). Returns (x, beta, out_1, lse_1, sources), as
        kernels/depth_attn.dar_layer does."""
        if dtype == torch.bfloat16 and dar_metal(sources):
            return (*metal.dar_layer(sources, qs, w, bias, scale, 1e-5), sources)
        out, lse, sources = dar_attn(sources, qs)
        x, beta = dar_read(out[0], w, bias, scale)
        return x.to(dtype), beta, out[1].to(dtype), lse[1], sources

    def dar_read2(out, lse, u, beta, y, q, w, bias, scale, kw, kbias, kscale):
        """kernels/reference.dar_read2; on a Mac in bf16, one Metal kernel."""
        if dar_metal(out, u, y):
            return metal.dar_read2(out, lse, u, beta, y, q, w, bias, scale, kw, kbias, kscale, 1e-5)
        return _dar_read2(out, lse, u, beta, y, q, w, bias, scale, kw, kbias, kscale)

    def dar_write(u, beta, y, rho, beta2, m, dtype):
        """kernels/reference.dar_write; on a Mac into bf16, one Metal kernel."""
        if dtype == torch.bfloat16 and m.dtype in (torch.bfloat16, torch.float32) and dar_metal(u, y):
            return metal.dar_write(u, beta, y, rho, beta2, m)
        return _dar_write(u, beta, y, rho, beta2, m, dtype)

METAL = metal.available()  # the Metal kernels (kernels/metal.py) on a Mac: decoding, and scoring evaluation packs
# Scoring on a Mac: Metal kernels for the delta rule's solve and inputs, attention and depth attention, computed as the
# CUDA path computes them; 3x faster than the earlier Mac scorer, which CHRYSALIS_FAST_EVAL=0 restores. Both agree with
# CUDA's scores to near-ties (Chrysalis 4, steps 7000 and 7238: CORE within 0.001, 33 of 9,345 examples flip).
FAST_EVAL = os.environ.get("CHRYSALIS_FAST_EVAL", "1") == "1"
# Memory Grafting's frozen tables (prep/graft.py): the donor states' width (PCA'd), and where a model finds them when no
# loader hands it the states (Model.graft_lookup): on a Mac, data/graft beside the code; train.py sets its own.
GRAFT_DIM, GRAFT_DIR = 512, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "graft")


def as_bf16(x):
    """x in bf16, for the fast Mac path's projections (as autocast would cast it): GatedNorm attaches the copy its
    kernel wrote, which saves the cast."""
    xb = getattr(x, "_bf16", None)
    return xb if xb is not None else x.to(torch.bfloat16)


def fast_mps(x):
    """Eager bf16 inference on a Mac with the fast scorer on: where fused Metal kernels replace runs of PyTorch ops with
    the same roundings (bit for bit), and a layer's input is cast to bf16 once instead of once per projection."""
    return (METAL and FAST_EVAL and x.is_mps and torch.is_autocast_enabled("mps") and not torch.is_grad_enabled()
            and torch.get_autocast_dtype("mps") == torch.bfloat16 and not torch.compiler.is_compiling())


@dataclass
class Config:
    vocab: int = 65536
    d: int = 512
    layers: int = 8
    d_ff: int = 1408
    head_dim: int = 128
    heads: int = 0               # query heads (attention and GDN); 0 = d / head_dim. Width growth trains narrower with
    # the final model's heads (train.py --grow-width)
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
    act: str = "swiglu"          # MLP and expert activation: swiglu | polynorm (arXiv 2411.03884; per expert as in Motif 3)
    residual: str = "prenorm"    # prenorm | attnres (Block Attention Residuals, Kimi; arXiv 2603.15031) | dar (Full Dual
    # Attention Residuals, TeleAI; arXiv 2607.18730: two streams, one depth source per layer)
    attnres_bf16: bool = True    # store AttnRes / DAR sources (embedding, block sums) in bf16: half the depth-attention traffic
    attnres_blocks: int = 8      # target number of AttnRes blocks (the paper: ~8 recovers most of the gain)
    engram_rows: int = 0         # rows per Engram hash table; 0 = off (DeepSeek Engram; arXiv 2601.07372)
    engram_orders: tuple = (2, 3)
    engram_heads: int = 8        # hash heads per n-gram order
    engram_layers: tuple = (1,)  # blocks that get an Engram sublayer (early placement wins in the paper)
    graft: bool = False          # Memory Grafting (arXiv 2605.20948): Engram reads frozen donor n-gram states where they match
    tokenizer: str = "tokenizer/tokenizer.json"  # for Engram's canonical token ids
    moe_experts: int = 0         # routed experts per MoE layer; 0 = dense MLP everywhere
    moe_topk: int = 3            # routed experts per token (+ the shared expert: compute matches the dense MLP)
    moe_shared: int = 1          # shared experts, always active
    moe_dense_layers: int = 1    # the first layers stay dense (DeepSeek, Kimi, MiniMax)
    moe_every: int = 1           # after those, every this-many-th layer is MoE (2: dense and MoE alternate, Marin #6885)
    moe_scale: float = 1.0       # routed experts' renormalized weights times this (DeepSeek V3/V4-Pro, GLM-4.5: 2.5)
    moe_recompute: bool = False  # recompute the expert FFN in backward instead of storing it (memory for compute)
    moe_fp8: bool = True         # with --fp8, expert matmuls in FP8 too: MXFP8 from 768 wide, tensorwise from 1024
    recompute: bool = False      # activation checkpointing per block: store block inputs, recompute the rest in backward
    recompute_depth: bool = False  # AttnRes: blocks keep no copy of their depth-attention outputs (fp32, 2 x [N, d]);
    # backward re-runs K7 on the same inputs, bit for bit (memory for compute: opt-in)
    nitp: float = 0.0            # NITP auxiliary loss weight (arXiv 2605.24956, research/10); 0 = off
    simreg: float = 0.0          # SimReg weight lambda (arXiv 2605.08809: 10 * sqrt(d / 1024)); 0 = off
    canon: bool = False          # Canon convolutions on every MoE/MLP output and the attention keys (arXiv 2512.17351)
    gdn_h0: bool = False         # a learned initial state per Gated DeltaNet layer (Nemotron-Flash's meta tokens, 2511.18890)
    kha: bool = False            # Knocking-Heads value MLP in the full-attention layers (arXiv 2510.23052, Eq. 9)
    exo: bool = False            # ExoFormer's dynamic anchors on the attention queries, keys and gate (arXiv 2601.08131)
    value_residual: bool = False  # every GDN layer after the first mixes in the first one's values (ResFormer, 2410.17897)
    mimetic: bool = False        # full attention's Q, K, V and O uniform, std 0.5 / sqrt(d) (modded-nanogpt #214, 1ee5d10)
    mome_rows: int = 0           # MoME memory rows per full-attention layer (arXiv 2609.15126); 0 = off
    mome_slots: int = 6          # memory slots per row; the gate reads 2 per head
    mome_group: int = 1          # tokens per MoME row (§3.4 c_grp: rows = vocab / group, near tokens grouped; 1 = id modulo rows)
    mome_bags: bool = True       # token superposition: bags read the mean of their tokens' rows (False: Chrysalis 3, off)
    bigram: bool = False         # Engram-lite: a hashed bigram table added to the embedding (modded-nanogpt #201, #360)
    moe_global_balance: bool = False  # Quantile Balancing once per optimizer step over the whole batch (False: per micro-batch)
    cplm: bool = False           # copy-pointer output mixture (modded-nanogpt PR #379): Pointer, gated by the head's <copy> row
    lift: bool = False           # LIFT: the teacher's distribution at each position fed back at the next (arXiv 2609.38149)
    mult: bool = False           # learnable row and column multipliers on every matrix but the head and router (Mult; TII)
    pc: bool = False             # PC layer on the attention/GDN outputs and the dense FFNs (Mult; arXiv 2606.06470)

    def __post_init__(self):
        self.heads = self.heads or self.d // self.head_dim


COPY = 1  # CPLM's <copy>: <|eos|>, never a target (documents only open with <|bos|>); its head row is the gate

RUNGS = {  # RECIPE.md size ladder: (d, layers, d_ff)
    "A": (512, 8, 1408), "B": (768, 12, 2048), "C": (1024, 16, 2816),
    "D": (1280, 20, 3456), "E": (1536, 24, 4096), "F": (2048, 24, 5504),
}

ARCHS = {  # presets; every chrysalis piece has a frontier-lab precedent (README / ROADMAP)
    # Engram: 16 tables x 81929 rows = 20x the vocabulary in slots; Qwen3.8-Next found loss keeps falling with more
    # slots but benchmarks saturate beyond ~20x (research/03). MoE experts are sized per rung by make_config.
    "chrysalis": dict(residual="attnres", engram_rows=81929, moe_experts=32),
    # Chrysalis 6 (research/10x/locked.md; ROADMAP): every counted lever at once, rung B. SimReg's weight is
    # 10 sqrt(d / 1024) at 768; MoME doubled in token pairs; 64 x 512 experts per MoE layer's worth, as 128 in every
    # other layer; Memory Grafting at blocks 1 and 6 (both kept through the depth growth), the hashed Engram its miss
    # fallback (train.py --packed --graft DIR): it sees only the ~20% of positions the table misses, so a fifth of the
    # main Engram's 20x the vocabulary in slots (16 x 16381 rows; 0.4 GB where 81929 rows took 2.0 GB). The experts
    # recompute in backward: 1.15 GB of a 16k-token micro-batch for 2.5% of its GPU time.
    "chrysalis6": dict(residual="dar", moe_experts=128, moe_every=2, moe_scale=2.5, moe_recompute=True, act="polynorm",
                       canon=True, gdn_h0=True, kha=True, exo=True, value_residual=True, mimetic=True, mome_rows=32768,
                       mome_slots=24, mome_group=2, bigram=True, cplm=True, lift=True, mult=True, pc=True, nitp=1.0,
                       simreg=8.66, engram_rows=16381, engram_layers=(1, 6), graft=True,
                       tokenizer="tokenizer/chrysalis6"),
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
    # Prefix sharing (evaluation; the PyTorch/Metal paths only): per segment, the segment it continues (-1: none), so the
    # choices of a multiple-choice question run their shared prompt once. pos then continues the parent's positions.
    parent: list | None = None
    # A cached prompt (evaluation, the same paths): every document continues it, from position len(prompt); per layer,
    # what continuing needs (attention: keys and values; Gated DeltaNet: final state, last 3 convolution inputs; Engram:
    # last tokens and convolution inputs).
    # capture: the pass that computes it, {"n": its length} filled in by the layers.
    prefix: dict | None = None
    capture: dict | None = None
    plans: dict = field(default_factory=dict, repr=False)  # index layouts the packed paths build once per pack
    # Memory Grafting: (each position's donor states [N, layers, 512] bf16, hit [N] bool: its 2-4-gram suffix is in the
    # table), from the loader (chrysalis/data.Packed) or Model.graft_lookup; at a miss the states are meaningless
    graft: tuple | None = None
    lift: tuple | None = None  # LIFT: per position, the teacher's sampled next tokens and counts (kd_ids, kd_cnt [N, slots])
    anchors: torch.Tensor | None = None  # ExoFormer: the pass's normalized anchors [N, 2H + KVH, D] (Model.trunk, once)
    v1: torch.Tensor | None = None  # value residual: the first GDN layer's values, in the layout its path keeps them
    # FLA's chunk indices [C, 2] for the short convolutions, set eagerly by Model.trunk. Compiled code must not look them up
    # in FLA's identity-keyed cache: Dynamo settles the `is` at trace time and guards nothing, so later packs got the entry
    # at the traced position, another pack's (NaN validation, illegal addresses: tests/test_model.test_compiled_levers)
    chunks: torch.Tensor | None = None


def _segments(seq):
    """The pack's segments on the host: (start, length, parent) per segment, int64."""
    cu = (seq.cu_cpu if seq.cu_cpu is not None else seq.cu64.cpu()).long()
    parent = torch.tensor(seq.parent, dtype=torch.long) if seq.parent is not None else torch.full((len(cu) - 1,), -1)
    return cu[:-1], cu[1:] - cu[:-1], parent


def tree_taps(seq, dists, tail=0):
    """For each stream row and each distance d: the row d tokens back along its document, into the segment it continues
    (Seq.parent), else into a cached prompt's last `tail` rows, which the caller stacks after the stream and one fill
    row (rows n+1..n+tail, the prompt's last at n+tail), else that fill row (n). [len(dists), n] int64, on the host."""
    start, length, parent = _segments(seq)
    n = int(start[-1] + length[-1])
    seg = torch.repeat_interleave(torch.arange(len(start)), length)
    loc, up = torch.arange(n) - start[seg], parent[seg]
    pstart, plen = start[up.clamp(min=0)], torch.where(up >= 0, length[up.clamp(min=0)], 0)
    out = []
    for d in dists:
        before = d - plen - loc  # > 0: this many tokens before the document's start
        out.append(torch.where(loc >= d, torch.arange(n) - d, torch.where(before <= 0, pstart + plen + loc - d,
                                                                          torch.where(before <= tail, n + 1 + tail - before, n))))
    return torch.stack(out)


class _Rows(torch.autograd.Function):
    """rows[idx] whose backward adds the rows' gradients straight into table.grad (and returns none): no dense
    [rows, ...] gradient per micro-batch (zero-filled, then scattered into) and no separate pass adding it into .grad.
    Index-put with accumulate sorts the indices, so the sum is deterministic. rows: the table, or its W_eff (Mult), whose
    gradient table.grad then holds."""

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
    """nn.Embedding whose gradient goes straight into weight.grad (_Rows): ~0.5 ms of a 156 ms micro-batch at 768 wide,
    65k rows. torch.autograd.grad() doesn't see the weight's gradient. With learnable multipliers (`mult`, which Model
    gives it), rows of W_eff."""

    def __init__(self, vocab, d):
        super().__init__(vocab, d)
        self.mult = None

    def forward(self, idx):
        rows = self.weight if self.mult is None else self.mult.eff
        if torch.is_grad_enabled() and self.weight.requires_grad:
            return _Rows.apply(self.weight, idx, rows)
        return F.embedding(idx, rows)


class _Eff(torch.autograd.Function):
    """W_eff (Mult.eff) in the forward, its gradient sent to W: W.grad then holds ∂L/∂W_eff, as the FP8 and expert
    weights' kernels leave it, and pull_backs maps it to W and the multipliers once per step."""

    @staticmethod
    def forward(ctx, w, eff):
        return eff.view_as(eff)

    @staticmethod
    def backward(ctx, g):
        return g, None


class Linear(nn.Linear):
    """nn.Linear for the model's own matrices (not the LM head, the router or NITP's head): with learnable multipliers or
    the PC layer on, Model gives it a Mult (`mult`) and it multiplies by W_eff."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mult = None

    def forward(self, x):
        return F.linear(x, self.weight if self.mult is None else _Eff.apply(self.weight, self.mult.eff), self.bias)


class Proj(Linear):
    """A hidden-layer matrix trained by Muon. `heads` > 1: each head's block of rows is orthogonalized separately."""

    def __init__(self, din, dout, heads=1, zero=False):
        super().__init__(din, dout, bias=False)
        self.heads = heads
        if zero:
            nn.init.zeros_(self.weight)


# The PC layer's pc_level 2 (arXiv 2606.06470 Table 1), the level it runs under Muon: g(σ) = σ (a0 + a1 σ² + a2 σ⁴), fitted
# to min(σ / 0.6, 1) on [0, 1.1]
PC_COEFFS = (2.083, -1.643, 0.560)


@torch.no_grad()
def power_iter(w, u, v, q=10, eps=1e-7):
    """The PC layer's spectral-norm vectors (App. F.2): q power iterations on w [..., n, m], warm-started from u [..., n]
    and v [..., m], in fp32 even under autocast. On a zero matrix (the zero-initialized output projections) the old
    vectors stay, so they stay finite."""
    with torch.autocast(w.device.type, enabled=False):
        for _ in range(q):
            nv = (w.mT @ u[..., None])[..., 0]
            nv = nv / (nv.norm(dim=-1, keepdim=True) + eps)
            nu = (w @ nv[..., None])[..., 0]
            nu = nu / (nu.norm(dim=-1, keepdim=True) + eps)
            ok = nu.norm(dim=-1, keepdim=True) > 0.5
            u, v = torch.where(ok, nu, u), torch.where(ok, nv, v)
    return u, v


def pc(w, u, v, a=PC_COEFFS, eps=1e-7):
    """PC(w) = sg[s] g(w / s), s = uᵀ w v + eps (Alg. 1 without γ, which the row multipliers subsume), for fp32 w
    [..., n, m]: s and w / s in fp32, g's matmuls in bf16 as the paper ran them (W_eff ~4e-3 from fp32's), whatever the
    caller's autocast (the caches are built inside the training forward). The gradient flows through s only inside
    w / s. g(X) = X p(XᵀX) on the smaller Gram matrix (App. F.3), p by Horner's rule: each singular value σ of w / s
    becomes σ p(σ²), close to min(σ / 0.6, 1). PC(0) = 0."""
    with torch.autocast(w.device.type, enabled=False):
        s = (u[..., None, :] @ w @ v[..., :, None])[..., 0, 0] + eps
        x = (w / s[..., None, None]).bfloat16()
        tall = x.shape[-2] >= x.shape[-1]
        b = x.mT @ x if tall else x @ x.mT
        eye = torch.eye(b.shape[-1], dtype=b.dtype, device=b.device)
        p = a[0] * eye + b @ (a[1] * eye + a[2] * b)
        return s.detach()[..., None, None] * (x @ p if tall else p @ x).float()


def _fused(fn):
    """fn compiled by Inductor on CUDA, which fuses its elementwise passes over a whole matrix into a kernel or two (they
    are memory-bound: at rung B the experts' multipliers took 2.6x as long eagerly); eager elsewhere (the Mac merges
    once, at load)."""
    compiled = torch.compile(fn, dynamic=True)
    return lambda *t: (compiled if t[0].is_cuda else fn)(*t)


@_fused
def _scale(core, r, c):
    """diag(1 + r) core diag(1 + c) for stacks core [B, n, m], r [B, n], c [B, m]."""
    return (1 + r)[..., None] * core * (1 + c)[..., None, :]


@_fused
def _mult_grads(g, core, r, c):
    """TII Eq. 4, for ∂L/∂W_eff g of W_eff = _scale(core, r, c): (∂L/∂r, ∂L/∂c, ∂L/∂core)."""
    rr, cc = (1 + r)[..., None], (1 + c)[..., None, :]
    k = g * core
    return (k * cc).sum(-1), (k * rr).sum(-2), g * rr * cc


class Mult(nn.Module):
    """Learnable row and column multipliers (TII, arXiv 2601.04890) and the PC layer (arXiv 2606.06470) on one matrix W
    [..., n, m] of the module it belongs to (its attribute `of`; an experts' stack too, multipliers per expert):
    W_eff = diag(1 + r) PC(W) diag(1 + c), r and c zero-centred (their weight decay pulls them toward the identity), PC
    where Model places it. W_eff depends on parameters and per-step buffers, never on the batch, so it is built once per
    optimizer step into the weight's caches (MoE.sync, kernels/fp8.Linear.sync; else sync() here, for Linear, Embedding
    and Pointer), whose matmuls add ∂L/∂W_eff into W.grad over the step's micro-batches; pull_backs maps that to W, r and
    c once. Inference merges W_eff into W (Model.merge). Derivations and placement:
    research/10x/2026-10-05/impl-multipliers-pc.md."""

    CHUNK = 32 * 2**20  # elements per PC evaluation, as Muon's: bounds a large stack's working space at the step's end

    def __init__(self, of, shape, mult, pc):
        super().__init__()
        *lead, n, m = shape
        self.of, self.pc, self.first = of, pc, None
        self.r = nn.Parameter(torch.zeros(*lead, n)) if mult else None
        self.c = nn.Parameter(torch.zeros(*lead, m)) if mult else None
        # PC's power-iteration vectors: random unit vectors, then warm-started every step; kept in checkpoints
        self.register_buffer("u", F.normalize(torch.randn(*lead, n), dim=-1) if pc else None)
        self.register_buffer("v", F.normalize(torch.randn(*lead, m), dim=-1) if pc else None)
        self.register_buffer("eff", None, persistent=False)  # W_eff in fp32 for Linear, Embedding and Pointer (sync)
        self._synced = None

    @torch.no_grad()
    def effective(self, w):
        """W_eff of w, in fp32 (a new tensor)."""
        n, m = w.shape[-2:]
        x = w.detach().reshape(-1, n, m).float()
        if self.pc:  # in chunks: PC's working space
            k, u, v = max(1, self.CHUNK // (n * m)), self.u.view(-1, n), self.v.view(-1, m)
            x = torch.cat([pc(x[a:a + k], u[a:a + k], v[a:a + k]) for a in range(0, len(x), k)])
        if self.r is not None:
            x = _scale(x, self.r.view(-1, n), self.c.view(-1, m))
        return x.view(w.shape)

    def sync(self, w):
        """eff, rebuilt when an optimizer step, a checkpoint load or MetaStep's move may have changed W_eff (the key of
        kernels/fp8.Linear.sync). Eager, before the compiled blocks (Model.trunk)."""
        key = (fp8._steps[0], w._version, w.data_ptr())
        if key != self._synced:
            eff = self.effective(w)
            if self.eff is None or self.eff.shape != eff.shape:
                self.eff = eff
            else:  # in place: train.py's CUDA graphs read it where it is (a new tensor re-recorded them every step)
                self.eff.copy_(eff)
            self._synced = key

    def hold(self, w):
        """MetaStep, after pulling back the first half's gradients: sets them aside, so the second half's accumulate from
        zero at the moved weights; pull_backs adds them back. Zeroed gradients, not None: autograd would make a graph's
        output tensor the new .grad, which the graph's next replay overwrites (train.py's CUDA graphs)."""
        self.first = [(p, p.grad) for p in (w, self.r, self.c) if p is not None and p.grad is not None]
        for p, g in self.first:
            p.grad = torch.zeros_like(g)


@torch.no_grad()
def pull_backs(pairs):
    """For each (weight, Mult) pair, W.grad, which holds ∂L/∂W_eff summed over the step's micro-batches, becomes ∂L/∂W,
    and r.grad, c.grad get ∂L/∂r, ∂L/∂c: TII Eq. 4 around core = PC(W) or W (∂L/∂r_i = Σ_j core_ij c_j Ḡ_ij,
    ∂L/∂c_j = Σ_i r_i core_ij Ḡ_ij, ∂L/∂core = r_i c_j Ḡ_ij), then through PC by one VJP. Once per step, before clipping
    (exact: a VJP is linear in its cotangent), MetaStep's moved PC weights once per half. The matrices of one shape go as
    one stack (one matrix at a time, PC's VJP is a few dozen small, launch-bound kernels), an experts' stack alone and in
    place; PC in chunks of Mult.CHUNK elements. Adds back what Mult.hold set aside."""
    groups = {}
    for w, mu in pairs:
        if w.grad is not None:
            groups.setdefault((w.shape, mu.pc, mu.r is not None) if w.dim() == 2 else id(w), []).append((w, mu))
    join = lambda ts: ts[0] if len(ts) == 1 else torch.cat(ts)  # noqa: E731  (one tensor: no copy)
    for group in groups.values():
        mu0, (n, m) = group[0][1], group[0][0].shape[-2:]
        stack = lambda ts, *s: join([t.view(-1, *s) for t in ts])  # noqa: E731
        W, G = stack([w.detach() for w, _ in group], n, m), stack([w.grad for w, _ in group], n, m)
        if mu0.r is not None:
            r, c = stack([mu.r.detach() for _, mu in group], n), stack([mu.c.detach() for _, mu in group], m)
        if mu0.pc:
            u, v = stack([mu.u for _, mu in group], n), stack([mu.v for _, mu in group], m)
        k = max(1, mu0.CHUNK // (n * m)) if mu0.pc else len(W)
        dw, dr, dc = [], [], []
        for a in range(0, len(W), k):
            with torch.enable_grad():
                x = W[a:a + k].detach().float().requires_grad_(mu0.pc)
                core = pc(x, u[a:a + k], v[a:a + k]) if mu0.pc else x
            g = G[a:a + k]
            if mu0.r is not None:
                gr, gc, g = _mult_grads(g, core.detach(), r[a:a + k], c[a:a + k])
                dr.append(gr)
                dc.append(gc)
            dw.append(torch.autograd.grad(core, x, g)[0] if mu0.pc else g)
        sizes = [w.numel() // (n * m) for w, _ in group]
        dw, dr, dc = (join(t).split(sizes) if t else [None] * len(group) for t in (dw, dr, dc))
        for (w, mu), gw, gr, gc in zip(group, dw, dr, dc):
            w.grad.copy_(gw.view_as(w))  # in place: the experts' is read where it is by train.py's CUDA graphs
            for p, d in ((mu.r, gr), (mu.c, gc)):
                if d is not None:
                    p.grad = d.view_as(p) if p.grad is None else p.grad + d.view_as(p)
    for _, mu in pairs:
        for p, g in mu.first or ():
            if p.grad is None:
                p.grad = g
            else:
                p.grad += g
        mu.first = None


@torch.no_grad()
def power_iters(pairs):
    """PC's u and v for every Mult with PC among pairs ((weight, Mult)), each fitted to its weight as it is: after each
    optimizer step and once before the first (train.py), and at MetaStep's moved weights. Batched over the matrices of
    one shape: one matrix at a time, the iterations' matrix-vector products are launch-bound."""
    shapes = {}
    for w, mu in pairs:
        if mu.pc:
            shapes.setdefault(tuple(w.shape[-2:]), []).append((w, mu))
    for (n, m), group in shapes.items():
        u, v = power_iter(torch.cat([w.detach().reshape(-1, n, m).float() for w, _ in group]),
                          torch.cat([mu.u.view(-1, n) for _, mu in group]), torch.cat([mu.v.view(-1, m) for _, mu in group]))
        sizes = [mu.u.numel() // n for _, mu in group]
        for (_, mu), uu, vv in zip(group, u.split(sizes), v.split(sizes)):
            mu.u.copy_(uu.view_as(mu.u))
            mu.v.copy_(vv.view_as(mu.v))


def mults(model):
    """(weight, Mult) for every matrix with learnable multipliers or the PC layer."""
    return [(getattr(m, mu.of), mu) for m in model.modules() for mu in m.children() if isinstance(mu, Mult)]


def mult_ids(model):
    """ids of the learnable multipliers: an AdamW group of their own, outside gradient clipping and FLOP counts."""
    return {id(p) for _, mu in mults(model) for p in mu.parameters()}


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
        self.down = Linear(dim, rank, bias=False)
        self.up = Linear(rank, dim, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        if fast_mps(x) and x.dtype == torch.float32 and x.dim() == 2 and x.shape[1] % 4 == 0:  # two Metal kernels
            n, nb = metal.gated_norm_in(x, self.norm.w, self.norm.eps)
            out, out._bf16 = metal.gated_norm_out(n, self.up(F.silu(self.down(nb))))
            return out
        n = self.norm(x)
        return n * 2 * torch.sigmoid(self.up(F.silu(self.down(n))))


def rope_angles(seq, frac, theta, D):
    """rope's cos and sin [N, r / 2] for a pack's positions, computed as rope computes them, once per pack."""
    key = ("rope", frac, theta, D)
    if key not in seq.plans:
        r = int(D * frac) // 2 * 2
        inv = theta ** (-torch.arange(0, r, 2, device=seq.pos.device, dtype=torch.float32) / r)
        ang = seq.pos[:, None].float() * inv
        seq.plans[key] = (ang.cos().contiguous(), ang.sin().contiguous())
    return seq.plans[key]


def rope(x, pos, frac, theta):
    """Rotate the first `frac` of each head's dims by position. x [N, H, D], pos [N]."""
    r = int(x.shape[-1] * frac) // 2 * 2
    inv = theta ** (-torch.arange(0, r, 2, device=x.device, dtype=torch.float32) / r)
    ang = pos[:, None].float() * inv
    cos, sin = ang.cos()[:, None], ang.sin()[:, None]
    a, b = x[..., : r // 2].float(), x[..., r // 2: r].float()
    return torch.cat([a * cos - b * sin, a * sin + b * cos, x[..., r:].float()], -1).to(x.dtype)


def _table_read(table, idx, rows, a):
    """The slots a [N, heads, 2] of the tokens' memory rows (MoME.row's ids, modulo `rows`): [N, heads, 2, hd]. A bag
    of tokens (token superposition, idx [N, s], -1 empty) reads the mean of its tokens' rows, as its input is the mean
    of their embeddings: the memory trains through the bags too."""
    if idx.dim() == 2:
        ok = (idx >= 0)[..., None, None]
        mem = (table[idx.clamp(min=0).remainder(rows)] * ok).sum(1) / ok.sum(1).clamp(min=1)
    else:
        mem = table[idx.remainder(rows)]  # [N, slots, hd]
    return torch.gather(mem.unsqueeze(1).expand(-1, a.shape[1], -1, -1), 2, a.unsqueeze(-1).expand(-1, -1, -1, mem.shape[-1]))


class _TableRead(torch.autograd.Function):
    """_table_read whose backward adds the table's gradient straight into gacc (table.grad, which Model.trunk allocates
    while training, as MoE.sync does its experts'), from the picked slots' gradients, K8 (kernels/rows.py): no dense
    [rows, slots, hd] gradient per micro-batch (zero-filled, then scattered into), no [N, slots, hd] one, and no
    separate pass adding it into .grad: 0.6 ms per table at 65k rows. The same values, added atomically as Inductor's
    scatter adds them. A backward mutation of a forward input, which torch.compile keeps in place (as
    kernels/grouped_gemm._weight_grad's)."""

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
    """MoME (arXiv 2609.15126): a token-indexed memory, `slots` vectors per row. A gate on the hidden state picks 2 slots
    per head (sigmoid weights, normalized); their mix is added to that head's attention values through a per-head gate
    2*sigmoid(W h), which starts at 1.

    A token's row: its id modulo the row count (Chrysalis 2-4), or with mome_group > 1 its group's (§3.4) through
    `row_of`, a fixed map whose rows each hold mome_group tokens near in a reference embedding (prep/mome_rows.py).
    train.py puts the map into a new model (the placeholder groups consecutive ids) and checkpoints carry it, so scoring
    never reads the file. Grouped memory runs at the paper's code settings (repo 4f1e20d): the table uniform with std
    d^-1/2, the router zero, the gate on the first 32 channels without bias, both their weights on Muon (the table's
    AdamW settings: chrysalis/optim.build)."""

    def __init__(self, c, heads, hd):
        super().__init__()
        self.rows, self.slots, self.heads = c.mome_rows, c.mome_slots, heads
        if c.mome_group == 1:
            self.table = nn.Parameter(torch.randn(self.rows, self.slots, hd) * 0.02)
            self.gate = Linear(c.d, heads * self.slots)
            self.mix = Linear(c.d, heads)
            nn.init.zeros_(self.mix.weight)
            nn.init.zeros_(self.mix.bias)
            self.register_buffer("row_of", None)
        else:
            assert self.rows * c.mome_group == c.vocab, "grouped MoME: mome_rows = vocab / mome_group"
            s = (3 / c.d) ** 0.5
            self.table = nn.Parameter(torch.empty(self.rows, self.slots, hd).uniform_(-s, s))
            self.gate = Proj(c.d, heads * self.slots, zero=True)
            self.gate.bias = nn.Parameter(torch.zeros(heads * self.slots))
            self.mix = Proj(32, heads, zero=True)
            self.register_buffer("row_of", torch.arange(c.vocab) // c.mome_group)

    def row(self, idx):
        """Token ids -> memory rows through row_of, -1 (a bag's empty slot) kept. Without groups, the ids themselves:
        every reader takes them modulo the row count."""
        return idx if self.row_of is None else torch.where(idx < 0, idx, self.row_of[idx.clamp(min=0)])

    def logits(self, x):
        """The router's slot logits [N, heads * slots] and the gate's [N, heads]."""
        return self.gate(x), self.mix(x[:, :self.mix.in_features])

    def forward(self, x, idx):
        idx = self.row(idx)
        g, m = self.logits(x)
        top, a = g.view(-1, self.heads, self.slots).float().topk(2, dim=-1)  # [N, heads, 2]
        w = torch.sigmoid(top)
        w = w / w.sum(-1, keepdim=True)
        if self.table.grad is not None and torch.is_grad_enabled() and x.is_cuda:  # training: Model.trunk allocated it
            picked = _TableRead.apply(self.table, idx, self.rows, a, self.table.grad)
        else:
            picked = _table_read(self.table, idx, self.rows, a)  # [N, heads, 2, hd]
        return 2 * torch.sigmoid(m.float()).unsqueeze(-1) * (w.unsqueeze(-1) * picked.float()).sum(2)


class KHA(nn.Module):
    """Knocking-Heads Attention's value MLP (arXiv 2510.23052, Eq. 9): v~ = 2 (v W_up * sigmoid(v W_gate)) W_down on
    each KV head's values, the three head_dim x head_dim matrices shared by the layer's KV heads. W_up and W_down are
    the identity plus `up`'s first half and `down` (one GEMM for up and gate), W_gate is `up`'s second half: all zero at
    init, so the values start unchanged (the paper's identity init) and AdamW's weight decay pulls toward the identity.
    The pointwise math runs in fp32, so the identity's share stays exact. Training runs it as K10 (kernels/kha.py: one
    fused pass each way), a Mac as the same math in PyTorch (kernels/reference.kha)."""

    def __init__(self, hd):
        super().__init__()
        self.up, self.down = nn.Linear(hd, 2 * hd, bias=False), nn.Linear(hd, hd, bias=False)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.down.weight)

    def forward(self, v):
        return kha(v, self.up.weight, self.down.weight)


class _SinkAttn(torch.autograd.Function):
    """varlen_attn (flash: causal, over documents, GQA) times the sink factor sigmoid(lse - s), with the factor's whole
    gradient. varlen_attn's backward drops its log-sum-exp's gradient (torch 2.14 ignores grad_lse), so the scores never
    got the sink's share: dL/dlse_t = (1 - sigmoid_t) dy_t . y_t, with dy = dL/dy' sigmoid the gradient flash
    attention's backward takes. That backward reads its output only for the row term D_t = dy_t . out_t of
    dS = P (dP - D), and the whole gradient is P (dP - D + (1 - sigmoid) D) = P (dP - sigmoid D): the same backward,
    given y' = y sigmoid as its output. Exact and free; the forward and dv are bitwise the old ones."""

    @staticmethod
    def forward(ctx, q, k, v, sink, cu, max_len):
        # varlen_attn's own op and arguments (torch/nn/attention/varlen.py): causal, window (-1, 0), GQA
        y, lse, rng = torch.ops.torch_attn._varlen_attn(q, k, v, cu, cu, max_len, max_len, True, None, [-1, 0], True,
                                                        None, None, None)
        s = torch.sigmoid(lse - sink[:, None]).T[..., None]  # [N, H, 1]
        y = y * s.to(y.dtype)
        ctx.save_for_backward(q, k, v, y, lse, s, cu, rng)
        ctx.max_len = max_len
        return y

    @staticmethod
    def backward(ctx, dy):
        q, k, v, y, lse, s, cu, rng = ctx.saved_tensors
        dq, dk, dv = torch.ops.torch_attn._varlen_attn_backward(dy * s.to(dy.dtype), q, k, v, y, lse, cu, cu,
                                                                ctx.max_len, ctx.max_len, True, rng, None, [-1, 0])
        dsink = -((dy.float() * y.float()).sum(-1, keepdim=True) * (1 - s)).sum(0)[:, 0]  # dy'/ds = -y' (1 - sigmoid)
        return dq, dk, dv, dsink, None, None
class Anchors(nn.Module):
    """ExoFormer's anchors (arXiv 2601.08131, Eq. 9): the raw token embedding (a bag's mean during token superposition),
    projected once per pass into query, key and gate anchors that every full-attention layer mixes in (ExoMix), each
    head RMS-normalized with its anchor's own gain: without that norm the paper's gain mostly went. Returns
    [N, 2H + KVH, D] (query heads, KV heads, gate heads) in the projection's dtype."""

    def __init__(self, c):
        super().__init__()
        h, self.hd = c.heads, c.head_dim
        self.sizes = (h, c.kv_heads, h)
        self.proj = Proj(c.d, sum(self.sizes) * self.hd, heads=sum(self.sizes))
        self.w = nn.Parameter(torch.zeros(3, self.hd))  # zero-centred gains, as RMSNorm's

    def forward(self, x):
        a = self.proj(x)
        gain = torch.cat([(1 + w).expand(s, -1) for w, s in zip(self.w, self.sizes)])
        return (F.rms_norm(a.view(x.shape[0], -1, self.hd), (self.hd,), eps=1e-6) * gain).to(a.dtype)


class ExoMix(nn.Module):
    """ExoFormer's dynamic elementwise mix (arXiv 2601.08131, Eqs. 10-12) in one full-attention layer: its raw queries,
    keys and gate logits S become (l_1 y_1) A + (l_2 y_2) S, A the normalized anchor (Anchors), before QK-norm and RoPE
    (and the gate's sigmoid). l: per head and channel, 1 at init; y = sigmoid(GELU(x W_1) W_2 + b), a pair per token
    for each of Q, K and G from the layer's normalized input, 0.5 at init (W_2, b zero): anchor and projection start
    half and half."""

    def __init__(self, c):
        super().__init__()
        assert c.attn_gate, "ExoFormer mixes an anchor into the attention gate"
        h = c.heads
        self.sizes = (h, c.kv_heads, h)
        self.lam = nn.Parameter(torch.ones(2, sum(self.sizes), c.head_dim))
        self.w1, self.w2 = Proj(c.d, 16), Proj(16, 6, zero=True)
        self.b = nn.Parameter(torch.zeros(6))
        self.register_buffer("part", torch.tensor([0] * h + [1] * c.kv_heads + [2] * h), persistent=False)

    def forward(self, x, anchors, q, k, g):
        y = torch.sigmoid(self.w2(F.gelu(self.w1(x))).float() + self.b).view(-1, 2, 3)[..., self.part, None]
        own = torch.cat([q, k, g.view(q.shape[0], -1, q.shape[2])], 1)
        mix = (self.lam[0] * y[:, 0]) * anchors.float() + (self.lam[1] * y[:, 1]) * own.float()
        q, k, g = mix.to(q.dtype).split(self.sizes, 1)
        return q, k, g.reshape(g.shape[0], -1)


class Attention(nn.Module):
    """GQA over documents (varlen flash), QK-norm, partial RoPE, sigmoid output gate, softmax sink; the KHA value MLP
    and MoME memory on the values and ExoFormer's anchors on the queries, keys and gate if configured."""

    def __init__(self, c):
        super().__init__()
        self.c, self.h, self.kvh, self.hd = c, c.heads, c.kv_heads, c.head_dim
        self.qkv = Proj(c.d, (self.h + 2 * self.kvh) * self.hd, heads=self.h + 2 * self.kvh)
        self.qn, self.kn = RMSNorm(self.hd), RMSNorm(self.hd)
        self.gate = Linear(c.d, self.h * self.hd, bias=False) if c.attn_gate else None
        self.sink = nn.Parameter(torch.zeros(self.h)) if c.sink else None
        self.o = Proj(self.h * self.hd, c.d, zero=not c.mimetic)
        if c.mimetic:  # the speedrun's attention init as merged (#214's mimetic V-O, simplified by 1ee5d10): Q, K, V and
            for w in (self.qkv.weight, self.o.weight):  # O uniform with std 0.5 / sqrt(d): nn.Linear's U(+-1/sqrt(fan_in))
                w.data.mul_((3 * w.shape[1] / c.d) ** 0.5 / 2)  # draw rescaled, so the random stream stays the same
        self.kha = KHA(self.hd) if c.kha else None
        self.mome = MoME(c, self.kvh, self.hd) if c.mome_rows else None
        self.canon = Canon(self.kvh * self.hd) if c.canon else None
        self.exo = ExoMix(c) if c.exo else None

    def forward(self, x, seq, cache=None, idx=None):
        n = x.shape[0]
        x = as_bf16(x) if fast_mps(x) else x  # once, not once per projection
        g = None if self.gate is None else self.gate(x)  # beside qkv, in one compiled graph: FP8 casts x once for both
        q, k, v = self.qkv(x).view(n, -1, self.hd).split([self.h, self.kvh, self.kvh], dim=1)
        if self.kha is not None:  # right after the projection, before MoME's add: training, decoding's cache, evaluation
            v = self.kha(v)       # packs and cached prompts all attend over the same values
        if self.canon is not None:  # before QK-norm and RoPE, as Marin's key ShortConv
            k = self.canon(k.reshape(n, -1), seq, None if cache is None else cache.setdefault("canon", {})).view_as(k)
        if self.exo is not None:  # the anchors into the raw queries, keys and gate logits, as the paper orders it
            q, k, g = self.exo(x, seq.anchors, q, k, g)
        if self.mome is not None and idx is not None and (idx.dim() == 1 or self.c.mome_bags):
            if fast_mps(x) and idx.dim() == 1 and self.hd == 128:  # one Metal kernel
                v = metal.mome_values(self.mome.table, self.mome.row(idx), *self.mome.logits(x), v)
            else:
                v = v + self.mome(x, idx).to(v.dtype)
        if cache is None and fast_mps(x) and self.hd == 128 and self.c.rope_frac == 0.5 and q.dtype == torch.bfloat16:
            cos, sin = rope_angles(seq, self.c.rope_frac, self.c.rope_theta, self.hd)  # norm and RoPE: a Metal kernel
            q = metal.qk_norm_rope(q, self.qn.w, cos, sin, self.qn.eps)
            k = metal.qk_norm_rope(k, self.kn.w, cos, sin, self.kn.eps)
        else:
            q = rope(self.qn(q), seq.pos, self.c.rope_frac, self.c.rope_theta)
            k = rope(self.kn(k), seq.pos, self.c.rope_frac, self.c.rope_theta)
        q, k = q.to(v.dtype), k.to(v.dtype)  # autocast leaves rms_norm outputs in fp32
        if cache is None and x.is_cuda:
            if self.sink is None:
                y = varlen_attn(q, k, v, seq.cu32, seq.cu32, seq.max_len, seq.max_len, window_size=(-1, 0),
                                enable_gqa=True)
            else:  # with the sink factor, so that its log-sum-exp path gets a gradient
                y = _SinkAttn.apply(q, k, v, self.sink, seq.cu32, seq.max_len)
            lse = None  # the sink applied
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
                return self.o((y * torch.sigmoid(g).view_as(y) if g is not None else y).reshape(n, -1))
            nk = seq.max_len  # keys that can exist: the sequence so far (eager), or the whole buffer (compiled steps)
            y, lse = self._attend(q, cache["k"][:nk], cache["v"][:nk], seq.pos, cache["kpos"][:nk])
        else:  # no varlen flash attention here (a Mac): documents batched by size
            y, lse = self._attend_packed(q, k, v, seq)
            if seq.capture is not None:
                seq.capture[self] = (k[: seq.capture["n"]], v[: seq.capture["n"]])
            if seq.prefix is not None:
                y, lse = self._prefix(q, y, lse, *seq.prefix[self])
        if cache is None and fast_mps(x) and self.sink is not None and self.gate is not None and self.hd == 128:
            return self.o(metal.attn_gates(y, lse, self.sink, g).reshape(n, -1))  # one Metal kernel
        if self.sink is not None and lse is not None:
            # A sink logit s joins each softmax: out * sum(e^a) / (sum(e^a) + e^s) = out * sigmoid(lse - s).
            y = y * torch.sigmoid(lse - self.sink[:, None]).T[..., None].to(y.dtype)  # lse is [H, N]
        if g is not None:
            y = y * torch.sigmoid(g).view_as(y)
        return self.o(y.reshape(n, -1))

    def _prefix(self, q, y, lse, pk, pv, rows=1024):
        """Folds a cached prompt's keys pk, pv [P, KVH, D], all before every query, into a pack's attention y [N, H, D],
        lse [H, N]: the softmax over both key sets, merged by log-sum-exp as flash attention merges its key blocks.
        Scores and softmax in fp32, the probabilities in bf16 for the values, as _attend does."""
        n, rep, D = q.shape[0], self.h // self.kvh, self.hd
        k32, vt = pk.float().permute(1, 2, 0), pv.transpose(0, 1)  # [KVH, D, P], [KVH, P, D]
        out, out_lse = torch.empty_like(y), torch.empty_like(lse)
        for a in range(0, n, rows):
            b = min(rows, n - a)
            qb = q[a:a + b].view(b, self.kvh, rep, D).permute(1, 2, 0, 3).reshape(self.kvh, rep * b, D)
            with torch.autocast(q.device.type, enabled=False):
                s = (qb.float() @ k32) / math.sqrt(D)  # [KVH, rep * b, P]
                m = s.logsumexp(-1)
                y2 = (s.sub_(m[..., None]).exp_().to(pv.dtype) @ vt).float()  # [KVH, rep * b, D]
            y2 = y2.view(self.kvh, rep, b, D).permute(2, 0, 1, 3).reshape(b, self.h, D)
            l1, l2 = lse[:, a:a + b], m.reshape(self.h, b)
            tot = torch.logaddexp(l1, l2)
            out[a:a + b] = (y[a:a + b].float() * (l1 - tot).exp().T[..., None] + y2 * (l2 - tot).exp().T[..., None]).to(y.dtype)
            out_lse[:, a:a + b] = tot
        return out, out_lse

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

    def _attend_packed(self, q, k, v, seq):
        """_attend for every document of a pack at once: each document's queries over its parent's keys (Seq.parent),
        then its own, causal by position. On a Mac, the Metal kernel, as varlen flash attention on CUDA computes it;
        else batched by size (attn_plan), with _attend's own operations. Returns (y [N, H, D], lse [H, N])."""
        n, rep, D = q.shape[0], self.h // self.kvh, self.hd
        if (METAL and FAST_EVAL and q.is_mps and D == 128 and q.dtype == k.dtype == v.dtype == torch.bfloat16
                and self.h % self.kvh == 0 and self.h // self.kvh <= 3):
            return metal.attend_pack(q, k, v, attn_work(seq, q.device))  # as varlen flash attention: causal blocks only
        y, lse = torch.empty_like(q), torch.empty(self.h, n, device=q.device)
        q, k, v = (torch.cat([t, t.new_zeros(1, *t.shape[1:])]) for t in (q, k, v))  # row n: padding
        pos = torch.cat([seq.pos, seq.pos.new_full((1,), 1 << 30)])  # padding: after everything
        for qrows, krows, sel, dst in attn_plan(seq, q.device):
            B, Gq, Gk = qrows.shape[0], qrows.shape[1], krows.shape[1]
            qb = q[qrows].view(B, Gq, self.kvh, rep, D).permute(0, 2, 3, 1, 4).reshape(B, self.kvh, rep * Gq, D)
            kb, vb = k[krows].transpose(1, 2), v[krows].transpose(1, 2)  # [B, KVH, Gk, D]
            with torch.autocast(q.device.type, enabled=False):
                s = (qb.float() @ kb.float().transpose(-1, -2)) / math.sqrt(D)  # [B, KVH, rep * Gq, Gk]
            late = pos[krows][:, None, :] > pos[qrows][:, :, None]  # [B, Gq, Gk]
            s = s.view(B, self.kvh, rep, Gq, Gk)
            if torch.is_grad_enabled():
                s = s.masked_fill(late[:, None, None], float("-inf"))
                m = s.logsumexp(-1)  # [B, KVH, rep, Gq]
                p = (s - m[..., None]).exp()
            else:  # the same values in place: a pack's scores are its largest tensors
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
    """kernels/metal.attend_pack's query blocks, built once per pack: (first query row, queries (up to 32), document
    start, parent start, parent length) per block, int32."""
    if "attn_work" not in seq.plans:
        start, length, parent = _segments(seq)
        up = parent.clamp(min=0)
        pstart, plen = torch.where(parent >= 0, start[up], 0), torch.where(parent >= 0, length[up], 0)
        nb = (length + 31) // 32
        s = torch.repeat_interleave(torch.arange(len(start)), nb)
        b = torch.arange(len(s)) - torch.repeat_interleave(nb.cumsum(0) - nb, nb)  # block index within its document
        work = torch.stack([start[s] + 32 * b, (length[s] - 32 * b).clamp(max=32), start[s], pstart[s], plen[s]], 1)
        seq.plans["attn_work"] = work.int().to(dev)
    return seq.plans["attn_work"]


def attn_plan(seq, dev, budget=1 << 22):
    """Batches for Attention._attend_packed, built once per pack: (query rows [B, Gq], key rows [B, Gk] (n = padding),
    the real entries of the flattened queries, their rows). A document's keys are its parent's rows, then its own.
    Documents are sorted by key count (prompts and continuations apart) and batched while B * Gq * Gk stays within
    `budget` scores per head; Gq and Gk are padded to 64s, so MPS meets few shapes."""
    if "attn" not in seq.plans:
        start, length, parent = _segments(seq)
        n, docs = int(start[-1] + length[-1]), []
        for i in range(len(start)):
            own = torch.arange(start[i], start[i] + length[i])
            up = int(parent[i])
            docs.append((own, own if up < 0 else torch.cat([torch.arange(start[up], start[up] + length[up]), own])))
        pad = lambda m: -(-m // 64) * 64  # noqa: E731
        batches = []
        for group in ([d for d, u in zip(docs, parent.tolist()) if u < 0], [d for d, u in zip(docs, parent.tolist()) if u >= 0]):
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
    """(I + lower)^-1 for strictly lower-triangular [..., c, c] matrices, by forward substitution (a triangular solve).
    An op of its own so torch.compile treats it as one opaque call: its stand-in for solve_triangular gets the output
    strides wrong (LAPACK's column-major result). On a Mac, a Metal kernel for the 64 x 64 chunks (kernels/metal.py)."""
    if METAL and FAST_EVAL and lower.is_mps and lower.shape[-1] == lower.shape[-2] == 64 and lower.dtype == torch.float32:
        return metal.unit_lower_inverse(lower)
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
    g (log decay), beta: [T, H]; S: the state [H, D, D] entering. Returns (o [T, H, D], S leaving). fp32; under
    autocast (inference, evaluation) its matmuls run in bf16, the state staying fp32."""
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


def lay(x, plan, chunk=64):
    """Stream rows [N, H, ...] into gdn_plan's chunk layout [chunks, H, chunk, ...]: zeros at padding (no decay, no update)."""
    x = torch.cat([x, x.new_zeros(1, *x.shape[1:])])[plan["rows"]]
    return x.view(-1, chunk, *x.shape[1:]).transpose(1, 2)


def _within_chunks(q, k, v, g, beta):
    """The work within chunks for the Metal recurrence: its matmul inputs as autocast rounds them (u, w are bf16
    matmul outputs; qg, kd, P rounded to bf16), all fp32."""
    kb, v = k * beta[..., None], v * beta[..., None]
    g = g.cumsum(-1)
    decay = (g[..., :, None] - g[..., None, :]).tril().exp().tril()
    A = unit_lower_inverse(((kb @ k.transpose(-1, -2)) * decay).tril(-1))
    u, w = A @ v, A @ (kb * g.exp()[..., None])
    del A, kb, v  # eager: free a pack's large chunk tensors as soon as they are used
    qg, kd = q * g.exp()[..., None], k * (g[..., -1:] - g).exp()[..., None]
    P, gl = ((q @ k.transpose(-1, -2)) * decay).tril(), g[..., -1].exp()
    bf = torch.bfloat16
    return u.float(), w.float(), qg.to(bf).float(), kd.to(bf).float(), P.to(bf).float(), gl


_within_chunks_fused = None


def within_chunks(*args):
    """_within_chunks, fused by torch.compile on the fast Mac path: the same values bit for bit, 3x faster. One graph
    per chunk count (a multiple of 64): static shapes run 2x faster than dynamic ones."""
    global _within_chunks_fused
    if not FAST_EVAL:
        return _within_chunks(*args)
    if _within_chunks_fused is None:
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        _within_chunks_fused = torch.compile(_within_chunks, dynamic=False)
    return _within_chunks_fused(*args)


def chunk_gated_delta_packed(q, k, v, g, beta, plan, init=None, keep=False):
    """chunk_gated_delta over every segment of a pack at once, in gdn_plan's chunk layout (lay): q, k, v [chunks, H, 64, D],
    g, beta [chunks, H, 64]. Each segment starts from a zero state, or from its parent's final state (Seq.parent). The
    same operations as chunk_gated_delta, so the same roundings (bf16 matmuls under autocast): the work within chunks
    runs as one batch; the recurrence once per chunk index, over the segments that have one (one Metal kernel on a
    Mac, rounding where autocast does). Returns o in the layout. init [1, H, D, D]: the state every root starts from (a
    cached prompt's) instead of zeros; keep: also return the roots' final states (in plan["root_rank"] order)."""
    H, D = q.shape[1], q.shape[3]
    if METAL and q.is_mps and D == 128 and torch.is_autocast_enabled("mps"):
        # the recurrence's matmul inputs as autocast rounds them (S too, in the kernel); o and its products in bf16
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
    del A, kb, v  # a pack's chunk tensors are large: free them as soon as they are used
    qg, kd = q * g.exp()[..., None], k * (g[..., -1:] - g).exp()[..., None]
    P, gl = ((q @ k.transpose(-1, -2)) * decay).tril(), g[..., -1].exp()
    del decay
    o = torch.empty_like(u)

    def run(S, steps):  # the segments that have a chunk at this index are the first c (sorted by chunk count)
        for off, c in steps:
            i = slice(off, off + c)
            vn = u[i] - w[i] @ S[:c]
            o[i] = qg[i] @ S[:c] + P[i] @ vn
            S = torch.cat([S[:c] * gl[i, :, None, None] + kd[i].transpose(-1, -2) @ vn, S[c:]])  # autograd: no in-place
        return S

    S = run(q.new_zeros(plan["roots"], H, D, D) if init is None else init.expand(plan["roots"], H, D, D).contiguous(),
            plan["root_steps"])
    run(S[plan["child_state"]], plan["child_steps"])
    return (o, S) if keep else o


def gdn_plan(seq, dev, chunk=64):
    """Index layouts for LinearAttention._packed, built once per pack (cached on seq.plans):
    taps: for each token, the rows of the convolution's 3 earlier taps: its own segment's, else its parent's last ones,
      else n (zeros);
    rows: the chunk layout, stream rows (n = padding): first every root segment's chunks, then every continuation's,
      each ordered by chunk index, then by segment (segments sorted by chunk count, so each index's are a prefix);
    root_steps / child_steps: (first chunk, segments) per chunk index; child_state: each continuation's parent among the
      roots; root_kernel / child_kernel: the same for kernels/metal.gdn_recurrence (int32: each step's first chunk,
      chunks per segment, initial state); inv: each stream row's place in the layout."""
    if "gdn" not in seq.plans:
        start, length, parent = _segments(seq)
        n = int(start[-1] + length[-1])
        tail = seq.prefix is not None  # documents continue a cached prompt: their earliest taps are its last 3 inputs
        taps = list(tree_taps(seq, (3, 2, 1), 3 if tail else 0))
        if tail:  # the input gains a zero row and the 3 cached ones: every row of it needs taps
            taps = [torch.cat([t, torch.full((4,), n)]) for t in taps]
        rows, rank, total, plan = [], torch.zeros(len(start), dtype=torch.long), 0, {}
        for name, ids in (("root", torch.nonzero(parent < 0).flatten()), ("child", torch.nonzero(parent >= 0).flatten())):
            nch, order = ((length[ids] + chunk - 1) // chunk).sort(descending=True, stable=True)
            ids, steps = ids[order], []
            rank[ids] = torch.arange(len(ids))
            if name == "root":
                plan["root_rank"] = rank.clone()  # where each root's final state lands (kernels sort by chunk count)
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
        rows = torch.cat(rows + [torch.full((-total % 64 * chunk,), n)])  # chunks in 64s: few shapes for MPS to build
        real = rows < n
        inv = torch.empty(n, dtype=torch.long)
        inv[rows[real]] = torch.nonzero(real).flatten()
        seq.plans["gdn"] = dict(plan, roots=int((parent < 0).sum()), rows=rows.to(dev), inv=inv.to(dev),
                                taps=torch.stack(taps).to(dev))
    return seq.plans["gdn"]


class ShortConv(nn.Conv1d):
    """FLA's ShortConvolution parameters without FLA (weight [C, 1, K], no bias): LinearAttention._recurrent runs it."""

    def __init__(self, hidden_size, kernel_size, activation="silu"):
        super().__init__(hidden_size, hidden_size, kernel_size, groups=hidden_size, bias=False, padding=kernel_size - 1)


class LinearAttention(nn.Module):
    """Gated DeltaNet (Qwen3.8-Next) or Kimi Delta Attention (Kimi K3) via FLA's chunked kernels.

    q, k = L2Norm(SiLU(ShortConv(W x))), v = SiLU(ShortConv(W x)), output = W_o[sigmoid(W_g x) * RMSNorm(o)].
    KDA's gate is computed here in fp32 and the full-precision kernel is called: FLA's safe_gate fast mode (with or
    without its in-kernel gate) leaves dt_bias gradients 7% off (bench/fla_gradcheck.py --kinds kda-kimi-fast).
    Value residual (ResFormer, arXiv 2410.17897 Eq. 5, learnable): the first GDN layer (`first`) hands its values on in
    seq.v1, and every later one writes lambda_1 V_1 + lambda_2 v instead of v, both lambdas 0.5 at init. The values are
    the delta rule's own, after the convolution and SiLU (research/10x 04-residual): layer 0's still carry their
    tokens' identity, which the later layers' state would otherwise have to rebuild.
    """

    def __init__(self, c, first=False):
        super().__init__()
        try:
            from fla.modules import ShortConvolution
        except ImportError:  # no FLA (a Mac): the same parameters, run by _recurrent
            ShortConvolution = ShortConv

        self.kind, self.h, self.hd = c.linear, c.heads, c.head_dim
        self.qkv = Proj(c.d, 3 * self.h * self.hd, heads=3 * self.h)
        self.conv = ShortConvolution(3 * self.h * self.hd, kernel_size=4, activation="silu")
        self.b = Linear(c.d, self.h, bias=False)  # beta
        if self.kind == "gdn":  # per-head decay, Mamba2-style: g = -exp(A_log) * softplus(a x + dt_bias)
            self.a = Linear(c.d, self.h, bias=False)
            self.A_log = nn.Parameter(torch.empty(self.h).uniform_(1, 16).log())
            dt = torch.exp(torch.empty(self.h).uniform_(math.log(1e-3), math.log(1e-1)))
            self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))  # inverse softplus
        else:  # per-channel decay from a low-rank projection: g = -5 * sigmoid(exp(A_log) * (z + dt_bias))
            self.a = nn.Sequential(Linear(c.d, self.hd, bias=False), Linear(self.hd, self.h * self.hd, bias=False))
            self.A_log = nn.Parameter(torch.zeros(self.h))
            self.dt_bias = nn.Parameter(torch.zeros(self.h * self.hd))
        self.onorm = RMSNorm(self.hd)
        self.gate = Linear(c.d, self.h * self.hd, bias=False)
        self.o = Proj(self.h * self.hd, c.d, zero=True)
        # every document (and context-ramp window) starts from this state instead of zeros; zero at init, so the layer
        # starts as without it (GDN only: KDA's kernels are not wired for it)
        self.h0 = nn.Parameter(torch.zeros(self.h, self.hd, self.hd)) if c.gdn_h0 and self.kind == "gdn" else None
        self.hands_v1 = c.value_residual and first
        self.vres = nn.Parameter(torch.full((2,), 0.5)) if c.value_residual and not first else None

    def _mix(self, v, v1):
        """The value residual: lambda_1 v1 + lambda_2 v in fp32, rounded to bf16 as v is, in v's dtype."""
        return (self.vres[0] * v1.float() + self.vres[1] * v.float()).to(torch.bfloat16).to(v.dtype)

    def forward(self, x, seq, cache=None, idx=None):
        if cache is None and not x.is_cuda and self.kind == "gdn":
            return self._packed(x, seq)
        if cache is not None or not x.is_cuda:
            return self._recurrent(x, seq, cache)
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        from fla.ops.kda import chunk_kda
        from kernels import gdn  # noqa: F401  (FLA's state kernels with a wider config search: faster on sm_120, same bits)

        n = x.shape[0]
        gate = self.gate(x)  # beside qkv, before FLA splits the compiled graph: FP8 casts x once for both
        qkv, _ = self.conv(self.qkv(x)[None], cu_seqlens=seq.cu64, cu_seqlens_cpu=seq.cu_cpu, chunk_indices=seq.chunks)
        q, k, v = qkv.view(1, n, 3, self.h, self.hd).unbind(2)
        bf = torch.bfloat16  # FLA's kernels need one dtype; autocast would leave normalize() outputs in fp32
        q, k, v = F.normalize(q.float(), dim=-1).to(bf), F.normalize(k.float(), dim=-1).to(bf), v.to(bf)
        if self.hands_v1:
            seq.v1 = v
        v = v if self.vres is None else self._mix(v, seq.v1)
        beta = torch.sigmoid(self.b(x).float())[None].to(bf)
        if self.kind == "gdn":
            g = -self.A_log.exp() * F.softplus(self.a(x).float() + self.dt_bias)
            h0 = None if self.h0 is None else self.h0.expand(seq.cu64.shape[0] - 1, -1, -1, -1)
            o, _ = chunk_gated_delta_rule(q, k, v, g[None].to(bf), beta, initial_state=h0, cu_seqlens=seq.cu64,
                                          cu_seqlens_cpu=seq.cu_cpu)
        else:
            z = self.a(x).float().view(n, self.h, self.hd) + self.dt_bias.view(self.h, self.hd)
            g = -5.0 * torch.sigmoid(self.A_log.exp()[:, None] * z)
            o, _ = chunk_kda(q, k, v, g[None].to(bf), beta, cu_seqlens=seq.cu64, cu_seqlens_cpu=seq.cu_cpu)
        o = self.onorm(o[0]) * torch.sigmoid(gate).view(n, self.h, self.hd)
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
            state = cache.get("state", x.new_zeros(self.h, self.hd, self.hd) if self.h0 is None else self.h0.float().clone())
            o, cache["conv"], cache["state"], v = metal.gdn_decode(
                x, u, self.b.weight, self.a.weight, self.conv.weight, conv, state, self.A_log, self.dt_bias,
                self.onorm.w, *(() if self.vres is None else (seq.v1, self.vres)))
            if self.hands_v1:
                seq.v1 = v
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
        outs, vs = [], []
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
            vs.append(v)
            v = v if self.vres is None else self._mix(v, seq.v1[s:e])
            S = st.get("state", x.new_zeros(self.h, self.hd, self.hd, dtype=torch.float32) if self.h0 is None
                       else self.h0.float().clone())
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
        if self.hands_v1:
            seq.v1 = torch.cat(vs)
        o = self.onorm(torch.cat(outs).to(bf)) * torch.sigmoid(self.gate(x)).view(n, self.h, self.hd)
        return self.o(o.reshape(n, -1))

    @torch.no_grad()
    def _gate_tables(self):
        """_packed's decay per head and beta for every bf16 projection output (by bit pattern), computed by the same
        PyTorch ops on MPS: [H, 65536] and [65536]. Built once (inference: the parameters don't change)."""
        if getattr(self, "_tables", None) is None:
            every = metal.bf16_values(self.A_log.device).float()
            decay = (-self.A_log.exp() * F.softplus(every.view(-1, 1).expand(-1, self.h) + self.dt_bias)).to(torch.bfloat16)
            self._tables = (decay.float().T.contiguous(), torch.sigmoid(every.view(-1, 1)).to(torch.bfloat16).float().flatten())
        return self._tables

    def _packed(self, x, seq):
        """_recurrent without a cache (GDN), every document of a pack at once instead of one at a time, with the same
        roundings; a document that continues another (Seq.parent) starts from its convolution window and state."""
        plan, n, bf = gdn_plan(seq, x.device), x.shape[0], torch.bfloat16
        fast = fast_mps(x)
        x = as_bf16(x) if fast else x  # once, not once per projection
        u = self.qkv(x)
        if seq.capture is not None:  # a cached prompt: its last 3 convolution inputs
            seq.capture[self] = {"tail": u[seq.capture["n"] - 3: seq.capture["n"]]}
        # a pack that continues one: the convolution's input gains a zero row and those 3 (gdn_plan's taps read them)
        uc = u if seq.prefix is None else torch.cat([u, u.new_zeros(1, u.shape[1]), seq.prefix[self]["tail"]])
        if fast:  # decay and beta: each a function of one bf16 value, read from PyTorch's own table, laid out
            g, beta = metal.gdn_gates(self.a(x), self.b(x), *self._gate_tables(), plan["rows"])
        else:
            beta = torch.sigmoid(self.b(x).float()).to(bf).float()
            decay = (-self.A_log.exp() * F.softplus(self.a(x).float() + self.dt_bias)).to(bf).float()
            g, beta = lay(decay, plan), lay(beta, plan)
        if METAL and FAST_EVAL and x.is_mps and self.hd == 128 and self.conv.weight.shape[-1] == 4:  # one Metal kernel
            q, k, v = metal.gdn_prep(uc, self.conv.weight.float(), plan["taps"], plan["rows"])
        else:
            w, ue = self.conv.weight.float()[:, 0], uc if seq.prefix is not None else torch.cat([u, u.new_zeros(1, u.shape[1])])
            y = F.silu(sum(ue[t[:n]].float() * w[:, j] for j, t in enumerate(plan["taps"])) + u.float() * w[:, 3]).to(bf)
            q, k, v = y.view(n, 3, self.h, self.hd).unbind(1)
            q = F.normalize(q.float(), dim=-1).to(bf).float() * self.hd ** -0.5
            k, v = F.normalize(k.float(), dim=-1).to(bf).float(), v.to(bf).float()
            q, k, v = lay(q, plan), lay(k, plan), lay(v, plan)
        if self.hands_v1:  # in the chunk layout, which every GDN layer of the pack shares
            seq.v1 = v
        v = v if self.vres is None else self._mix(v, seq.v1)
        init = seq.prefix[self]["S"] if seq.prefix is not None else None if self.h0 is None else self.h0.float()[None]
        o = chunk_gated_delta_packed(q, k, v, g, beta, plan, init, keep=seq.capture is not None)
        if seq.capture is not None:  # the prompt is the pass's first document: its final state
            o, S = o
            seq.capture[self]["S"] = S[int(plan["root_rank"][0])][None]
        if fast_mps(x) and self.hd == 128:  # back to stream order, norm and gate: one Metal kernel
            return self.o(metal.gdn_out_norm(o, plan["inv"], self.gate(x), self.onorm.w, self.onorm.eps))
        o = o.transpose(1, 2).reshape(-1, self.h, self.hd)[plan["inv"]]
        o = self.onorm(o.to(bf)) * torch.sigmoid(self.gate(x)).view(n, self.h, self.hd)
        return self.o(o.reshape(n, -1))


def polynorm(x, a, b, eps=1e-6):
    """PolyNorm (arXiv 2411.03884, Eq. 3 and its Algorithm 2): sum over i = 1..3 of a_i * RMSNorm(x^i), plus b, in fp32;
    a [..., 3] and b [...] broadcast over x's leading dims (per expert: one row of each per expert's rows)."""
    x = x.float()
    norm = lambda y: y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)  # noqa: E731
    return a[..., 0:1] * norm(x) + a[..., 1:2] * norm(x * x) + a[..., 2:3] * norm(x * x * x) + b[..., None]


class MLP(nn.Module):
    """SwiGLU with a pre-activation clamp, or PolyNorm with a 1.5x wider hidden layer (the same parameters and FLOPs)."""

    def __init__(self, c):
        super().__init__()
        self.poly = c.act == "polynorm"
        if self.poly:
            self.up, self.down = Proj(c.d, 3 * c.d_ff // 2), Proj(3 * c.d_ff // 2, c.d, zero=True)
            self.poly_a, self.poly_b = nn.Parameter(torch.full((3,), 1 / 3)), nn.Parameter(torch.zeros(()))
        else:
            self.gate, self.up = Proj(c.d, c.d_ff), Proj(c.d, c.d_ff)
            self.down = Proj(c.d_ff, c.d, zero=True)
        self.clamp = c.clamp

    def forward(self, x):
        if self.poly:
            if fast_mps(x) and metal.polynorm_fits(self.up.weight.shape[0]):  # one Metal pass, in the bf16 the matmul
                return self.down(metal.polynorm(self.up(as_bf16(x)), self.poly_a[None], self.poly_b[None]))  # takes
            return self.down(polynorm(self.up(x), self.poly_a, self.poly_b))  # autocast casts it for the matmul
        if fast_mps(x):
            x = as_bf16(x)
            return self.down(metal.swiglu(self.gate(x), self.up(x), self.clamp))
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


def dual_query(d):
    """A DAR pseudo-query pair [2, d] at the released init (zero_antisym): (u, -u) * 0.02 * 1e-3, u a random unit
    vector. Near zero, so the depth mix starts uniform; antisymmetric, the streams' only asymmetry at init (equal
    queries would keep the streams equal, and DAR would train as Block AttnRes)."""
    u = F.normalize(torch.randn(d), dim=0)
    return torch.stack([u, -u]) * 2e-5


class DualRes(nn.Module):
    """One branch's parameters in Dual Attention Residuals (arXiv 2607.18730, Eqs. 8-16), initialized as in the released
    code (github.com/babyinsunshine/Dual-Attention-Residuals, MIT; the configuration its tests pin to the paper). Every
    depth source is a pair of streams [N, 2, d], which the branch's query pair reads (dar_attn) into h [N, 2, d]; the
    branch input is alpha_0 h_0 + alpha_1 h_1 and its output u goes to stream j as beta_j u (dar_read: w, bias, scale).
    A branch that follows another in its block first mixes the block's partial pair P by [[rho, 1 - rho], [1 - rho,
    rho]] (doubly stochastic; dar_keep: keep_w, keep_bias, keep_scale). The maps start at zero and their scales at 1e-2,
    so at init alpha = (1/2, 1/2), beta = (1, 1), rho = sigmoid(4) = 0.982, and the depth mix is uniform. The math:
    kernels/reference.py (dar_attn, dar_merge, dar_read, dar_keep); on CUDA, kernels/depth_attn.py."""

    def __init__(self, d, keep):
        super().__init__()
        self.query = nn.Parameter(dual_query(d))
        self.w = nn.Parameter(torch.zeros(4, 2 * d))  # alpha_0, alpha_1, beta_0, beta_1 maps of the attended pair
        self.bias = nn.Parameter(torch.zeros(4))  # their static logits
        self.scale = nn.Parameter(torch.full((2,), 1e-2))  # alpha's and beta's scales
        if keep:
            self.keep_w = nn.Parameter(torch.zeros(2 * d))
            self.keep_bias, self.keep_scale = nn.Parameter(torch.tensor(4.0)), nn.Parameter(torch.tensor(1e-2))


def canonical_ids(path, vocab):
    """Engram's tokenizer compression: token -> smallest id with the same NFKC-lowercased, stripped text."""
    import unicodedata

    from chrysalis.tok import load

    tok = load(path)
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
    return torch.where(mask, rolled, fill)  # a Python scalar: a tensor made from it would cost a host sync (an H2D copy)


class Engram(nn.Module):
    """DeepSeek Engram (arXiv 2601.07372, Eqs. 1-5): hashed suffix n-gram memory gated by the hidden state.

    e_t = concat over orders n and heads k of E_nk[hash_nk(canonical suffix n-gram)];
    alpha = sigmoid(RMSNorm(h) . RMSNorm(W_K e) / sqrt(d)); V~ = alpha * W_V e;
    Y = SiLU(causal depthwise Conv1D(RMSNorm(V~), kernel 4, dilation max order)) + V~.
    n-grams and the convolution never reach across a document boundary.

    Memory Grafting (Config.graft; arXiv 2605.20948 §3.2, Eqs. 10-14): where a position's longest 2-4-gram suffix is in
    the frozen table (Seq.graft), W_K e and W_V e give way to wk_mem and wv_mem of that n-gram's donor state, taken from
    the donor layer this layer reads (`donor`, Model sets it) and RMS-normalized first (Qwen's massive activations). A
    miss keeps the hashed n-grams, so the table, W_K and W_V learn from misses only. wv_mem starts at zero: the graft
    starts as a no-op. Its two matrices train on Muon, as W_K and W_V do.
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
        self.wk_mem = self.wv_mem = None
        if c.graft:
            self.wk_mem, self.wv_mem, self.donor = Proj(GRAFT_DIM, c.d), Proj(GRAFT_DIM, c.d, zero=True), 0

    def forward(self, h, idx, seq, cache=None):
        """cache (decoding): this sequence's last tokens and convolution inputs, which new n-grams and taps reach.
        Evaluation packs (Seq.parent, Seq.prefix) look back along each document instead (tree_taps): into the segment it
        continues, then a cached prompt's last tokens and convolution inputs."""
        tok, pos, past = self.canon[idx], seq.pos, 0
        back, taps = max(self.orders) - 1, 3 * self.dilation
        pre = seq.prefix[self] if seq.prefix is not None else None
        tree = cache is None and (seq.parent is not None or pre is not None)
        if tree and "engram" not in seq.plans:
            seq.plans["engram"] = (tree_taps(seq, range(1, back + 1), back if pre else 0).to(idx.device),
                                   tree_taps(seq, range(self.dilation, taps + 1, self.dilation), taps if pre else 0).to(idx.device))
        if cache is not None:  # fixed-size history (static shapes compile); rows before the sequence start are never
            if not cache:  # read, as shift() masks any tap that reaches back past position 0
                cache.update(tok=tok.new_full((back,), self.pad), pos=pos.new_full((back,), -1))
            past, tok, pos = back, torch.cat([cache["tok"], tok]), torch.cat([cache["pos"], pos])
        if tree:  # tree_taps' layout: the stream, a fill row, then the cached prompt's last tokens
            tx = torch.cat([tok, tok.new_full((1,), self.pad)] + ([pre["tok"]] if pre else []))
            ago = [tok] + [tx[r] for r in seq.plans["engram"][0]]
        else:
            ago = [shift(tok, j, pos, self.pad) for j in range(back + 1)]
        z = []
        for oi, n in enumerate(self.orders):
            hk = torch.zeros(tok.shape[0], self.heads, dtype=torch.int64, device=idx.device)
            for j in range(n):  # multiplicative-XOR hash over the suffix n-gram (int64 products wrap)
                hk = hk ^ (ago[j][:, None] * self.mult[oi * self.heads:(oi + 1) * self.heads, j])
            z.append(torch.remainder(hk, self.rows))
        e = F.embedding(torch.cat(z, 1)[past:] + self.offset, self.table).flatten(1)  # [N, d]
        k, v = self.wk(e), self.wv(e)
        if self.wk_mem is not None:  # a hit's key and value from its donor state
            states, hit = seq.graft
            s = F.rms_norm(states[:, self.donor].float(), (GRAFT_DIM,), eps=1e-6)
            k, v = torch.where(hit[:, None], self.wk_mem(s), k), torch.where(hit[:, None], self.wv_mem(s), v)
        alpha = torch.sigmoid((self.hn(h).float() * self.kn(k).float()).sum(-1, keepdim=True) / math.sqrt(self.d))
        vt = alpha.to(v.dtype) * v
        u, upos, upast = self.vn(vt), seq.pos, 0
        if seq.capture is not None:  # a cached prompt (the pass's first document): its last tokens and convolution inputs
            end = seq.capture["n"]
            seq.capture[self] = dict(tok=tok[end - back:end], u=u[end - taps:end])
        if cache is not None:
            if "u" not in cache:
                cache.update(u=u.new_zeros(taps, u.shape[1]), upos=upos.new_full((taps,), -1))
            upast, u, upos = taps, torch.cat([cache["u"], u]), torch.cat([cache["upos"], upos])
            real = idx.shape[0] if seq.valid is None else seq.valid.sum()  # windows end at the last real token
            rows = lambda x, n: x.index_select(0, real + torch.arange(n, device=x.device))  # noqa: E731
            cache.update(tok=rows(tok, back), pos=rows(pos, back), u=rows(u, taps), upos=rows(upos, taps))
        if tree:
            ux = torch.cat([u, u.new_zeros(1, u.shape[1])] + ([pre["u"]] if pre else []))
            look = lambda j: u if j == 0 else ux[seq.plans["engram"][1][j - 1]]  # noqa: E731
        else:
            look = lambda j: shift(u, j * self.dilation, upos)  # noqa: E731
        conv = sum(self.conv[j].to(u.dtype) * look(j) for j in range(4))[upast:]
        return F.silu(conv) + vt


class Canon(nn.Module):
    """A Canon layer (Physics of LMs 4.1, arXiv 2512.17351; Marin's ShortConv): y = x + sum_j w_j x_{t-j}, j = 0..3 along
    its document, a residual causal depthwise convolution whose taps start at zero (the identity; weight decay pulls
    back toward it). Chrysalis 6 puts one on every MoE/MLP output and on the attention keys: research/10x 02-mixers,
    the sites that still pay in a hybrid whose linear layers have their own convolutions. Decoding (cache) continues the
    sequence's last 3 inputs; evaluation packs look back along each document into the segment it continues and a cached
    prompt (tree_taps, as Engram does)."""

    K = 4

    def __init__(self, dim):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(self.K, dim))

    def forward(self, x, seq, cache=None):
        back, w = self.K - 1, self.w.float()
        pre = seq.prefix[self] if seq.prefix is not None else None
        if seq.capture is not None:  # a cached prompt (the pass's first document): its last inputs
            seq.capture[self] = x[seq.capture["n"] - back: seq.capture["n"]]
        if cache is not None:  # decoding: this sequence's last `back` inputs, then the new ones
            if "x" not in cache:
                cache.update(x=x.new_zeros(back, x.shape[1]), pos=seq.pos.new_full((back,), -1))
            xs, ps = torch.cat([cache["x"], x]), torch.cat([cache["pos"], seq.pos])
            real = x.shape[0] if seq.valid is None else seq.valid.sum()  # the window ends at the last real token
            rows = real + torch.arange(back, device=x.device)
            cache.update(x=xs.index_select(0, rows), pos=ps.index_select(0, rows))
            taps = [shift(xs, j, ps)[back:] for j in range(1, self.K)]
        elif seq.parent is not None or pre is not None:  # an evaluation pack sharing prefixes
            key = ("canon", back)
            if key not in seq.plans:
                seq.plans[key] = tree_taps(seq, range(1, self.K), back if pre is not None else 0).to(x.device)
            xx = torch.cat([x, x.new_zeros(1, x.shape[1])] + ([pre] if pre is not None else []))
            taps = [xx[r] for r in seq.plans[key]]
        elif torch.is_grad_enabled():  # training: backward recomputes the taps, shifts of x, where a block kept them
            # (three fp32 copies of each MoE output: 0.45 GB of a rung-B 16k-token micro-batch)
            return torch.utils.checkpoint.checkpoint(self._conv, x, seq.pos, use_reentrant=False)
        else:
            return self._conv(x, seq.pos)
        return (x.float() * (1 + w[0]) + sum(t.float() * w[j + 1] for j, t in enumerate(taps))).to(x.dtype)

    def _conv(self, x, pos):
        """The convolution over a pack of whole documents."""
        w = self.w.float()
        return (x.float() * (1 + w[0]) + sum(shift(x, j, pos).float() * w[j] for j in range(1, self.K))).to(x.dtype)


def bigram_rows(x, prev, rows):
    """modded-nanogpt's bigram row (record #360, track_1_short/ngram_table.py; MIT): (36313 x ^ 27191 prev) mod
    (rows - 1) in int32 arithmetic, the products wrapping and the modulo Python's (non-negative); the reserved row
    rows - 1 where prev < 0, a document's first token. In int64 with the wrap written out, so every device gives the
    same rows. Token ids below 2^16."""
    wrap = lambda v: torch.where(v >= 2**31, v - 2**32, v)  # noqa: E731  (an int32 product's low 32 bits, signed)
    return torch.where(prev < 0, rows - 1, torch.bitwise_xor(wrap(36313 * x), wrap(27191 * prev)).remainder(rows - 1))


class Bigram(nn.Module):
    """Engram-lite (modded-nanogpt PR #201 and record #360; nanochat 2026-01-27; research/10x 05-memory): a hashed bigram
    table whose row is added to the token embedding, once, so it reaches every layer through the embedding source.
    5 x vocab rows (nanochat's best), zero-initialized, times a learned scale that starts at 0.1. Position t reads
    bigram_rows(x_t, x_{t-1}) along its document, so no row crosses a document boundary. A bag of tokens (token
    superposition) reads the mean of its tokens' rows, as its input is the mean of their embeddings. The table trains
    with record #360's lean Adam (chrysalis/optim.AdamW) and is stored in bf16, as the record's, its gradient too: 1.0 GB
    at 768 wide where fp32 took 2.0. Rows are read into fp32."""

    def __init__(self, c):
        super().__init__()
        self.table = nn.Parameter(torch.zeros(5 * c.vocab, c.d, dtype=torch.bfloat16))
        self.lam = nn.Parameter(torch.tensor(0.1))

    def forward(self, idx, seq, cache=None):
        """The scaled rows [N, d] for tokens idx [N], or bags [N, s] (-1 empty). The previous token: in a pack the one
        before (a bag's first slot: the last slot of the bag before); decoding (cache), the sequence's last token;
        evaluation packs (Seq.parent, Seq.prefix), the segment a document continues or a cached prompt's last token."""
        pre = seq.prefix[self] if seq.prefix is not None else None
        if seq.capture is not None:  # a cached prompt (the pass's first document): its last token
            seq.capture[self] = idx[seq.capture["n"] - 1: seq.capture["n"]]
        if idx.dim() == 2:
            prev = torch.cat([shift(idx[:, -1:], 1, seq.pos, -1), idx[:, :-1]], 1)
        elif cache is not None:  # decoding: the sequence's last token, then the new ones
            if "tok" not in cache:
                cache.update(tok=idx.new_full((1,), -1), pos=seq.pos.new_full((1,), -1))
            xs, ps = torch.cat([cache["tok"], idx]), torch.cat([cache["pos"], seq.pos])
            last = (idx.shape[0] if seq.valid is None else seq.valid.sum()) + torch.arange(1, device=idx.device)
            cache.update(tok=xs.index_select(0, last), pos=ps.index_select(0, last))  # the last real token
            prev = shift(xs, 1, ps, -1)[1:]
        elif seq.parent is not None or pre is not None:  # an evaluation pack sharing prefixes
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


class Permute(torch.autograd.Function):
    """x[idx] for a permutation idx of x's rows, inv its inverse. The backward gathers, g[inv], where autograd would
    scatter into a zero-filled buffer: compiled, each direction is one fused kernel, without zero-fill or atomics."""

    @staticmethod
    def forward(ctx, x, idx, inv):
        ctx.save_for_backward(inv)
        return x[idx]

    @staticmethod
    def backward(ctx, g):
        inv, = ctx.saved_tensors
        return g[inv], None, None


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
    needs padding; torch._grouped_mm on sm_120 is a 7 TFLOPS fallback. With --fp8 (to_fp8) in MXFP8 from 768 wide and
    tensorwise e4m3 from 1024 (torch._scaled_grouped_mm and torchao's MXFP8 MoE path don't run on sm_120).
    """

    def __init__(self, c):
        super().__init__()
        self.E, self.k, self.clamp, self.recompute = c.moe_experts, c.moe_topk, c.clamp, c.moe_recompute
        self.scale = c.moe_scale
        self.global_balance, self._step_scores = c.moe_global_balance, []
        f = c.d_ff // (c.moe_topk + c.moe_shared)
        self.router = nn.Linear(c.d, self.E, bias=False)  # AdamW: Muon destabilized the router in Qwen's runs
        self.register_buffer("bias", torch.zeros(self.E))
        self.register_buffer("load", torch.zeros(self.E))
        bound = 1 / math.sqrt(c.d)
        # gate and up stored together, [E, 2f, d] (rows 0..f-1 gate, f..2f-1 up): one grouped GEMM, no per-call concat.
        # Muon still orthogonalizes each expert's gate and up blocks separately (block shape (f, d)). PolyNorm: one up
        # projection 1.5f wide instead [E, 1.5f, d] (the same parameters), with each expert's own coefficients.
        self.poly = c.act == "polynorm"
        self.hid = 3 * f // 2 if self.poly else f  # each expert's hidden width
        self.w_gu = nn.Parameter(torch.empty(self.E, self.hid if self.poly else 2 * f, c.d).uniform_(-bound, bound))
        self.w_down = nn.Parameter(torch.zeros(self.E, c.d, self.hid))
        if self.poly:
            self.poly_a, self.poly_b = nn.Parameter(torch.full((self.E, 3), 1 / 3)), nn.Parameter(torch.zeros(self.E))
        self.f = f
        # bf16 copies for the kernels, refreshed by sync() once per optimizer step instead of cast every micro-batch
        self.register_buffer("wb_gu", torch.empty(self.w_gu.shape, dtype=torch.bfloat16), persistent=False)
        self.register_buffer("wb_down", torch.empty(self.w_down.shape, dtype=torch.bfloat16), persistent=False)
        self._synced = None
        self.mult_gu = self.mult_down = None  # the experts' Mults, when Model places them: the copies are then W_eff's
        self.fp8, self.fp8_ok = False, c.moe_fp8  # to_fp8() switches the expert matmuls to FP8: "tensorwise" or "mx"
        shared = Config(**{**c.__dict__, "d_ff": f * c.moe_shared})
        self.shared = MLP(shared)

    def _act(self, gu, e):
        """The experts' activation on their up projections gu [..., 2f or 1.5f]: SwiGLU with its clamp, or PolyNorm with
        expert e's own coefficients (e: each row's expert, broadcastable to gu's leading dims). bf16, as the next
        matmul takes it."""
        if self.poly and fast_mps(gu) and metal.polynorm_fits(gu.shape[-1]):  # one Metal pass (bit for bit)
            rows = gu.reshape(-1, gu.shape[-1])
            return metal.polynorm(rows, self.poly_a, self.poly_b, e.expand(gu.shape[:-1]).reshape(-1)).view(gu.shape)
        if self.poly:
            return polynorm(gu, self.poly_a[e], self.poly_b[e]).to(torch.bfloat16)
        g, u = gu.split(self.f, dim=-1)
        return (F.silu(g.clamp(max=self.clamp)) * u.clamp(-self.clamp, self.clamp)).to(torch.bfloat16)

    @torch.no_grad()
    def sync(self, grad=False):
        """Refresh the bf16 expert weights if the fp32 ones changed: an optimizer step or checkpoint load bumps their
        version, .cuda() moves their storage. With Mults, the copies are W_eff's. Runs eagerly (Model.forward calls it
        before the compiled blocks), so compiled code sees buffers that never change identity. Writes through .data
        bypass the version counter. grad (a training forward): give the expert weights zeroed gradients if they have
        none, for the kernels to add each micro-batch's weight gradient into in place (kernels/grouped_gemm._weight_grad)."""
        if grad:
            for w in (self.w_gu, self.w_down):
                if w.grad is None and w.requires_grad:
                    w.grad = torch.zeros_like(w)
        if self._synced == "lean":  # drop_masters(): the bf16 copies are all there is
            return
        # after any optimizer step too, as kernels/fp8.Linear: fused AdamW does not bump a parameter's version
        key = (fp8._steps[0],) + tuple((w._version, w.data_ptr()) for w in (self.w_gu, self.w_down))
        if key != self._synced:
            for name in ("gu", "down"):
                self.cache(name, getattr(self, "w_" + name))
            self._synced = key

    @torch.no_grad()
    def cache(self, name, w):
        """The copies the kernels compute w_<name> ("gu" or "down") from, made from w: the weight itself (sync), or
        MetaStep's moved weight, which then lives only here until the next sync after an optimizer step (or after
        MetaStep.restore, which drops the key) remakes them. With Mults, W_eff's; quantized with FP8."""
        mu = getattr(self, "mult_" + name)
        w = w if mu is None else mu.effective(w)
        if self.fp8:
            mx = self.fp8 == "mx"
            for buf, val in zip(("w8_", "ws_", "w8t_", "wts_") if mx else ("w8_", "w8t_", "amax_"),
                                (quantize_weight_mx if mx else quantize_weight)(w)):
                getattr(self, buf + name).copy_(val)
        else:
            getattr(self, "wb_" + name).copy_(w)

    @torch.no_grad()
    def drop_masters(self):
        """Inference only: keep the bf16 copies the kernels compute from and free the fp32 weights, which only training
        reads. A scorer sharing the GPU with a trainer needs ~1.7 GB less on Chrysalis 4; its scores are unchanged."""
        self.sync()
        for w in (self.w_gu, self.w_down):
            w.data = torch.empty(0, dtype=w.dtype, device=w.device)
        self._synced = "lean"

    def use_fp8(self, mx=False):
        """Switch the expert matmuls to FP8: e4m3 weight caches (and their transposes) replace the bf16 ones, with a
        scale per expert, or with mx MXFP8's e8m0 scale per 32 elements (kernels/grouped_gemm.grouped_linear_mx)."""
        self.fp8, self._synced = "mx" if mx else "tensorwise", None
        for name in ("gu", "down"):
            w = getattr(self, "w_" + name)
            E, N, K = w.shape
            self.register_buffer("w8_" + name, torch.empty(E, N, K, dtype=FP8, device=w.device), persistent=False)
            self.register_buffer("w8t_" + name, torch.empty(E, K, N, dtype=FP8, device=w.device), persistent=False)
            if mx:  # the scales of both copies: along K, along N
                self.register_buffer("ws_" + name, torch.empty(E, N, K // 32, dtype=torch.uint8, device=w.device),
                                     persistent=False)
                self.register_buffer("wts_" + name, torch.empty(E, K, N // 32, dtype=torch.uint8, device=w.device),
                                     persistent=False)
            else:
                self.register_buffer("amax_" + name, torch.empty(E, device=w.device), persistent=False)
            self.register_buffer("wb_" + name, torch.empty(0, device=w.device), persistent=False)

    def forward(self, x):
        if not torch.compiler.is_compiling():
            self.sync(torch.is_grad_enabled())
        n, d = x.shape
        if (n == 1 and METAL and x.is_mps and not torch.is_grad_enabled() and x.dtype == torch.float32  # decoding on a Mac
                and not self.poly and self.router.weight.dtype == self.shared.gate.weight.dtype == torch.bfloat16
                and self.scale == 1 and metal.moe_fits(self.E, self.k, d, self.f)):
            return metal.moe_decode(x, self.router.weight, self.bias, self.wb_gu, self.wb_down, self.shared.gate.weight,
                                    self.shared.up.weight, self.shared.down.weight, self.k, self.clamp)
        xb = as_bf16(x) if fast_mps(x) else x
        if fast_mps(x) and self.E <= 32 and self.k <= 8 and not self.poly:  # one Metal kernel, the same values
            idx, w = metal.moe_route_pack(self.router(xb), self.bias, self.k)
            return self._experts_portable(x, idx, w * self.scale, xb) + self.shared(xb)
        scores = torch.sqrt(F.softplus(self.router(xb).float()))  # DeepSeek V4: unbounded, so no ties at saturation
        idx = (scores + self.bias).topk(self.k, dim=-1).indices
        w = scores.gather(1, idx)
        w = w / w.sum(-1, keepdim=True) * self.scale
        if not x.is_cuda:  # no Triton (a Mac)
            return self._experts_portable(x, idx, w, xb) + self.shared(xb)
        e = idx.flatten()  # assignment a = token * k + j
        # stable, so the same order as sorting the int64 ids; 8-bit keys take one radix pass instead of eight
        order = torch.argsort(e.to(torch.uint8) if self.E <= 256 else e, stable=True)
        inv = torch.empty_like(order).scatter_(0, order, torch.arange(order.numel(), device=order.device))
        counts = torch.zeros(self.E, dtype=e.dtype, device=e.device).scatter_add_(0, e, torch.ones_like(e))  # bincount syncs
        if self.training:  # no state changes here: a recomputed forward (activation checkpointing) must route identically
            self._pending = (counts, scores[::4].clone() if self.global_balance else self._rebalance(scores))
        # K6 grouped GEMM over expert-sorted rows: no padding, no zero-fill, no host sync (kernels/grouped_gemm.py).
        offs = F.pad(counts.cumsum(0), (1, 0)).to(torch.int32)
        tiles = tile_map(counts, n * self.k)
        xb = x.to(torch.bfloat16)
        out = (torch.utils.checkpoint.checkpoint(self._experts, xb, order, inv, offs, tiles, use_reentrant=False)
               if self.recompute and self.training else self._experts(xb, order, inv, offs, tiles))
        y = (out.view(n, self.k, d).float() * w[..., None]).sum(1)
        return y.to(x.dtype) + self.shared(x)

    def _experts_portable(self, x, idx, w, xb=None):
        """The routed experts in plain PyTorch: the kernels' bf16 matmuls, fp32 mixing. Decoding gathers the chosen
        experts' weights; a prompt runs every expert densely; an evaluation pack sorts its rows by expert, as the CUDA
        path does, for two grouped matmuls (torch._grouped_mm)."""
        xb = (x if xb is None else xb).to(torch.bfloat16)
        if idx.numel() <= 64:
            h = self._act(torch.einsum("nd,nkfd->nkf", xb, self.wb_gu[idx]), idx)
            return (torch.einsum("nkf,nkdf->nkd", h, self.wb_down[idx]).float() * w[..., None]).sum(1).to(x.dtype)
        n = x.shape[0]
        if n * self.E <= 65536:  # a prompt: every expert on every token as two large matmuls, the unchosen ones weighted
            # 0. ~E/k times the expert FLOPs, but no host sync and no per-expert launches. Up to 2,048 tokens at 32
            # experts: at 128, [n, E, hidden] in fp32 outgrew the Mac scorer's 3 GB
            h = self._act((xb @ self.wb_gu.view(-1, x.shape[1]).T).view(n, self.E, -1),
                          torch.arange(self.E, device=x.device))  # [n, E, hidden]
            out = torch.bmm(h.transpose(0, 1), self.wb_down.transpose(1, 2))  # [E, n, d]
            weight = torch.zeros(n, self.E, device=x.device).scatter(1, idx, w)  # [n, E]
            return (out.float() * weight.T[..., None]).sum(0).to(x.dtype)
        e = idx.flatten()  # an evaluation pack; assignment a = token * k + j
        order = torch.argsort(e, stable=True)
        count = torch.zeros(self.E, dtype=e.dtype, device=e.device).scatter_add_(0, e, torch.ones_like(e))
        # Each expert's rows padded to a multiple of 256 in a fixed-size buffer (no host sync): MPS builds grouped_mm's
        # kernels per group size, so with every routing new it ran at ~4 TFLOPS, and at ~9 with sizes that recur.
        padded = (count + 255) // 256 * 256
        offs, es = padded.cumsum(0), e[order]
        e_rows = torch.searchsorted(offs, torch.arange(len(e) + 256 * self.E, device=e.device), right=True).clamp(
            max=self.E - 1) if self.poly else None  # each padded row's expert
        if x.is_mps:  # torch._grouped_mm on MPS reads device offsets on the host, which waits for every queued kernel, at
            # both calls. Host offsets (the same results) are read once, without waiting for the gathers queued after them
            host, ready = offs.int().to("cpu", non_blocking=True), torch.mps.Event()
            ready.record()
        dest = torch.arange(len(e), device=e.device) - (count.cumsum(0) - count)[es] + (offs - padded)[es]
        pos, src = torch.empty_like(dest), torch.full((len(e) + 256 * self.E,), n, device=e.device)
        pos[order], src[dest] = dest, order // self.k  # each assignment's padded row; each padded row's token (n: none)
        fast = fast_mps(x) and x.shape[1] % 4 == 0 and self.f % 4 == 0 and not self.poly
        xs = metal.moe_rows(xb, src) if fast else torch.cat([xb, xb.new_zeros(1, x.shape[1])])[src]
        if x.is_mps:
            torch.mps.Event().record()  # commits the gathers: the GPU runs them while the host waits for the offsets
            ready.synchronize()
            offs = host
        else:
            offs = offs.int()
        gu = torch._grouped_mm(xs, self.wb_gu.transpose(1, 2), offs=offs)
        if x.is_mps:
            torch.mps.Event().record()  # commits it, to run while the host encodes the rest
        h = metal.swiglu(*gu.split(self.f, dim=-1), self.clamp) if fast else self._act(gu, e_rows)
        out = torch._grouped_mm(h, self.wb_down.transpose(1, 2), offs=offs)
        if METAL and FAST_EVAL and x.is_mps and x.shape[1] % 4 == 0:  # in slot order, as CUDA mixes them; one pass
            return metal.moe_combine(out, pos, w).to(x.dtype)
        y = 0  # in ascending expert order, each product and sum in fp32, as the per-expert loop this replaced did
        for j in idx.argsort(-1).unbind(1):
            y = y + w.gather(1, j[:, None]) * out[pos.view(n, self.k).gather(1, j[:, None])[:, 0]].float()
        return y.to(x.dtype)

    def _experts(self, xb, order, inv, offs, tiles):
        """Routed experts, gate and up as one grouped GEMM, then down: each token's k expert outputs, token-major
        [n * k, d]. The matmuls run on expert-sorted rows (order: the token-major assignment ids sorted by expert, inv
        its inverse) and read token rows and write outputs by index, so no permuted copy is made (tensorwise FP8 makes
        them: its weight-gradient matmul reads the activations transposed). The weight gradients go straight into
        w.grad when sync() allocated it (training)."""
        n, d = xb.shape
        if self.fp8 == "tensorwise":
            xs = Permute.apply(xb.unsqueeze(1).expand(n, self.k, d).reshape(n * self.k, d), order, inv)
            gu = grouped_linear_fp8(xs, self.w_gu, self.w8_gu, self.w8t_gu, self.amax_gu, offs, tiles, self.w_gu.grad)
        else:
            gu = self._grouped("gu", xb, offs, tiles, x_rows=(order // self.k).int(), inv=inv)
        e_rows = torch.searchsorted(offs[1:].long(), torch.arange(n * self.k, device=xb.device), right=True) if self.poly else None
        h = self._act(gu, e_rows)  # rows in expert order: row r belongs to expert e when offs[e] <= r < offs[e + 1]
        if self.fp8 == "tensorwise":
            return Permute.apply(grouped_linear_fp8(h, self.w_down, self.w8_down, self.w8t_down, self.amax_down, offs,
                                                    tiles, self.w_down.grad), inv, order)
        return self._grouped("down", h, offs, tiles, y_rows=order.int())

    def _grouped(self, name, x, offs, tiles, **rows):
        """K6 over the experts' w_<name> ("gu" or "down") in bf16, or in MXFP8 after use_fp8(mx=True); rows: the token
        gathers and scatters (grouped_linear's x_rows, inv, y_rows)."""
        w = getattr(self, "w_" + name)
        if self.fp8 == "mx":
            wq = tuple(getattr(self, buf + name) for buf in ("w8_", "ws_", "w8t_", "wts_"))
            return grouped_linear_mx(x, w, wq, offs, tiles, w.grad, **rows)
        return grouped_linear(x, w, offs, tiles, getattr(self, "wb_" + name), w.grad, **rows)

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
            if self.global_balance:  # kept to the step's end: a copy, as a CUDA graph's next replay overwrites its output
                self._step_scores.append(out.clone())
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
    def __init__(self, c, full, engram=False, moe=False, first=False):
        super().__init__()
        norm = (lambda: GatedNorm(c.d, c.d // 8)) if c.gated_norm else (lambda: RMSNorm(c.d))
        self.n1, self.n2 = norm(), norm()
        self.mix = Attention(c) if full else LinearAttention(c, first)
        self.mlp = MoE(c) if moe else MLP(c)
        self.engram = Engram(c) if engram else None
        self.canon = Canon(c.d) if c.canon else None
        self.attnres, self.dar = c.residual == "attnres", c.residual == "dar"
        if self.attnres:
            self.res1, self.res2 = DepthAttn(c.d), DepthAttn(c.d)
        if self.dar:  # every layer is a DAR block of its own, so only its second branch mixes a partial pair
            self.dar1, self.dar2 = DualRes(c.d, keep=False), DualRes(c.d, keep=True)

    def queries(self):
        """The two pseudo-queries, before the mixer and before the MLP: AttnRes's [2, D]; DAR's [2, 2, D], a pair each."""
        if self.dar:
            return torch.stack([self.dar1.query, self.dar2.query])
        return torch.stack([self.res1.q(), self.res2.q()])

    def forward(self, x, seq, idx, depth=None, cache=None):
        """prenorm: x is the residual stream. attnres: x is this AttnRes block's partial sum (None at a block start)
        and `depth` = (out, lse, queries, dtype): both queries' attention over the completed block sums, embedding first
        (Model.trunk runs it); returns the updated partial sum, in `dtype` if it is given (the sum completes a block and
        becomes a source: the cast fuses into the last add, forward and backward). dar: x is the mixer's input and
        `depth` = (beta, out, lse, query, dtype): its write gates, and the MLP query pair's attention over the sources
        (Model.trunk's dar_layer); returns the layer's output pair [N, 2, d], in `dtype` (a source). cache: this block's
        decoding state (Model.step), None in training."""
        ec = mc = cc = None
        if cache is not None:
            ec, mc, cc = cache.setdefault("engram", {}), cache.setdefault("mix", {}), cache.setdefault("canon", {})
        mlp = lambda h: self.mlp(h) if self.canon is None else self.canon(self.mlp(h), seq, cc)  # noqa: E731
        engram = self.engram is not None and idx.dim() == 1  # off for bags of tokens (token superposition)
        if not self.attnres and not self.dar:
            if engram:
                x = x + self.engram(x, idx, seq, ec)
            x = x + self.mix(self.n1(x), seq, mc, idx)
            return x + mlp(self.n2(x))
        if self.dar:  # the mixer read the sources alone; the MLP reads them with the mixer's write folded in
            beta, o, lse, q, dtype = depth
            y = None
            if engram:  # added to the mixer's input, and written to both streams with beta = 1
                y = self.engram(x, idx, seq, ec)
                x = x + y
            u, d = self.mix(self.n1(x), seq, mc, idx), self.dar2
            x, beta2, rho = dar_read2(o, lse, u, beta, y, q, d.w, d.bias, d.scale, d.keep_w, d.keep_bias, d.keep_scale)
            return dar_write(u, beta, y, rho, beta2, mlp(self.n2(x)), dtype)
        # Both AttnRes calls attend over the completed sources: one K7 pass for the two queries, then each folds in
        # its own partial sum (the block's running sum before the mixer, and after it).
        o, lse, qs, dtype = depth
        h = o[0] if x is None else merge(o[0], lse[0], x, qs[0])
        if engram:
            y = self.engram(h, idx, seq, ec)
            h, x = h + y, y if x is None else x + y
        a = self.mix(self.n1(h), seq, mc, idx)
        x = a if x is None else x + a
        x = x + mlp(self.n2(merge(o[1], lse[1], x, qs[1])))
        return x if dtype is None else x.to(dtype)


class Lift(nn.Module):
    """LIFT (arXiv 2609.38149, §3.1, Eq. 5): the teacher's next-token distribution at position i, s (its sampled tokens
    and counts in the KD cache, chrysalis/data.Packed), is fed at position i + 1 through the input embedding, e = E^T s,
    and fused with that position's token embedding h by a SwiGLU layer: h + W_d(SiLU(W_g u) * W_u u),
    u = [RMSNorm(h); RMSNorm(W_s e)]. W_d starts at zero, so the model starts as without it. A segment's first position
    reads a learned vector in place of e; so does every position without a state (the paper's b): its predecessor has no
    samples, prefix state dropout dropped it (training), or no states are given (the paper's "w/o states", a
    refinement's first pass). States never cross a segment boundary. Scoring and generation feed the model its own
    predictions (Model.lift_state): scoring and prompts refined once (Model.refine), decoding one step's for the next
    (Cache.lift)."""

    DROP = 0.5  # prefix state dropout's probability per segment (App. A.1, Eq. 8)
    TOP = 12  # the model's own states: its 12 likeliest next tokens (Model.lift_state), as the teacher's ~12 samples

    def __init__(self, d):
        super().__init__()
        self.s = Proj(d, d)
        self.gate, self.up = Proj(2 * d, 2 * d), Proj(2 * d, 2 * d)
        self.down = Proj(2 * d, d, zero=True)
        self.hn, self.en = RMSNorm(d), RMSNorm(d)
        self.first, self.blank = nn.Parameter(torch.randn(d)), nn.Parameter(torch.randn(d))  # drawn as embedding rows

    def states(self, seq, E, training=False, carry=None):
        """e [N, d] for every position of a pack: E^T s from the previous position's samples (previous()), E the input
        embedding's weight; `first` at a segment start, `blank` without a state. training: prefix state dropout, per
        segment with probability DROP: m uniform on 0..length, and positions 0 < pos < m get `blank` (so the model also
        learns whole segments without states). carry: see previous()."""
        n = seq.pos.shape[0]
        e = self.blank.expand(n, -1)
        prev = self.previous(seq, carry)
        if prev is not None:
            ids, cnt = prev
            total = cnt.sum(1, keepdim=True)
            keep = total[:, 0] > 0
            if training:
                cu = seq.cu64
                seg = torch.searchsorted(cu, torch.arange(n, device=cu.device), right=True) - 1
                r = torch.rand(2, cu.shape[0] - 1, device=cu.device)
                m = torch.where(r[0] < self.DROP, (r[1] * (cu[1:] - cu[:-1] + 1)).long(), 0)
                keep &= seq.pos >= m[seg]
            # the weighted sum of E's rows in one kernel, no [N, slots, d] gather; its backward sums a row's repeats in
            # parallel, where the embedding's in-place index_put_ adds them one at a time (12 gathers through it: 136 ms
            # per rung-B micro-batch, measured)
            s = F.embedding_bag(torch.where(cnt > 0, ids, 0), E, per_sample_weights=cnt / total.clamp(min=1), mode="sum")
            e = torch.where(keep[:, None], s, e)
        return torch.where((seq.pos == 0)[:, None], self.first, e)

    @staticmethod
    def previous(seq, carry=None):
        """Each row's predecessor's distribution (ids, weights or counts) [N, slots], from seq.lift (each row's own, for
        the token after it): the row before it in its segment; in an evaluation pack, back into the segment it
        continues (Seq.parent) or into the cached prompt (Seq.prefix["lift"]["last"]) along its document (tree_taps);
        decoding, the cached sequence's (carry, Cache.lift) for the first row. None without any. A row with none has
        counts 0."""
        if carry is not None:  # one sequence that continues a cache: a decoding step or a prompt chunk
            own = seq.lift if seq.lift is not None else tuple(t.new_zeros(seq.pos.shape[0], t.shape[1]) for t in carry)
            return tuple(torch.cat([c, t[:-1]]) for c, t in zip(carry, own))
        if seq.lift is None:
            return None
        if seq.parent is None and seq.prefix is None:
            return tuple(shift(t, 1, seq.pos) for t in seq.lift)  # none at a segment start
        last = seq.prefix["lift"]["last"] if seq.prefix is not None else (None, None)
        if "lift" not in seq.plans:
            seq.plans["lift"] = tree_taps(seq, (1,), int(seq.prefix is not None))[0].to(seq.pos.device)
        return tuple(torch.cat([t, t.new_zeros(1, t.shape[1])] + ([p] if p is not None else []))[seq.plans["lift"]]
                     for t, p in zip(seq.lift, last))

    def forward(self, h, e):
        u = torch.cat([self.hn(h), self.en(self.s(e))], -1)
        return h + self.down(F.silu(self.gate(u)) * self.up(u))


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
        self.copy = {}  # CPLM: each position's pointer key and token (Model.mixture)
        self.lift = None  # LIFT: the state the next token reads, its predecessor's prediction (ids, weights [1, TOP])
        self.bigram = {}  # Bigram: the sequence's last token
        self.graft = {}  # Memory Grafting: the sequence's last 3 tokens (Model.graft_lookup)


class Pointer(nn.Module):
    """CPLM's copy pointer (modded-nanogpt PR #379, MIT): one 128-wide attention head on the final normed state over the
    earlier tokens of the row's own document, plus a learned sink key (not normed). Queries and keys are RMS-normed, the
    queries times a learned gain: unnormed, the record saw the scores grow until the pointer's softmax saturated on wrong
    sources and the gate collapsed. Returns each row's p_copy, the attention mass on earlier copies of its target, and
    a_sink, the sink's (kernels/copy.py); K1 mixes them into the head's distribution through its <copy> row. Inference
    takes the whole next-token distribution instead (log_mix). The record's init: projections U(+-sqrt(3 / d)), sink
    N(0, 1 / 128), gain 1. With learnable multipliers (`mult`, which Model gives it), the projections are W_eff's."""

    def __init__(self, d, dim=128):
        super().__init__()
        self.qk = nn.Parameter(torch.empty(2 * dim, d).uniform_(-(3 / d) ** 0.5, (3 / d) ** 0.5))  # queries, then keys
        self.sink = nn.Parameter(torch.randn(dim) * dim ** -0.5)
        self.gain = nn.Parameter(torch.ones(()))
        self.mult = None

    def project(self, h):
        """Queries and keys [N, D] for final states h [N, d], in bf16 on every device (as autocast makes them on CUDA),
        so the Mac's paths see the training kernel's inputs."""
        qk = self.qk if self.mult is None else _Eff.apply(self.qk, self.mult.eff)
        q, k = F.linear(h.to(torch.bfloat16), qk.to(torch.bfloat16)).chunk(2, -1)
        q = (F.rms_norm(q.float(), (q.shape[-1],)) * self.gain).to(torch.bfloat16)
        return q, F.rms_norm(k.float(), (k.shape[-1],)).to(torch.bfloat16)

    def forward(self, h, idx, y, seq):
        """Training: (p_copy, a_sink) [N] fp32 for final states h [N, d], input tokens idx [N] and targets y [N] (-1:
        none)."""
        q, k = self.project(h)
        return (copy_pointer if q.is_cuda else copy_pointer_reference)(q, k, self.sink, idx, y, seq.cu32)

    def log_mix(self, logits, q, k, tok, valid):
        """The mixture's next-token log-probabilities [R, V] for R rows: their capped logits [R, V] and queries q
        [R, D], over keys k [K, D] holding tokens tok [K], each row reading those where valid [R, K], and the sink. fp32
        with autocast off, as the training kernels compute it: the pointer's mass goes to the tokens it reads (p_copy
        over the vocabulary), then kernels.reference.copy_mix. <copy> is not a token: its column gets 1e-30, never
        drawn, and finite, so the sampler's statistics over the vocabulary stay defined."""
        with torch.autocast(q.device.type, enabled=False):
            D = q.shape[1]
            s = (q.float() @ k.float().T * D ** -0.5).masked_fill(~valid, float("-inf"))
            a = torch.cat([s, (q.float() @ self.sink.float() * D ** -0.5)[:, None]], 1).softmax(1)
            p_copy = torch.zeros(logits.shape, device=logits.device).scatter_add_(1, tok.expand(len(q), -1), a[:, :-1])
            lp = logits.float().log_softmax(-1)
            p = copy_mix(lp.exp(), lp[:, COPY:COPY + 1].exp(), p_copy, a[:, -1:])
            p[:, COPY] = 0
            return p.clamp(min=1e-30).log()


class Model(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.embed = Embedding(c.vocab, c.d)
        self.blocks = nn.ModuleList(Block(c, full=i % c.attn_every == c.attn_every - 1,
                                          engram=c.engram_rows > 0 and i in c.engram_layers,
                                          moe=c.moe_experts > 0 and i >= c.moe_dense_layers
                                          and i % c.moe_every == c.moe_every - 1, first=i == 0) for i in range(c.layers))
        self.anchors = Anchors(c) if c.exo else None
        self.per_block = max(1, c.layers // c.attnres_blocks)  # layers per AttnRes block
        self.final_res = DepthAttn(c.d) if c.residual == "attnres" else None
        self.final_dar = nn.Parameter(dual_query(c.d)) if c.residual == "dar" else None  # DAR's output query pair
        self._blocks = list(self.blocks)  # unwrapped, for queries(): compile_blocks replaces the entries of self.blocks
        self.norm = RMSNorm(c.d)
        self.head = nn.Linear(c.d, c.vocab, bias=False)
        nn.init.zeros_(self.head.weight)
        self.pointer = Pointer(c.d) if c.cplm else None
        self.moes = [b.mlp for b in self.blocks if isinstance(b.mlp, MoE)]
        self.momes = [b.mix.mome for b in self.blocks if getattr(b.mix, "mome", None) is not None]
        self.fp8_layers = []  # to_fp8's layers, whose e4m3 weight copies trunk() refreshes as the experts' bf16 ones
        # NITP: from the final hidden state at t, predict the residual stream after the first ~20% of layers at t+1
        # (the paper's best target depth), by cosine, against a stop-gradient target. Training only.
        self.nitp_at = max(1, round(0.2 * c.layers)) if c.nitp else 0
        self.nitp = nn.Sequential(nn.Linear(c.d, c.d, bias=False), nn.SiLU(), nn.Linear(c.d, c.d, bias=False)) if c.nitp else None
        self.lift = Lift(c.d) if c.lift else None  # last: every other parameter draws the same initial values either way
        self.bigram = Bigram(c) if c.bigram else None  # draws none
        # Learnable multipliers on every matrix of the model's own: each Linear (all but the LM head, router, NITP head and
        # KHA's within-head maps, which K10 reads raw), the embedding, the routed experts and CPLM's pointer bank. The PC
        # layer on the attention and GDN output projections and the dense FFNs: the MLPs, the shared experts and LIFT's
        # fusion layer (not on the routed experts, whose ~6k tokens each per step make its once-per-step cost outgrow its
        # gain). Placement: research/10x/2026-10-05/impl-multipliers-pc.md §1.9.
        if c.mult or c.pc:
            pcs = {MLP: ("gate", "up", "down"), Lift: ("gate", "up", "down"), Attention: ("o",), LinearAttention: ("o",)}
            for parent in list(self.modules()):
                for name, m in list(parent.named_children()):
                    pc = c.pc and name in pcs.get(type(parent), ())
                    if isinstance(m, (Linear, Embedding)) and (c.mult or pc):
                        m.mult = Mult("weight", m.weight.shape, c.mult, pc)
                if c.mult and isinstance(parent, MoE):
                    parent.mult_gu = Mult("w_gu", parent.w_gu.shape, True, False)
                    parent.mult_down = Mult("w_down", parent.w_down.shape, True, False)
                if c.mult and isinstance(parent, Pointer):
                    parent.mult = Mult("qk", parent.qk.shape, True, False)
        # the modules whose matmuls read Mult.eff (no cache of their own); to_fp8 takes its layers out
        self.eff_layers = [m for m in self.modules() if isinstance(m, (Linear, Embedding, Pointer)) and m.mult is not None]
        assert not c.graft or c.engram_rows, "Memory Grafting swaps the source of Engram's keys and values: set engram_rows"
        if c.graft:  # each grafted layer reads its own donor layer, in order: the first the shallower one
            for j, b in enumerate(b for b in self.blocks if b.engram is not None):
                b.engram.donor = j
            self.graft_dir = GRAFT_DIR  # the tables Model.graft_lookup reads; train.py points it at its own

    def forward(self, idx, seq, targets=None):
        """Loss if targets are given, else next-token logits (Model.predict). idx [N] tokens, or [N, s] bags of tokens
        (token superposition: each position's input is the mean embedding of its bag's tokens, -1 marking an empty
        slot). targets [N] or [N, s], or a dict: K1's label slots "ids" [N, S] with "weights" [N, S] (soft_targets),
        optional "rows" [N] (row weights), "gamma" and "gamma_norm" (MiLe entropy weighting, normalized by its mean),
        "candidates" (sampled softmax), "fp8" (the head in FP8) and "mixture" (False: CPLM's mixture off, as for
        bags), and "y" [N], the plain next tokens (SimReg's labels; CPLM's pointer targets)."""
        h = self.trunk(idx, seq)
        if targets is None:
            return self.predict(h, idx, seq)
        t = targets if isinstance(targets, dict) else {"ids": targets, "y": targets}
        opts = dict(weights=t.get("weights"), row_weights=t.get("rows"), gamma=t.get("gamma", 0.0) if self.training else 0.0,
                    candidates=t.get("candidates"), gamma_norm=t.get("gamma_norm", False))
        if self.pointer is not None:  # CPLM: <copy> stays out of the softmax; slot 0 by the mixture unless it is off
            opts["copy"] = COPY
            if t.get("mixture", True) and t["y"].dim() == 1:
                opts["p_copy"], opts["a_sink"] = self.pointer(h, idx, t["y"], seq)
        if not h.is_cuda:
            loss = softcap_ce_reference(h, self.head.weight, t["ids"], self.c.softcap, **opts)
        else:  # fused LM head + loss: never materializes the [N, vocab] logits
            fp8 = t.get("fp8", False)
            loss = linear_softcap_ce(h.to(torch.bfloat16), self.head.weight, t["ids"], self.c.softcap, accumulate=True,
                                     fp8=fp8, fp8_weight=self._head8() if fp8 else None, **opts)
        targets = t["y"]
        if self.nitp is not None and self.training:
            z, self._nitp_target = self._nitp_target.float(), None
            cos = F.cosine_similarity(self.nitp(h[:-1]).float(), z[1:], dim=-1)
            same = seq.pos[1:] != 0  # the next position continues this document
            loss = loss + self.c.nitp * ((1 - cos) * same).sum() / same.sum().clamp(min=1)
        if self.c.simreg and self.training and targets.dim() == 1:  # not during bags: their targets are sets
            loss = loss + self.c.simreg * simreg(h, targets)
        return loss

    @torch.no_grad()
    def merge(self):
        """For inference (generate.load, eval/core.load): each W_eff written into its W and the Mults dropped, so the model
        is a plain one with the same outputs, whose weights the Mac's Metal kernels read as stored. Returns the model."""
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
        """The head's e4m3 weight for K1's FP8 path, quantized once per optimizer step (as kernels/fp8.Linear.sync)."""
        w = self.head.weight
        key = (fp8._steps[0], w._version, w.data_ptr())
        if getattr(self, "_head8_key", None) != key:
            self._head8_w, self._head8_key = fp8._quantize_weight(w.detach()), key
        return self._head8_w

    @torch.no_grad()
    def step(self, idx, cache):
        """Logits for the tokens `idx` appended to the sequence in `cache` (a whole prompt at once, or one token while
        decoding); updates the cache."""
        n = idx.shape[0]
        cu = torch.tensor([0, n], device=idx.device)
        seq = Seq(cu.int(), cu, torch.arange(cache.pos, cache.pos + n, device=idx.device), cache.pos + n)
        h = self.trunk(idx, seq, cache)
        logits = self.predict(h, idx, seq, cache)
        cache.pos += n
        if self.lift is not None:
            self._carry(cache, h[-1:], logits[-1:])
        return logits

    def decode(self, idx, pos, cache):
        """Logits for one token (idx, pos: [1] tensors) with every shape fixed, for torch.compile. The caller advances
        cache.pos."""
        cu = torch.tensor([0, 1], device=idx.device)
        seq = Seq(cu.int(), cu, pos, cache.slots)
        h = self.trunk(idx, seq, cache)
        logits = self.predict(h, idx, seq, cache)
        if self.lift is not None:
            self._carry(cache, h, logits)
        return logits

    def chunk(self, idx, pos, n, cache, lift=None):
        """Logits after a prompt chunk of c tokens (one of Cache.CHUNKS) whose first n (a [1] tensor) are real and the rest pads (any
        token): pads leave the state as it was. Fixed shapes, for torch.compile. The caller advances cache.pos by n.
        lift: LIFT's predictions for the chunk's rows (a prompt's first pass, Model.refine), each read by the row after
        it; the first row reads cache.lift."""
        c = idx.shape[0]
        cu = torch.tensor([0, c], device=idx.device)
        seq = Seq(cu.int(), cu, pos, cache.slots, valid=torch.arange(c, device=idx.device) < n, lift=lift)
        h = self.trunk(idx, seq, cache)
        logits = self.predict(h, idx, seq, cache, rows=n - 1)
        if self.lift is not None:
            self._carry(cache, h.index_select(0, n - 1), logits)
        return logits

    def _carry(self, cache, h, out):
        """LIFT: the state the next token reads (Cache.lift), from a cached step's last row: its final state h [1, d]
        and output out [1, V] (predict(): the head's logits, or CPLM's mixture, whose head logits are taken again). In
        place once it exists, so compiled steps keep reading the same tensors."""
        state = self.lift_state(out if self.pointer is None else self.logits(h))
        if cache.lift is None:
            cache.lift = state
        else:
            for a, b in zip(cache.lift, state):
                a.copy_(b)

    def lift_state(self, logits):
        """LIFT's state from the model's own head logits [rows, V] (capped, before CPLM's mixture): its Lift.TOP
        likeliest next tokens, their probabilities renormalized over them, (ids, weights) [rows, TOP], the form of the
        teacher's samples it trained on; deterministic, so scores are reproducible. With CPLM, <copy> is no token: the
        LM distribution over the real vocabulary."""
        if self.pointer is not None:
            logits = logits.clone()
            logits[..., COPY] = float("-inf")
        top = logits.topk(Lift.TOP, dim=-1)
        return top.indices, top.values.softmax(-1)

    def lift_top(self, h):
        """lift_state(logits(h)) for final states h [rows, d]. On a Mac's fast path without the [rows, V] fp32 logits
        or a sort of each row (torch.topk on MPS: 5 ms per 256 rows of 65,536): a Metal kernel takes each row's 16
        largest bf16 head outputs, an order the softcap keeps; only those are capped, by the same ops, and topk orders
        them as it orders the whole row (largest first, ties to the lower index). Bit for bit (tests/test_metal.py)."""
        if not fast_mps(h):
            return self.lift_state(self.logits(h))
        raw = self.head(h)
        ids = metal.row_top16(raw, COPY if self.pointer is not None else raw.shape[1]).sort(1).values  # index order
        top = (self.c.softcap * torch.tanh(raw.gather(1, ids).float() / self.c.softcap)).topk(Lift.TOP, dim=-1)
        return ids.gather(1, top.indices), top.values.softmax(-1)

    @torch.no_grad()
    def refine(self, idx, seq, rows=1024):
        """LIFT's scoring and prompt prefill, the paper's R = 1 refinement: a first pass without states (each segment's
        first position reads `first`, the rest `blank`) gives each row's prediction (lift_top: lift_state of the head's
        logits), which the next pass over seq reads: sets seq.lift. The head runs `rows` rows at a time: on the Mac's
        fast path a [rows, V] bf16 tensor (128 MB); MPS's head matmul gives the same bits at any row count, 1.4x faster
        per row at 1024 than at 256. A cached prompt holds
        both passes' states: Seq.prefix the second's, and under "lift" the first's ("prefix") and its last row's
        prediction ("last"), which capturing one (Seq.capture) records."""
        prefix, capture = seq.prefix, seq.capture
        seq.lift = None
        if prefix is not None:
            seq.prefix = prefix["lift"]["prefix"]
        if capture is not None:
            seq.capture = {"n": capture["n"]}
        h = self.trunk(idx, seq)
        seq.lift = tuple(torch.cat(t) for t in zip(*(self.lift_top(h[a:a + rows]) for a in range(0, len(h), rows))))
        if capture is not None:
            n = seq.capture.pop("n")
            capture["lift"] = dict(prefix=seq.capture, last=tuple(t[n - 1:n] for t in seq.lift))
        seq.prefix, seq.capture = prefix, capture

    def logits(self, h):
        """Softcapped logits for final hidden states (any subset of rows, so evaluation can go in chunks)."""
        logits = self.head(h).float()
        return self.c.softcap * torch.tanh(logits / self.c.softcap)

    def predict(self, h, idx, seq, cache=None, rows=None):
        """Next-token logits for the rows of h (all, or `rows`, a LongTensor): the head's softcapped logits, or with
        CPLM the copy-pointer mixture's log-probabilities (Model.mixture), which softmax as logits do. idx, seq: the
        pass's tokens and Seq; cache: decoding's (Model.step)."""
        if self.pointer is None:
            return self.logits(h if rows is None else h.index_select(0, rows))
        mix, rows = self.mixture(h, idx, seq, cache), torch.arange(len(h), device=h.device) if rows is None else rows
        return torch.cat([mix(self.logits(h[r]), r) for r in rows.split(256)])  # a few [256, V] tensors at a time

    def mixture(self, h, idx, seq, cache=None):
        """CPLM: f(logits, rows) -> the mixture's log-probabilities for rows (a LongTensor into h) given their capped
        logits [R, V] (Pointer.log_mix), for a pass over tokens idx with final states h. Each row's pointer reads the
        earlier positions of its document: in a pack, its own segment's earlier rows, all of its parent's (Seq.parent)
        and a cached prompt's (Seq.prefix, whose keys trunk captured); decoding, the earlier positions held in
        cache.copy, where this call files the pass's keys and tokens by position."""
        q, k = self.pointer.project(h)
        if cache is not None:
            c = cache.copy
            if "k" not in c:
                c["k"], c["tok"] = k.new_zeros(cache.slots, k.shape[1]), idx.new_zeros(cache.slots)
                c["pos"] = torch.arange(cache.slots, device=idx.device)
            c["k"].index_copy_(0, seq.pos, k)
            c["tok"].index_copy_(0, seq.pos, idx)
            keys, tok = c["k"], c["tok"]
            valid = lambda rows: c["pos"][None, :] < seq.pos[rows][:, None]  # noqa: E731
        else:
            keys, tok, n = k, idx, len(idx)
            if seq.prefix is not None:  # a cached prompt's keys and tokens, before every document
                keys, tok = (torch.cat([a, b]) for a, b in zip(seq.prefix[self.pointer], (k, idx)))
            _, length, parent = _segments(seq)
            seg = torch.repeat_interleave(torch.arange(len(length)), length).to(idx.device)  # each row's segment
            up, at, P = parent.to(idx.device), torch.arange(n, device=idx.device), len(tok) - n

            def valid(rows):
                s = seg[rows][:, None]
                own = ((seg[None, :] == s) & (at[None, :] < rows[:, None])) | (seg[None, :] == up[s])
                return torch.cat([own.new_ones(len(rows), P), own], 1)
        return lambda logits, rows: self.pointer.log_mix(logits, q[rows], keys, tok, valid(rows))

    def trunk(self, idx, seq, cache=None):
        """Final hidden states, after the last norm and before the LM head. cache: see Model.step."""
        if not torch.compiler.is_compiling():  # eager, before the compiled blocks: refresh bf16 expert weights after an
            for m in self.moes:  # optimizer step. (A compiled decoding step skips it: the eager prompt pass synced them.)
                m.sync(torch.is_grad_enabled())
            for m in self.fp8_layers:  # and the FP8 layers' e4m3 weights
                m.sync()
            for m in self.eff_layers:  # and the other layers' W_eff (learnable multipliers, PC)
                m.mult.sync(getattr(m, m.mult.of))
            for m in self.momes:  # training on CUDA: zeroed table gradients for K8 to add into (_TableRead)
                if torch.is_grad_enabled() and m.table.requires_grad and m.table.grad is None and m.table.is_cuda:
                    m.table.grad = torch.zeros_like(m.table)
            if seq.chunks is None and idx.is_cuda and cache is None and self.c.attn_every > 1:  # FLA's linear layers
                from fla.ops.utils.index import prepare_chunk_indices
                seq.chunks = prepare_chunk_indices(seq.cu64, 64, cu_seqlens_cpu=seq.cu_cpu)  # the loader's, if it cached one
                torch._dynamo.maybe_mark_dynamic(seq.chunks, 0)  # the chunk count changes every pack
        if idx.dim() == 2:  # bags of tokens: the mean of each bag's embeddings
            m = (idx >= 0).unsqueeze(-1)
            x = (self.embed(idx.clamp(min=0)) * m).sum(1) / m.sum(1).clamp(min=1)
        else:
            x = self.embed(idx)
        if self.anchors is not None:  # ExoFormer: from the raw embedding, once for every full-attention layer
            seq.anchors = self.anchors(x)
        if self.bigram is not None:  # into the embedding source, not before every block
            x = x + self.bigram(idx, seq, None if cache is None else cache.bigram)
        if self.c.graft and seq.graft is None and idx.dim() == 1:  # no loader looked it up: scoring, decoding, validation
            seq.graft = self.graft_lookup(idx, seq, None if cache is None else cache.graft)
        if self.lift is not None and idx.dim() == 1:  # LIFT's state input (off for bags of tokens)
            E = self.embed.weight if self.embed.mult is None else _Eff.apply(self.embed.weight, self.embed.mult.eff)
            e = self.lift.states(seq, E, self.training, None if cache is None else cache.lift)  # E as the blocks read it
            x = self.lift(x, e)
        nitp = self.nitp is not None and self.training
        ck = self.c.recompute and self.training and torch.is_grad_enabled()
        run = (lambda b, *a: torch.utils.checkpoint.checkpoint(b, *a, use_reentrant=False)) if ck else (lambda b, *a: b(*a))
        if self.c.residual == "prenorm":
            for i, b in enumerate(self.blocks):
                x = run(b, x, seq, idx, *(() if cache is None else (None, cache.blocks[i])))
                if nitp and i + 1 == self.nitp_at:
                    self._nitp_target = x.detach()
            h = self.norm(x)
        elif self.c.residual == "dar":  # Full DAR: sources = [the embedding as a stream pair, each layer's output pair...]
            dt = torch.bfloat16 if self.c.attnres_bf16 else x.dtype  # one cast per source, not per use
            dev = x.device.type  # the reads' outputs in the blocks' dtype: bf16 under autocast
            act = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else x.dtype
            qs = self.queries()
            # Without gradients off CUDA (scoring and decoding on a Mac), the sources stack in one buffer as they
            # complete, which the Metal kernels read as one tensor; a compiled decoding step's fused history pass over
            # 13 separate tensors needs more than Metal's 31 buffers. Elsewhere `add` is the list append it always was.
            buf = (x.new_empty(len(self.blocks) + 1, x.shape[0], 2, x.shape[1], dtype=dt)
                   if not x.is_cuda and not torch.is_grad_enabled() else None)

            def add(sources, x):
                if buf is None:
                    return sources + [x]
                buf[len(sources)] = x
                return buf[:len(sources) + 1]

            sources = add([], x.to(dt)[:, None].expand(-1, 2, -1))
            for i, b in enumerate(self.blocks):
                d = self._blocks[i].dar1  # both queries' pass over the sources and the mixer's read, between the blocks
                x, beta, o, lse, sources = dar_layer(sources, qs[i], d.w, d.bias, d.scale, act)
                x = run(b, x, seq, idx, (beta, o, lse, qs[i][1], dt), *(() if cache is None else (cache.blocks[i],)))
                if nitp and i + 1 == self.nitp_at:  # the residual stream so far, as AttnRes's: each stream's, averaged
                    self._nitp_target = (sum(t.float() for t in sources) + x.float()).mean(1).detach()
                sources = add(sources, x)
            # The output reads every source, the embedding too, as AttnRes's does. (The released code's reads the layers'
            # outputs alone: with the output projections and LM head zero-initialized, that is exactly zero at init, and so
            # is every gradient, for good.)
            o, lse, _ = dar_attn(sources, qs[-1])
            h = self.tail(o, lse, None, None)
        else:  # Block AttnRes: sources = [embedding, completed block sums...], x = the current block's partial sum.
            # K7 runs here, between the compiled blocks, and hands each call's sources on to the next: then every source
            # has one consumer and its gradient accumulates inside the kernel (kernels/depth_attn.py)
            dt = torch.bfloat16 if self.c.attnres_bf16 else torch.float32  # one cast per source, not per use
            qs = self.queries()
            # A pack scored on a Mac stacks the sources in one buffer as they complete, instead of stacking them anew
            # for every depth attention. Elsewhere `add` is the list append it always was.
            buf = (x.new_empty(1 + (len(self.blocks) - 1) // self.per_block, *x.shape, dtype=dt)
                   if not x.is_cuda and cache is None and not torch.is_grad_enabled() else None)

            def add(sources, x):
                if buf is None:
                    return sources + [x.to(dt)]
                buf[len(sources)] = x
                return buf[:len(sources) + 1]

            sources, x = add([], x), None
            for i, b in enumerate(self.blocks):
                if i > 0 and i % self.per_block == 0:
                    sources, x = add(sources, x), None
                o, lse, sources = depth_attn(sources, qs[i])
                done = (i + 1) % self.per_block == 0 and i + 1 < len(self.blocks) and not nitp  # x becomes a source
                with self._recompute_depth(o, sources, qs[i]):
                    x = run(b, x, seq, idx, (o, lse, qs[i], dt if done else None),
                            *(() if cache is None else (cache.blocks[i],)))
                if nitp and i + 1 == self.nitp_at:  # the residual stream so far: embedding plus every layer's output
                    self._nitp_target = (sum(t.float() for t in sources) + x.float()).detach()
            o, lse, _ = depth_attn(sources, qs[-1])
            h = self.tail(o, lse, x, qs[-1][0])
        if seq.capture is not None and self.pointer is not None:  # a cached prompt: its pointer keys and tokens
            seq.capture[self.pointer] = (self.pointer.project(h)[1][:seq.capture["n"]], idx[:seq.capture["n"]])
        return h

    @torch.compiler.disable  # host work: a compiled decoding step runs it between its graphs
    def graft_lookup(self, idx, seq, cache=None):
        """Seq.graft where no loader made it: each position's tokens 1-3 back along its document (in a pack, by position;
        in an evaluation pack, into the segment it continues and a cached prompt's last tokens, tree_taps; decoding, the
        sequence's last tokens, kept in cache), the loader's longest match (chrysalis/data.suffix_rows) and the matched
        rows' donor states, from the tables at self.graft_dir in host memory."""
        import numpy as np

        from chrysalis.data import load_graft, suffix_rows

        hashes, rows, table = load_graft(self.graft_dir)
        x = idx.cpu().numpy()
        if cache is not None:  # the sequence's last 3 tokens (-1 before its start), then the new ones
            xs = np.concatenate([cache.get("tok", np.full(3, -1)), x])
            real = len(x) if seq.valid is None else int(seq.valid.sum())
            cache["tok"] = xs[real:real + 3]  # up to the last real token: a padded chunk's pads leave no trace
            ago = [xs[3 - j:3 - j + len(x)] for j in range(4)]
        elif seq.parent is not None or seq.prefix is not None:
            pre = seq.prefix[self] if seq.prefix is not None else None
            tx = np.concatenate([x, [-1]] + ([pre] if pre is not None else []))
            ago = [x] + list(tx[tree_taps(seq, (1, 2, 3), 0 if pre is None else 3).numpy()])
        else:
            pos = seq.pos.cpu().numpy()
            ago = [np.where(pos >= j, np.roll(x, j), -1) for j in range(4)]
        if seq.capture is not None:  # a cached prompt: its last 3 tokens
            seq.capture[self] = np.concatenate([np.full(3, -1), x[:seq.capture["n"]]])[-3:]
        hit = suffix_rows(ago, hashes, rows)
        states = torch.from_numpy(table[hit.clip(min=0)]).view(torch.bfloat16)
        return states.to(idx.device), torch.from_numpy(hit >= 0).to(idx.device)

    def _recompute_depth(self, o, sources, q):
        """recompute_depth (training on CUDA): what the block saves for backward, minus its depth-attention outputs o,
        which backward gets back by re-running K7 on the same sources and query (bit for bit: each row is one program's
        sequential sum). 2 x [N, d] fp32 per block less, for one more K7 forward in backward. Otherwise a no-op."""
        if not (self.c.recompute_depth and self.training and torch.is_grad_enabled() and o[0].is_cuda):
            return contextlib.nullcontext()
        from kernels.depth_attn import recompute_outputs
        from torch._subclasses.fake_tensor import is_fake

        views = [(t.data_ptr(), t.shape, t.stride()) for t in o]  # not o itself: it must be free to go
        keep, again = (list(sources), q), {}

        def pack(t):
            try:  # tensors being traced (fake, functional) have no storage: kept as they are
                key = None if is_fake(t) or not t.is_cuda else (t.data_ptr(), t.shape, t.stride())
            except RuntimeError:
                key = None
            return views.index(key) if key in views else t

        def unpack(t):
            if isinstance(t, int):
                if "o" not in again:
                    again["o"] = recompute_outputs(*keep)
                return again["o"][t]
            return t

        return torch.autograd.graph.saved_tensors_hooks(pack, unpack)

    def queries(self):
        """Every pseudo-query: per block AttnRes's [2, D] (scaled by its norm gain) or DAR's [2, 2, D], then the final
        one, [1, D] or [1, 2, D]. Compiled by compile_blocks into one small kernel each way, instead of a few per block."""
        last = self.final_dar if self.final_res is None else self.final_res.q()
        return [b.queries() for b in self._blocks] + [last[None]]

    def tail(self, o, lse, x, q):
        """The final AttnRes (its attention over the block sums is o, lse; x the last block's) and the last norm; DAR's
        attention over every layer's output pair, its two streams summed. Compiled by compile_blocks."""
        if self.c.residual == "dar":
            return self.norm(o[0].sum(1))
        return self.norm(merge(o[0], lse[0], x, q))


def soft_targets(y, kd_ids=None, kd_cnt=None, alpha=0.0, prefix=None, lam=0.0, hard=1.0):
    """K1's weighted labels for one batch (kernels/linear_ce.py): slot 0 the next token y at weight 1 - alpha; then the
    teacher's sampled next tokens (kd_ids [N, S], counts kd_cnt [N, S]; arXiv 2503.16870's random-sampling KD) at alpha
    times their share of the samples, so the row's loss is (1 - alpha) CE + alpha * the teacher's cross-entropy; a
    position without samples keeps weight 1 on y. Then prefix[y], the token spelling y's longest byte-prefix
    (modded-nanogpt record #88), at weight lam. Returns (ids [N, slots], weights [N, slots], row weights [N] or None):
    hard > 1 multiplies the positions where the teacher is least sure (below the batch median of its top share) by it
    relative to the rest, the mean kept at 1 (Anshumann et al., LR ratio 2.0 on hard tokens)."""
    ids, w, rows = [y[:, None]], [torch.ones_like(y, dtype=torch.float32)[:, None]], None
    if kd_ids is not None and alpha > 0:
        total = kd_cnt.sum(1, keepdim=True)
        has = total > 0
        w[0] = torch.where(has, 1 - alpha, 1.0)
        ids.append(torch.where(kd_cnt > 0, kd_ids, -1))
        w.append(alpha * kd_cnt / total.clamp(min=1))
        if hard != 1:  # the median over positions with a target and samples, without a host sync (NaN elsewhere)
            conf = (kd_cnt.max(1).values / total[:, 0].clamp(min=1)).masked_fill(~has[:, 0] | (y < 0), float("nan"))
            rows = torch.where(conf < conf.nanmedian(), 2 * hard / (1 + hard), 2 / (1 + hard))
    if prefix is not None and lam > 0:
        ids.append(torch.where(y >= 0, prefix[y.clamp(min=0)], -1)[:, None])
        w.append(torch.full_like(w[0], lam))
    ids, w = torch.cat(ids, 1), torch.cat(w, 1)
    ids = torch.where(y[:, None] >= 0, ids, -1)  # a dropped target drops its whole row
    return ids, torch.where(ids >= 0, w, 0.0), rows


def simreg(h, targets, tau=0.01, chunk=1024):
    """SimReg (arXiv 2605.08809, Eq. 3 and §3): within each chunk of `chunk` positions, every final hidden state is
    pulled toward the states that predict the same next token (itself included, so the set is never empty) and pushed
    from the rest: softplus(log sum_neg phi - log sum_pos phi), phi = exp(cos / tau), averaged over positions with a
    target. A 65k-way softmax trained on long-tailed labels leaves same-label states scattered; this widens the
    margins. Chunks of 1024 cost ~0.5% of a step's FLOPs; positions with target -1 take no part."""
    n, d = h.shape
    pad = -n % chunk
    hn = F.pad(F.normalize(h.float(), dim=-1), (0, 0, 0, pad)).view(-1, chunk, d)
    y = F.pad(targets, (0, pad), value=-1).view(-1, chunk)
    s = hn @ hn.transpose(1, 2) / tau  # [chunks, chunk, chunk], within +-1/tau
    valid = (y >= 0)[:, :, None] & (y >= 0)[:, None, :]
    pos = (y[:, :, None] == y[:, None, :]) & valid
    # masked entries get a finite floor, not -inf: an empty set (a padding row; no other label in the chunk) then gives
    # a finite log-sum-exp whose softplus is ~0, where -inf would put NaN into the backward even at zero weight
    lse_pos = s.masked_fill(~pos, -1e4).logsumexp(-1)
    lse_neg = s.masked_fill(pos | ~valid, -1e4).logsumexp(-1)
    rows = y >= 0
    return (F.softplus(lse_neg - lse_pos) * rows).sum() / rows.sum().clamp(min=1)


def matmul_params(model, blocks_only=False):
    """Parameters that cost FLOPs per token: no embedding or Engram lookups, and routed experts count only for the
    top-k share that each token actually runs. blocks_only drops the LM head (the ladder's non-embedding count)."""
    total, merged = 0, mult_ids(model)  # multipliers merge into their matrices
    for n, p in model.named_parameters():
        if (n.startswith("embed") or n.endswith(("engram.table", "mome.table", "bigram.table"))
                or (blocks_only and not n.startswith("blocks")) or id(p) in merged):
            continue
        share = (model.c.moe_topk / model.c.moe_experts if n.split(".")[-1] in ("w_gu", "w_down")
                 else model.c.kv_heads if ".kha." in n else 1)  # KHA's matrices run once per KV head
        total += p.numel() * share
    return int(total)


def flops_per_token(model, seq_len):
    """6 x matmul params, plus causal attention in the full-attention layers (fwd + bwd)."""
    c = model.c
    n_full = sum(isinstance(b.mix, Attention) for b in model.blocks)
    return 6 * matmul_params(model) + 6 * n_full * c.heads * c.head_dim * seq_len


# Width growth (train.py --grow-width; SPARKLING, arXiv 2602.02472, §3-4): at the depth growth the hidden width d and
# every inner width that follows it (the FFN and expert widths, GatedNorm's rank, LIFT's hidden layer, Engram's table
# slots) double; the heads stay. A doubled axis is widened block by block: the blocks it holds end to end (SwiGLU
# experts' gate and up rows, LIFT's [h; e] input, DAR's stream pair, Engram's hash tables; else one) each get a copy
# right after them, so every split and concatenation still lines up, and the residual stream becomes [x, x]. A matrix
# summed against a widened input (fan-in) is halved with its copy: both sides copied, SPARKLING's RMS-preserving scale
# 1 / sqrt(1 + 3c) (Eq. 16) at c = 1. That keeps every activation's RMS, and here the whole function.
WIDEN_ROWS = ("embed.weight", "bigram.table", "engram.table", "canon.w", "engram.conv")  # d-wide rows, not sums over d


def width_axes(name, old, new, c):
    """[(axis, blocks, fan_in)] for the axes of state tensor `name` (as in state_dict) that width growth doubles from
    shape old to new. A Mult's vectors follow their matrix's axes (r and u its rows, c and v its columns), never
    fan-in."""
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
            fan_in = (name.endswith((".query", ".keep_w")) if len(new) == 1  # AttnRes's queries, DAR's keep map
                      else at == -1 and not name.endswith(WIDEN_ROWS))  # DAR's maps read the pair
        tables = len(c.engram_orders) * c.engram_heads  # Engram's e: each hash table's slot, end to end
        blocks = (2 if at == -2 and mat.endswith("w_gu") and c.act != "polynorm"
                  else 2 if at == -1 and mat.endswith(("lift.gate.weight", "lift.up.weight"))
                  else tables if at == -1 and mat.endswith(("engram.wk.weight", "engram.wv.weight"))
                  else 2 if at == -1 and mat.endswith((".dar1.w", ".dar2.w", ".keep_w")) else 1)
        out.append((a, blocks, fan_in))
    return out


def widen(name, t, shape, c, fresh=False):
    """Width growth's map for state tensor `name` (as in state_dict): t, the narrow model's, at the grown model's
    `shape`. Weights: each block of a widened axis followed by its copy, both halved on a fan-in axis; PC's
    power-iteration vectors (Mult u, v) times 1/sqrt(2), which keeps them unit vectors and PC(W') the widened PC(W);
    Engram's key gain times 1/sqrt(2), so that its gate's d^-1/2 keeps alpha. fresh (optimizer state): zeros after each
    block instead, SPARKLING's S' = [S, 0] (§4.2): the copies start without moments, which breaks their symmetry with
    the originals (orthogonalization alone can't)."""
    axes = width_axes(name, t.shape, shape, c)
    for a, b, fan_in in axes:
        s = list(t.shape)
        h = t.reshape(s[:a] + [b, 1, s[a] // b] + s[a + 1:])
        h = h / 2 if fan_in and not fresh else h
        t = torch.cat([h, torch.zeros_like(h) if fresh else h], a + 1).reshape(s[:a] + [2 * s[a]] + s[a + 1:])
    if axes and not fresh and re.search(r"\.mult\.[uv]$", name):
        t = t * 2**-0.5
    if axes and not fresh and name.endswith("engram.kn.w"):  # zero-centred: the gain is 1 + w
        t = (1 + t) * 2**-0.5 - 1
    return t


def widen_state(state, name, old, new, c):
    """An optimizer's state for parameter `name`, from the narrow model's (shape old) to the grown model's (shape new):
    tensors of the parameter's shape widened as moments (zero for the copies), the rest (step counts, per-row moments)
    copied."""
    return {k: (widen(name, v, new, c, fresh=True) if v.shape == old != new else v.clone()) if torch.is_tensor(v) else v
            for k, v in state.items()}


def widened_views(t, axes):
    """The entries width growth added to t (a grown tensor, or its update or optimizer state), as disjoint views: for
    each widened axis (axis, blocks), the copies' half of each block, the widened axes before it at their originals'."""
    shape, at = [], {}
    for i, n in enumerate(t.shape):
        b = dict(axes).get(i)
        at[i] = len(shape) + (b is not None and b > 1)  # where the axis's [original, copy] pair sits in the view
        shape += [n] if b is None else [2, n // 2] if b == 1 else [b, 2, n // (2 * b)]
    v, out = t.view(shape), []
    for a, _ in axes:
        idx = [slice(None)] * len(shape)
        for i, _ in axes:
            if i <= a:
                idx[at[i]] = int(i == a)
        out.append(v[tuple(idx)])
    return out


# Smallest weight (in x out) that runs in FP8: below 512x1024 the scaling work costs more than the faster matmul saves
# (measured at 512 wide: best for both Chrysalis and the plain transformer).
FP8_MIN_ELEMS = 512 * 1024


def to_fp8(model):
    """Run the big hidden-layer GEMMs in FP8 (kernels/fp8.py: torchao's tensorwise recipe, 2.0-2.9x BF16 on the 5090,
    the weights quantized once per optimizer step).

    Call after building the optimizers: the swapped modules keep the same weight Parameters, which is checked.
    The LM head is excluded (K1 handles it), so are low-rank gates narrower than 256, and NITP's head: its input is the
    final states but the last row, a row count _scaled_mm refuses (it needs multiples of 16).
    """
    before = [p for p in model.parameters()]
    for parent in list(model.modules()):
        for name, m in list(parent.named_children()):
            if (type(m) in (nn.Linear, Linear, Proj) and m is not model.head and name != "router" and m.bias is None
                    and parent is not model.nitp
                    and min(m.in_features, m.out_features) >= 256 and m.in_features * m.out_features >= FP8_MIN_ELEMS
                    and m.in_features % 16 == 0 and m.out_features % 16 == 0):
                setattr(parent, name, fp8.Linear.from_linear(m))
    model.fp8_layers = [m for m in model.modules() if isinstance(m, fp8.Linear)]
    model.eff_layers = [m for m in model.modules() if isinstance(m, (Linear, Embedding, Pointer)) and m.mult is not None]
    after = {id(p) for p in model.parameters()}
    assert all(id(p) in after for p in before), "FP8 conversion replaced parameters; optimizers would go stale"
    mx = torch.cuda.get_device_capability()[0] >= 10  # block-scaled MMA (MXFP8): Blackwell, sm_100 and sm_120
    for m in model.modules():  # expert matmuls in FP8 where they pay: on Blackwell MXFP8 from 768 wide (0.91x the bf16
        # MoE layer, 0.85-0.89x at 1024; at 512, 1.0x: tests/test_kernels.bench_moe_fp8); on Hopper, which has no
        # block-scaled MMA, tensorwise from 1024 (results/2026-09-30_moe_fp8)
        if isinstance(m, MoE) and m.fp8_ok and m.w_gu.shape[2] >= (768 if mx else 1024):
            m.use_fp8(mx=mx)
    return model


def tune_gemms(path=None, per_solution_ms=10):
    """cuBLAS/cuBLASLt GEMM algorithms tuned per shape on first use (PyTorch TunableOp), keeping only algorithms whose
    output matches the default's (a numerical check at tolerance 1e-30, the smallest TunableOp takes: bitwise for any
    output above 1e-30), so the numbers stay the same and only kernels change. Rung B: -1.9 ms per micro-batch
    (GatedNorm's rank-96 GEMMs 1.5-1.8x) and -47 ms per optimizer step (Newton-Schulz). Tuning a new shape holds
    copies of its output, so the LM head's GEMMs (K1) are left untuned: 2-8 GB at the activation peak whenever a head
    shape first appeared (a sampled-softmax count, the FP8 head), for picks no faster there; the rest hold ~0.2 GB.
    The check is only as good as the operands it runs on: a GEMM over a zero-initialized weight (the LM head, output
    projections) outputs zeros under every algorithm, so a fresh model must take one optimizer step first (train.py),
    or split-K kernels that sum in another order pass (the 2026-10-05 smoke run cached one for the LM head's gradient).
    path: the results file, kept for the run so a resume reuses its choices from its first step (train.py loads it
    before that step: bitwise as the run went on); default a fresh file for this process."""
    import tempfile

    tun = torch.cuda.tunable
    if path is None:
        fd, path = tempfile.mkstemp(prefix="chrysalis_tunableop_", suffix=".csv")  # never another process's choices
        os.close(fd)
        os.remove(path)
    tun.set_filename(path)
    if os.path.exists(path):  # a resumed run's choices, as they were
        tun.read_file(path)
    tun.set_numerical_check_tolerances(True, 1e-30, 1e-30)
    tun.set_max_tuning_duration(per_solution_ms)
    tun.set_rotating_buffer_size(0)
    tun.enable(True)
    tun.tuning_enable(True)


def compile_blocks(model, tune=True, graphs=False):
    """torch.compile each block: fuses norms, gates, clamps and FP8 casts; FLA/varlen ops stay as calls.

    Blocks differ (linear vs full attention, MoE vs dense, Engram or not), so Dynamo compiles one variant per
    layout. Its default limit of 8 recompiles silently dropped the remaining blocks to eager at 16+ layers (2.7x
    slower at rung C), so the limit is raised to cover them all. With AttnRes or DAR, the queries and the tail (final
    merge and norm), which run between the blocks, are compiled too, as are ExoFormer's anchors. tune: also
    tune_gemms() (unless CHRYSALIS_TUNE_GEMMS=0); train.py tunes itself, after its first optimizer step. graphs
    (train.py): every compiled part runs as CUDA graphs (mode="reduce-overhead", Inductor's CUDA Graph Trees), two
    thirds of a micro-batch's ~3,800 kernel launches in ~100 graph launches: the host's work per micro-batch halves.
    The same kernels, so the same bits; the input shapes stay few (chrysalis/data.padded), and train.py keeps every
    gradient a graph outputs from outliving its next replay (chrysalis/optim.SmallGrads).
    """
    import torch._dynamo.config as dc

    for name in ("recompile_limit", "cache_size_limit"):
        if hasattr(dc, name):
            setattr(dc, name, max(getattr(dc, name), 4 * len(model.blocks) + 16))
    for name in ("accumulated_recompile_limit", "accumulated_cache_size_limit"):
        if hasattr(dc, name):
            setattr(dc, name, max(getattr(dc, name), 1024))
    if tune and torch.cuda.is_available() and os.environ.get("CHRYSALIS_TUNE_GEMMS", "1") == "1":
        tune_gemms()
    mode = "reduce-overhead" if graphs else None
    for i, b in enumerate(model.blocks):
        model.blocks[i] = torch.compile(b, mode=mode)
    if model.c.residual != "prenorm":
        model.queries, model.tail = torch.compile(model.queries, mode=mode), torch.compile(model.tail, mode=mode)
    if model.lift is not None:  # its fusion layer; the state input it reads stays eager
        model.lift = torch.compile(model.lift, mode=mode)
    if model.anchors is not None:  # ExoFormer's anchors, between the embedding and the blocks: projection, norm, gains
        model.anchors = torch.compile(model.anchors, mode=mode)
    return model
