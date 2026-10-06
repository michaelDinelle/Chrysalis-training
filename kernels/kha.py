"""K10: Knocking-Heads Attention's value MLP (Triton), the math of chrysalis.model.KHA, fused:

    [u | g] = v W_up^T,   h = 2 (v + u) sigmoid(g),   out = h + h W_down^T

for each row v (a token's KV head, 128 wide). Forward: one pass per tile of rows runs both GEMMs and the pointwise math
on chip, reading the rows once and writing them once, plus [u | g] for the backward (16 MiB per layer at rung B).
Backward: one pass per tile rebuilds h from [u | g], runs both input-gradient GEMMs (through W_down, then W_up) and the
pointwise math, and writes v's gradient, plus the two weight GEMMs' row operands ([du | dg], h, v) for cuBLAS to reduce
over every row (split-K, fp32 out): the reduction across tiles is where a single kernel would need ~25M atomic adds or
~100 MB of per-tile partial sums. Recomputing [u | g] instead of saving it would keep W_up's tiles live through the
backward: three 128 x 128 weight tiles then overflow sm_120's 99 KB of shared memory. At rung B (tests/test_kernels.py
bench_kha; per-step minima, the GPU being time-sliced): the op 0.159 -> 0.107 ms forward + backward against Inductor's
version (cuBLAS GEMMs with pointwise kernels between them), a full-attention layer's KHA +0.27 -> +0.22 ms, and 48 ->
16 MiB kept for backward per layer and micro-batch.

Roundings follow the module under autocast: GEMM operands in bf16 (h too), GEMM outputs rounded to bf16, the pointwise
math in fp32. The weights' gradients come out in fp32 (autocast's GEMMs round them to bf16 first). The kernels read the
fp32 parameters and round them to bf16 themselves: casting them first would add two of Inductor's kernels to the
compiled attention block and renumber its others, so blocks with and without KHA would stop sharing those kernels'
compiled code and tuned configs (a norm's block shape orders its sums).
"""
import torch
import triton
import triton.language as tl

from kernels.reference import kha as reference

BLOCK_R, WARPS = 64, 8  # per tile: the fastest of 32-128 rows and 4-16 warps on the 5090 at rung B, both ways


@triton.jit
def _rows(V, rows, cols, KVH, s_vn, s_vh):
    """Addresses of rows of v [N, KVH, D] (a view of the qkv projection: s_vn, s_vh its strides), row = n * KVH + j."""
    return V + (rows // KVH).to(tl.int64)[:, None] * s_vn + (rows % KVH)[:, None] * s_vh + cols[None, :]


@triton.jit
def _kha_fwd_kernel(V, WU, WD, OUT, UG, R, KVH, s_vn, s_vh, SAVE: tl.constexpr, D: tl.constexpr,
                    BLOCK_R: tl.constexpr):
    """out; with SAVE (training), [u | g] in UG [R, 2D] for the backward."""
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = tl.arange(0, D)
    rm = (rows < R)[:, None]
    w = cols[:, None] * D + cols[None, :]  # a weight's [out, in] block
    v = tl.load(_rows(V, rows, cols, KVH, s_vn, s_vh), mask=rm, other=0.0)
    u = tl.dot(v, tl.trans(tl.load(WU + w).to(tl.bfloat16))).to(tl.bfloat16)  # rounded as the module's GEMM output
    g = tl.dot(v, tl.trans(tl.load(WU + D * D + w).to(tl.bfloat16))).to(tl.bfloat16)
    h = 2.0 * (v.to(tl.float32) + u.to(tl.float32)) * tl.sigmoid(g.to(tl.float32))
    d = tl.dot(h.to(tl.bfloat16), tl.trans(tl.load(WD + w).to(tl.bfloat16))).to(tl.bfloat16).to(tl.float32)
    tl.store(OUT + rows[:, None].to(tl.int64) * D + cols[None, :], (h + d).to(tl.bfloat16), mask=rm)
    if SAVE:
        ug = rows[:, None].to(tl.int64) * (2 * D) + cols[None, :]
        tl.store(UG + ug, u, mask=rm)
        tl.store(UG + ug + D, g, mask=rm)


@triton.jit
def _kha_bwd_kernel(V, UG, DOUT, WU, WD, DV, DU, HB, VC, R, KVH, s_vn, s_vh, D: tl.constexpr, BLOCK_R: tl.constexpr):
    """dv; and the weight GEMMs' operands: DU = [du | dg] [R, 2D], HB = bf16(h), VC = v contiguous [R, D]."""
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = tl.arange(0, D)
    rm = (rows < R)[:, None]
    w = cols[:, None] * D + cols[None, :]
    offs = rows[:, None].to(tl.int64) * D + cols[None, :]
    ug = rows[:, None].to(tl.int64) * (2 * D) + cols[None, :]
    v = tl.load(_rows(V, rows, cols, KVH, s_vn, s_vh), mask=rm, other=0.0)
    do = tl.load(DOUT + offs, mask=rm, other=0.0)
    u = tl.load(UG + ug, mask=rm, other=0.0).to(tl.float32)
    g = tl.load(UG + ug + D, mask=rm, other=0.0).to(tl.float32)
    a, s = v.to(tl.float32) + u, tl.sigmoid(g)
    h = 2.0 * a * s
    dh = do.to(tl.float32) + tl.dot(do, tl.load(WD + w).to(tl.bfloat16)).to(tl.bfloat16).to(tl.float32)  # h + h Wd^T
    du = (2.0 * dh * s).to(tl.bfloat16)  # the GEMM's output gradient in bf16, as autocast's backward takes it
    dg = (2.0 * dh * a * s * (1.0 - s)).to(tl.bfloat16)
    wu, wg = tl.load(WU + w).to(tl.bfloat16), tl.load(WU + D * D + w).to(tl.bfloat16)
    dv = du.to(tl.float32) + tl.dot(du, wu) + tl.dot(dg, wg)
    tl.store(DV + offs, dv.to(tl.bfloat16), mask=rm)
    tl.store(DU + ug, du, mask=rm)
    tl.store(DU + ug + D, dg, mask=rm)
    tl.store(HB + offs, h.to(tl.bfloat16), mask=rm)
    tl.store(VC + offs, v, mask=rm)


class _KHA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v, w_up, w_down):
        """v [N, KVH, 128] bf16 (any row strides); w_up [256, 128], w_down [128, 128]: the fp32 parameters."""
        N, KVH, D = v.shape
        wu, wd = w_up.contiguous(), w_down.contiguous()
        R, save = N * KVH, any(ctx.needs_input_grad)
        out = torch.empty(N, KVH, D, device=v.device, dtype=torch.bfloat16)
        ug = torch.empty(R if save else 0, 2 * D, device=v.device, dtype=torch.bfloat16)
        _kha_fwd_kernel[(triton.cdiv(R, BLOCK_R),)](v, wu, wd, out, ug, R, KVH, v.stride(0), v.stride(1), SAVE=save,
                                                    D=D, BLOCK_R=BLOCK_R, num_warps=WARPS)
        ctx.save_for_backward(v, ug, wu, wd)
        return out

    @staticmethod
    def backward(ctx, dout):
        v, ug, wu, wd = ctx.saved_tensors
        N, KVH, D = v.shape
        R = N * KVH
        dout = dout.to(torch.bfloat16).contiguous()
        dv = torch.empty(N, KVH, D, device=v.device, dtype=torch.bfloat16)
        du = torch.empty(R, 2 * D, device=v.device, dtype=torch.bfloat16)
        hb, vc = (torch.empty(R, D, device=v.device, dtype=torch.bfloat16) for _ in range(2))
        _kha_bwd_kernel[(triton.cdiv(R, BLOCK_R),)](v, ug, dout, wu, wd, dv, du, hb, vc, R, KVH, v.stride(0),
                                                    v.stride(1), D=D, BLOCK_R=BLOCK_R, num_warps=WARPS)
        return (dv, torch.mm(du.T, vc, out_dtype=torch.float32),
                torch.mm(dout.view(R, D).T, hb, out_dtype=torch.float32))


def kha(v, w_up, w_down):
    """chrysalis.model.KHA's forward: v [N, KVH, D] -> [N, KVH, D]. K10 for bf16 values on CUDA (training's autocast),
    the PyTorch math elsewhere."""
    if not (v.is_cuda and v.dtype == torch.bfloat16 and v.shape[-1] == 128 and v.stride(-1) == 1):
        return reference(v, w_up, w_down)
    return _KHA.apply(v, w_up, w_down)
