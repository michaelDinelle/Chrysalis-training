"""Quantile Balancing for the MoE router (Kimi K3), as two small Triton kernels per dual step instead of ~8 PyTorch
ops (a top-k, a k-th value, shifts and means). Exact: the k-th value comes from a bitwise binary search over the
float bit patterns, so the result matches torch.kthvalue.

One dual step, with s the router scores [T, E] and b the selection bias:
    alpha_t = (k+1)-th largest of (s_t + b)              per token
    b_j     = -kthvalue_t(s_tj - alpha_t, kth)            per expert, kth = the (1 - k/E) quantile
    b       = b - mean(b)
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _alpha_kernel(S, B, ALPHA, T, s_row, E: tl.constexpr, K1: tl.constexpr, BLOCK_T: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    cols = tl.arange(0, E)
    b = tl.load(B + cols)
    b = b - tl.sum(b, 0) / E  # the previous step's bias, mean-centred
    v = tl.load(S + rows[:, None].to(tl.int64) * s_row + cols[None, :], mask=rows[:, None] < T, other=0.0) + b[None, :]
    for _ in tl.static_range(K1 - 1):  # drop the largest K1 - 1 values (one occurrence at a time, as top-k counts ties)
        top = tl.argmax(v, 1)
        v = tl.where(cols[None, :] == top[:, None], float("-inf"), v)
    tl.store(ALPHA + rows, tl.max(v, 1), mask=rows < T)


@triton.jit
def _kth_kernel(S, ALPHA, B, T, s_row, kth, E: tl.constexpr, BLOCK_T: tl.constexpr):
    j = tl.program_id(0)
    rows = tl.arange(0, BLOCK_T)
    ok = rows < T
    v = tl.load(S + rows.to(tl.int64) * s_row + j, mask=ok, other=0.0) - tl.load(ALPHA + rows, mask=ok, other=0.0)
    bits = v.to(tl.int32, bitcast=True)
    key = tl.where(bits >= 0, bits, bits ^ 0x7FFFFFFF).to(tl.int64)  # int order == float order
    lo = tl.full((), -2147483648, tl.int64)
    hi = tl.full((), 2147483647, tl.int64)
    for _ in range(32):  # smallest key with at least kth keys <= it
        mid = lo + (hi - lo) // 2
        enough = tl.sum(tl.where(ok & (key <= mid), 1, 0), 0) >= kth
        lo = tl.where(enough, lo, mid + 1)
        hi = tl.where(enough, mid, hi)
    key = lo.to(tl.int32)
    tl.store(B + j, -tl.where(key >= 0, key, key ^ 0x7FFFFFFF).to(tl.float32, bitcast=True))


def quantile_balance(scores, bias, k, iters=4, stride=4):
    """The next selection bias from router scores [N, E] (every `stride`-th token), warm-started from `bias`."""
    s = scores[::stride]
    T, E = s.shape
    assert E & (E - 1) == 0, "expert count must be a power of two"
    kth = int((1 - k / E) * (T - 1)) + 1
    alpha = torch.empty(T, device=s.device, dtype=torch.float32)
    b = bias.float().clone()
    for _ in range(iters):
        _alpha_kernel[(triton.cdiv(T, 64),)](s, b, alpha, T, s.stride(0), E=E, K1=k + 1, BLOCK_T=64)
        _kth_kernel[(E,)](s, alpha, b, T, s.stride(0), kth, E=E, BLOCK_T=triton.next_power_of_2(T), num_warps=8)
    return b - b.mean()


def reference(scores, bias, k, iters=4, stride=4):
    s = scores[::stride]
    kth = int((1 - k / s.shape[1]) * (s.shape[0] - 1)) + 1
    b = bias.clone()
    for _ in range(iters):
        alpha = (s + b).topk(k + 1, dim=-1).values[:, -1:]
        b = -torch.kthvalue(s - alpha, kth, dim=0).values
        b = b - b.mean()
    return b
