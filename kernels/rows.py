"""K8: the gradient of MoME's memory read added straight into the table's .grad (Triton). The read picks, per token n
and head h, slots a[n, h, t] of the token's table row (a bag of tokens: the mean of its tokens' rows, idx [N, s], -1
empty); the backward adds each picked slot's gradient g[n, h, t] into gacc[row, a[n, h, t]] (divided by the bag's
token count first, as autograd divides), one atomic add per value, as Inductor's own scatter for table[rows] does. So
only the order of the fp32 adds differs from autograd's, as it does between two runs of Inductor's scatter."""
import torch
import triton
import triton.language as tl


@triton.jit
def _add_rows_kernel(G, IDX, SLOT, GACC, NROWS, NSLOT, HD, P: tl.constexpr, S: tl.constexpr, BAG: tl.constexpr,
                     BLOCK: tl.constexpr):
    n = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    m = cols < HD
    count = 1.0
    if BAG:
        count = 0.0
        for s in tl.static_range(S):
            count += tl.where(tl.load(IDX + n * S + s) >= 0, 1.0, 0.0)
        count = tl.maximum(count, 1.0)
    for p in tl.static_range(P):  # each picked (head, slot) of this token
        g = tl.load(G + (n * P + p) * HD + cols, mask=m, other=0.0)
        if BAG:
            g = g / count
        slot = tl.load(SLOT + n * P + p)
        for s in tl.static_range(S):
            r = tl.load(IDX + n * S + s)
            if r >= 0:
                tl.atomic_add(GACC + ((r % NROWS) * NSLOT + slot) * HD + cols, g, mask=m, sem="relaxed")


def add_rows(gacc, idx, slot, g):
    """gacc [rows, slots, hd] += the picked slots' gradients g [N, ..., hd] at slot ids slot [N, ...] of row idx % rows
    (idx [N]), or spread over a bag's rows as the mean's gradient (idx [N, s], -1 empty)."""
    rows, nslot, hd = gacc.shape
    s = idx.shape[1] if idx.dim() == 2 else 1
    p = slot[0].numel()
    _add_rows_kernel[(idx.shape[0],)](g.contiguous(), idx.contiguous(), slot.contiguous(), gacc, rows, nslot, hd, P=p,
                                      S=s, BAG=idx.dim() == 2, BLOCK=triton.next_power_of_2(hd), num_warps=1)
