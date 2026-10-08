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
    for p in tl.static_range(P):
        g = tl.load(G + (n * P + p) * HD + cols, mask=m, other=0.0)
        if BAG:
            g = g / count
        slot = tl.load(SLOT + n * P + p)
        for s in tl.static_range(S):
            r = tl.load(IDX + n * S + s)
            if r >= 0:
                tl.atomic_add(GACC + ((r % NROWS) * NSLOT + slot) * HD + cols, g, mask=m, sem="relaxed")


def add_rows(gacc, idx, slot, g):
    rows, nslot, hd = gacc.shape
    s = idx.shape[1] if idx.dim() == 2 else 1
    p = slot[0].numel()
    _add_rows_kernel[(idx.shape[0],)](g.contiguous(), idx.contiguous(), slot.contiguous(), gacc, rows, nslot, hd, P=p,
                                      S=s, BAG=idx.dim() == 2, BLOCK=triton.next_power_of_2(hd), num_warps=1)
