"""FLA's chunked Gated DeltaNet on the RTX 5090: a wider launch-config search for its two recurrent-state kernels.

FLA (0.5.x) sizes its autotune spaces by shared memory per block. The 5090's 99 KB files it with Ada, so
chunk_gated_delta_rule_fwd_kernel_h tries 2 warps and 1-2 pipeline stages, and chunk_gated_delta_rule_bwd_kernel_dhu a
single stage. Here both search 2-8 warps and 1-4 stages, a superset of FLA's spaces on every GPU. Block sizes, chunking
and the order of every sum stay FLA's, so outputs and gradients are bitwise identical
(tests/test_kernels.py::test_gdn_configs). Measured at Chrysalis 4's shapes (16,384 packed tokens, 6 heads of 128),
one layer's forward + backward: 1.158 -> 1.023 ms (state forward 251 -> 185 us, state backward 219 -> 138 us).
"""
import triton
from fla.ops.common import chunk_delta_h


def _tuner(kernel):
    while not hasattr(kernel, "configs"):  # the autotuner under FLA's triton.heuristics wrapper
        kernel = kernel.fn
    return kernel


TUNERS = [_tuner(chunk_delta_h.chunk_gated_delta_rule_fwd_kernel_h_blockdim64),
          _tuner(chunk_delta_h.chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64)]
FLA_CONFIGS = [t.configs for t in TUNERS]  # FLA's own, the reference for the test
WIDE = [triton.Config({"BV": bv}, num_warps=w, num_stages=s) for bv in (32, 64) for w in (2, 4, 8) for s in (1, 2, 3, 4)]


def use(configs):
    """Give the two kernels these autotune configs (one list each) and forget their tuned choices."""
    for tuner, c in zip(TUNERS, configs):
        tuner.configs, tuner.cache = c, {}


use([WIDE, WIDE])
