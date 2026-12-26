import triton
from fla.ops.common import chunk_delta_h, chunk_o


def _tuner(kernel):
    while not hasattr(kernel, "configs"):
        kernel = kernel.fn
    return kernel


TUNERS = [_tuner(chunk_delta_h.chunk_gated_delta_rule_fwd_kernel_h_blockdim64),
          _tuner(chunk_delta_h.chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64)]
FLA_CONFIGS = [t.configs for t in TUNERS]
WIDE = [triton.Config({"BV": bv}, num_warps=w, num_stages=s) for bv in (32, 64) for w in (2, 4, 8) for s in (1, 2, 3, 4)]


def use(configs):
    for tuner, c in zip(TUNERS, configs):
        tuner.configs, tuner.cache = c, {}


use([WIDE, WIDE])
OUTPUT = _tuner(chunk_o.chunk_fwd_kernel_o)
OUTPUT.configs, OUTPUT.cache = [triton.Config({"BK": 64, "BV": 64}, num_warps=4, num_stages=3)], {}
