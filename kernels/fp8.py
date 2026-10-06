"""FP8 dense layers: torchao's tensorwise recipe with the weights quantized once per optimizer step.

The numbers are torchao's (Float8LinearConfig "tensorwise", what to_fp8 used before): e4m3 inputs and weights, e5m2
output gradients, one dynamic scale per tensor (max representable / amax, in float64), saturating casts, cuBLASLt
through torch._scaled_mm with the same operand layouts, fast accumulation in the forward GEMM only, bf16 outputs.
What changes is the work around the GEMMs:
- Weights are quantized once per optimizer step, both layouts (sync()), not twice per micro-batch: a weight changes
  only in the optimizer step, so every micro-batch gets the e4m3 values torchao recomputes (~0.9 ms per micro-batch
  of small amax and cast kernels at rung B). The cache refreshes after any optimizer step (a global post-step hook:
  fused AdamW does not bump a parameter's version counter) and when the weight's version or storage changes.
- Backward reuses the forward's input scale, and the output gradient is quantized once for both backward GEMMs.
tests/test_kernels.py checks outputs and gradients against torchao's Float8Linear (bitwise) and an fp32 matmul.
"""
import torch
import torch.nn as nn
from torch.optim.optimizer import register_optimizer_step_post_hook

E4M3, E5M2 = torch.float8_e4m3fn, torch.float8_e5m2
_steps = [0]  # optimizer steps taken in this process (any optimizer): a weight cached before one may be stale
register_optimizer_step_post_hook(lambda *_: _steps.__setitem__(0, _steps[0] + 1))


def scale(x, dtype):
    """torchao's amax_to_scale: the largest dtype value over amax(|x|), computed in float64, stored in float32."""
    return (torch.finfo(dtype).max / x.abs().max().to(torch.float64).clamp(min=1e-12)).to(torch.float32)


def cast(x, s, dtype):
    """torchao's saturated cast: x * s in fp32, clamped to the dtype's range."""
    m = torch.finfo(dtype).max
    return (x.to(torch.float32) * s).clamp(-m, m).to(dtype)


@torch.compile(dynamic=False)
def _quantize_weight(w):
    """(e4m3 weight, its transpose, inverse scale), compiled as torchao's in-graph cast is: an eager reciprocal can
    differ from Inductor's by an ulp, which moved some bf16 outputs by one ulp."""
    s = scale(w, E4M3)
    w8 = cast(w, s, E4M3)
    return w8, w8.t().contiguous(), s.reciprocal()


class _Matmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, w8, w8t, w_inv):
        s = scale(x, E4M3)
        x8, x_inv = cast(x, s, E4M3), s.reciprocal()
        ctx.save_for_backward(x8.t().contiguous(), x_inv, w8t, w_inv)  # the weight-gradient GEMM's operand, in e4m3
        return torch._scaled_mm(x8, w8.t(), scale_a=x_inv, scale_b=w_inv, out_dtype=x.dtype, use_fast_accum=True)

    @staticmethod
    def backward(ctx, gy):
        x8t, x_inv, w8t, w_inv = ctx.saved_tensors
        s = scale(gy, E5M2)
        g8, g_inv = cast(gy, s, E5M2), s.reciprocal()
        gx = torch._scaled_mm(g8, w8t.t(), scale_a=g_inv, scale_b=w_inv, out_dtype=gy.dtype)
        gw = torch._scaled_mm(g8.t().contiguous(), x8t.t(), scale_a=g_inv, scale_b=x_inv, out_dtype=gy.dtype)
        return gx, gw, None, None, None


class Linear(nn.Linear):
    """nn.Linear (no bias) with FP8 matmuls. from_linear() keeps the module's weight Parameter, so optimizers built
    before the swap stay valid; sync() refreshes the e4m3 weight copies when the weight may have changed. With the
    module's learnable multipliers or PC layer (`mult`, chrysalis.model.Mult), the copies are W_eff's: the backward then
    adds ∂L/∂W_eff into weight.grad, which Mult.pull_back maps."""

    @classmethod
    def from_linear(cls, mod):
        assert mod.bias is None
        with torch.device("meta"):
            new = cls(mod.in_features, mod.out_features, bias=False)
        new.weight = mod.weight
        new.mult = getattr(mod, "mult", None)
        w = mod.weight
        new.register_buffer("w8", torch.empty(w.shape, dtype=E4M3, device=w.device), persistent=False)
        new.register_buffer("w8t", torch.empty(w.shape[::-1], dtype=E4M3, device=w.device), persistent=False)
        new.register_buffer("w_inv", torch.empty((), device=w.device), persistent=False)
        new._synced = None
        return new

    @torch.no_grad()
    def sync(self):
        """Eager, before the compiled blocks (Model.trunk): compiled code reads the buffers, which never change
        identity. Requantizes after an optimizer step, a checkpoint load (bumps the version) or a move (.cuda())."""
        w = self.weight
        key = (_steps[0], w._version, w.data_ptr())
        if key != self._synced:
            src = w.detach() if self.mult is None else self.mult.effective(w)
            for buf, val in zip((self.w8, self.w8t, self.w_inv), _quantize_weight(src)):
                buf.copy_(val)
            self._synced = key

    def forward(self, x):
        if torch.is_autocast_enabled("cuda"):  # as torchao: the input in the autocast dtype, then quantized
            x = x.to(torch.get_autocast_dtype("cuda"))
        y = _Matmul.apply(x.reshape(-1, x.shape[-1]), self.weight, self.w8, self.w8t, self.w_inv)
        return y.view(*x.shape[:-1], y.shape[-1])
