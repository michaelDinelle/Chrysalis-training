import torch
import torch.nn as nn
from torch.optim.optimizer import register_optimizer_step_post_hook

E4M3, E5M2 = torch.float8_e4m3fn, torch.float8_e5m2
_steps = [0]
register_optimizer_step_post_hook(lambda *_: _steps.__setitem__(0, _steps[0] + 1))


def scale(x, dtype):
    return (torch.finfo(dtype).max / x.abs().max().to(torch.float64).clamp(min=1e-12)).to(torch.float32)


def cast(x, s, dtype):
    m = torch.finfo(dtype).max
    return (x.to(torch.float32) * s).clamp(-m, m).to(dtype)


@torch.compile(dynamic=False)
def _quantize_weight(w):
    s = scale(w, E4M3)
    w8 = cast(w, s, E4M3)
    return w8, w8.t().contiguous(), s.reciprocal()


class _Matmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, w8, w8t, w_inv):
        s = scale(x, E4M3)
        x8, x_inv = cast(x, s, E4M3), s.reciprocal()
        ctx.save_for_backward(x8.t().contiguous(), x_inv, w8t, w_inv)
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
        w = self.weight
        key = (_steps[0], w._version, w.data_ptr())
        if key != self._synced:
            src = w.detach() if self.mult is None else self.mult.effective(w)
            for buf, val in zip((self.w8, self.w8t, self.w_inv), _quantize_weight(src)):
                buf.copy_(val)
            self._synced = key

    def forward(self, x):
        if torch.is_autocast_enabled("cuda"):
            x = x.to(torch.get_autocast_dtype("cuda"))
        y = _Matmul.apply(x.reshape(-1, x.shape[-1]), self.weight, self.w8, self.w8t, self.w_inv)
        return y.view(*x.shape[:-1], y.shape[-1])
