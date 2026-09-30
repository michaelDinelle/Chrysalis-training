"""Muon for hidden matrices (per-head orthogonalization, DeepSeek V4 settings) and AdamW for everything else.

Evidence: research/02 (DeepSeek V4 Muon), research/03 (Qwen per-head split), research/04 (cautious WD ∝ lr²).
"""
import torch

from .model import MoE, Proj

# DeepSeek V4: 8 Newton-Schulz steps with (3.4445, -4.7750, 2.0315), then 2 with (2, -1.5, 0.5).
NS_STEPS = [(3.4445, -4.7750, 2.0315)] * 8 + [(2.0, -1.5, 0.5)] * 2


def orthogonalize(g):
    """Approximate U V^T of each matrix in a batch [..., m, n]."""
    x = g.bfloat16()
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for a, b, c in NS_STEPS:
        s = x @ x.mT
        x = a * x + (b * s + c * s @ s) @ x
    return x.mT if tall else x


class Muon(torch.optim.Optimizer):
    """Nesterov momentum 0.95, update RMS matched to AdamW (0.18 * sqrt(max(m, n))), cautious decay ∝ lr²."""

    def __init__(self, params_heads, lr, momentum=0.95, weight_decay=0.1):
        """params_heads: (parameter, heads) pairs. 2-D: `heads` row blocks orthogonalized separately.
        3-D (MoE experts [E, out, in]): each expert's matrix separately."""
        super().__init__([p for p, _ in params_heads], dict(lr=lr, lr_max=lr, momentum=momentum, weight_decay=weight_decay))
        self.heads = {p: h for p, h in params_heads}

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, mom = group["lr"], group["momentum"]
            decay = group["weight_decay"] * lr / group["lr_max"]  # per-step decay lr * decay ∝ lr²
            for p in group["params"]:
                if p.grad is None:
                    continue
                buf = self.state[p].setdefault("m", torch.zeros_like(p, dtype=torch.float32))
                buf.mul_(mom).add_(p.grad)
                u = p.grad.float().add(buf, alpha=mom)
                h = self.heads[p]
                blocks = u if u.ndim == 3 else u.view(h, u.shape[0] // h, u.shape[1])
                m, n = blocks.shape[-2:]
                u = orthogonalize(blocks).view_as(p).float() * (0.18 * max(m, n) ** 0.5)
                # cautious decay: only where the update already pushes the weight toward zero
                p.add_(u + decay * p * ((u * p) > 0), alpha=-lr)


def build(model, lr, weight_decay=0.1, betas=(0.9, 0.95)):
    """(Muon over every Proj, AdamW over the rest). Scalars like A_log, dt_bias and sinks get no weight decay."""
    projs = [(m.weight, m.heads) for m in model.modules() if isinstance(m, Proj)]
    projs += [(p, p.shape[0]) for m in model.modules() if isinstance(m, MoE) for p in (m.w_gate, m.w_up, m.w_down)]
    muon_ids = {id(p) for p, _ in projs}
    decay, no_decay, tables = [], [], []
    for name, p in model.named_parameters():
        if id(p) in muon_ids:
            continue
        if name.endswith("engram.table"):
            tables.append(p)
        else:
            (no_decay if p.ndim < 2 and not name.endswith(".w") else decay).append(p)
    groups = [dict(params=decay, weight_decay=weight_decay, lr_max=lr), dict(params=no_decay, weight_decay=0.0, lr_max=lr)]
    if tables:  # Engram memory: Adam at 5x LR, no weight decay (DeepSeek V4.1; research/02)
        groups.append(dict(params=tables, weight_decay=0.0, lr_max=5 * lr))
    adamw = torch.optim.AdamW(groups, lr=lr, betas=betas, eps=1e-10, fused=True)
    for g in adamw.param_groups:
        g["lr"] = g["lr_max"]
    return Muon(projs, lr, weight_decay=weight_decay), adamw


def set_lr(opts, frac):
    """Scale every group's learning rate to frac * its peak."""
    for opt in opts:
        for g in opt.param_groups:
            g["lr"] = g["lr_max"] * frac


def wsd(step, total, warmup, decay_frac):
    """Warmup-stable-decay with a 1 - sqrt decay over the last decay_frac of training (Laguna, Nemotron)."""
    if step < warmup:
        return (step + 1) / warmup
    start = total * (1 - decay_frac)
    if step < start:
        return 1.0
    return max(0.0, 1 - ((step - start) / (total - start)) ** 0.5)
