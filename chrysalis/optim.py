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
    """Nesterov momentum 0.95, update RMS matched to AdamW (0.18 * sqrt(max(m, n))), cautious decay ∝ lr².

    Matrices whose per-head (or per-expert) blocks share a shape are orthogonalized together in one batched
    Newton-Schulz, so a step launches a few dozen kernels instead of ~40 per matrix.
    """

    def __init__(self, params_blocks, lr, momentum=0.95, weight_decay=0.1):
        """params_blocks: (parameter, block shape) pairs; the parameter is viewed as a stack of blocks of that shape
        (attention heads, MoE experts' gate/up/down matrices), each orthogonalized separately."""
        super().__init__([p for p, _ in params_blocks], dict(lr=lr, lr_max=lr, momentum=momentum, weight_decay=weight_decay))
        self.block_shape = dict(params_blocks)
        self.by_shape = {}
        for p, shape in params_blocks:
            self.by_shape.setdefault(shape, []).append(p)

    CHUNK = 32 * 2**20  # elements per batched Newton-Schulz: caps the step's temporaries at a few hundred MB

    @torch.no_grad()
    def step(self):
        group = self.param_groups[0]
        lr, mom = group["lr"], group["momentum"]
        decay = group["weight_decay"] * lr / group["lr_max"]  # per-step decay lr * decay ∝ lr²
        for shape, all_params in self.by_shape.items():
            chunk, size = [], 0
            for p in [p for p in all_params if p.grad is not None] + [None]:
                if p is not None and (not chunk or size + p.numel() <= self.CHUNK):
                    chunk.append(p)
                    size += p.numel()
                    continue
                if chunk:
                    self._update(chunk, shape, lr, mom, decay)
                chunk, size = ([p], p.numel()) if p is not None else ([], 0)

    def _update(self, params, shape, lr, mom, decay):
        # bf16 momentum (DeepSeek V3 keeps optimizer moments in bf16): 2 bytes per matrix parameter instead of 4
        bufs = [self.state[p].setdefault("m", torch.zeros_like(p, dtype=torch.bfloat16)) for p in params]
        grads = [p.grad for p in params]
        torch._foreach_lerp_(bufs, [g.bfloat16() for g in grads], 1 - mom)  # m = mom*m + (1-mom)*g
        updates = torch._foreach_add([g.float() for g in grads], [b.float() for b in bufs], alpha=mom / (1 - mom))
        blocks = torch.cat([u.view(-1, *shape) for u in updates])
        ortho = orthogonalize(blocks).float() * (0.18 * max(shape) ** 0.5)
        for p, o in zip(params, ortho.split([u.numel() // (shape[0] * shape[1]) for u in updates])):
            o = o.view_as(p)
            # cautious decay: only where the update already pushes the weight toward zero
            p.add_(o + decay * p * ((o * p) > 0), alpha=-lr)


def build(model, lr, weight_decay=0.1, betas=(0.9, 0.95), embed_lr=None, table_lr=None):
    """(Muon over every Proj, AdamW over the rest). Scalars like A_log, dt_bias and sinks get no weight decay.
    embed_lr: the input embedding's own peak LR and no weight decay (a row only learns when its token appears); None: as
    the rest. table_lr: Engram / MoME memory tables' peak LR (default 5x lr)."""
    projs = [(m.weight, (m.weight.shape[0] // m.heads, m.weight.shape[1])) for m in model.modules() if isinstance(m, Proj)]
    for m in model.modules():
        if isinstance(m, MoE):  # each expert's gate, up and down matrices separately
            projs += [(m.w_gu, (m.f, m.w_gu.shape[2])), (m.w_down, tuple(m.w_down.shape[1:]))]
    muon_ids = {id(p) for p, _ in projs}
    decay, no_decay, tables, embed = [], [], [], []
    for name, p in model.named_parameters():
        if id(p) in muon_ids:
            continue
        if name.endswith(("engram.table", "mome.table")):
            tables.append(p)
        elif embed_lr is not None and name == "embed.weight":
            embed.append(p)
        else:
            (no_decay if p.ndim < 2 and not name.endswith(".w") else decay).append(p)
    groups = [dict(params=decay, weight_decay=weight_decay, lr_max=lr), dict(params=no_decay, weight_decay=0.0, lr_max=lr)]
    if tables:  # Engram and MoME memory: Adam at 5x LR, no weight decay (DeepSeek V4.1; research/02)
        groups.append(dict(params=tables, weight_decay=0.0, lr_max=5 * lr if table_lr is None else table_lr))
    if embed:
        groups.append(dict(params=embed, weight_decay=0.0, lr_max=embed_lr))
    adamw = torch.optim.AdamW(groups, lr=lr, betas=betas, eps=1e-10, fused=True)
    for g in adamw.param_groups:
        g["lr"] = g["lr_max"]
    return Muon(projs, lr, weight_decay=weight_decay), adamw


def set_lr(opts, frac):
    """Scale every group's learning rate to frac * its peak."""
    for opt in opts:
        for g in opt.param_groups:
            g["lr"] = g["lr_max"] * frac


def wsd(step, total, warmup, decay_frac, start=None):
    """Warmup-stable-decay with a 1 - sqrt decay over the last decay_frac of training (Laguna, Nemotron). start: where
    the decay begins, when not decay_frac's (a decay stretched to extend a run keeps its own)."""
    if step < warmup:
        return (step + 1) / warmup
    start = total * (1 - decay_frac) if start is None else start
    if step < start:
        return 1.0
    return max(0.0, 1 - ((step - start) / (total - start)) ** 0.5)
