import torch

from kernels import muon
from .model import MoE, Proj, mult_ids, widened_views

LR, WD, BETAS, EMBED_LR, MUON_WD, QUERY_LR, MOMENTUM = 0.004, 0.1, (0.9, 0.95), 0.1, 0.35, 0.0004, 0.98
NS_STEPS = [(8.156554524902461, -22.48329292557795, 15.878769915207462),
            (4.042929935166739, -2.808917465908714, 0.5000178451051316),
            (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
            (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
            (2.3465413258596377, -1.7097828382687081, 0.42323551169305323)]


def orthogonalize(g):
    x = g.bfloat16()
    norm = (x.mT if x.size(-2) > x.size(-1) else x).norm(dim=(-2, -1), keepdim=True)
    return muon.newton_schulz(x / (norm * 1.01 + 1e-7), NS_STEPS)


def clip_grads(params, max_norm):
    grads = [p.grad for p in params if p.grad is not None]
    norm = torch.nn.utils.get_total_norm(grads)
    coef = (max_norm / (norm + 1e-6)).clamp(max=1.0)
    norm, coef = torch.stack([norm, coef]).tolist()
    if coef < 1:
        torch._foreach_mul_(grads, coef)
    return norm


GRAD_IN_PLACE = ("embed.weight", "head.weight", "w_gu", "w_down", "table")
OWN_GRAD = ("embed.weight", "head.weight", "w_gu", "w_down", "mome.table", "bigram.table")


GRAPH_GRADS = ("w_gu", "w_down", "mome.table")


def zero_grads(model):
    keep = [(p, p.grad) for n, p in model.named_parameters() if p.grad is not None and n.endswith(GRAPH_GRADS)]
    model.zero_grad(set_to_none=True)
    for p, g in keep:
        p.grad = g.zero_()


class SmallGrads:
    def __init__(self, model, max_numel=2**20):
        self.params = [p for n, p in model.named_parameters()
                       if p.requires_grad and p.numel() < max_numel and not n.endswith(GRAD_IN_PLACE)]
        small = {id(p) for p in self.params}
        self.big = [p for n, p in model.named_parameters()
                    if p.requires_grad and id(p) not in small and not n.endswith(OWN_GRAD)]
        self.acc, self.owned = None, set()

    def collect(self):
        for p in self.big:
            if p.grad is not None and id(p) not in self.owned:
                p.grad = p.grad.clone()
                self.owned.add(id(p))
        grads = [p.grad for p in self.params]
        for p in self.params:
            p.grad = None
        if self.acc is None:
            self.acc = [None if g is None else g.clone() for g in grads]
            return
        both = [(a, g) for a, g in zip(self.acc, grads) if a is not None and g is not None]
        if both:
            torch._foreach_add_([a for a, _ in both], [g for _, g in both])
        self.acc = [g.clone() if a is None and g is not None else a for a, g in zip(self.acc, grads)]

    def release(self):
        for p, a in zip(self.params, self.acc or []):
            p.grad = a
        self.acc = None


class Muon(torch.optim.Optimizer):
    def __init__(self, params_blocks, lr):
        super().__init__([p for p, _ in params_blocks], dict(lr=lr, lr_max=lr, momentum=MOMENTUM, weight_decay=MUON_WD))
        self.block_shape = dict(params_blocks)
        self.by_shape = {}
        for p, shape in params_blocks:
            self.by_shape.setdefault(shape, []).append(p)

    CHUNK = 32 * 2**20

    @torch.no_grad()
    def step(self):
        group = self.param_groups[0]
        lr, mom = group["lr"], group["momentum"]
        decay = group["weight_decay"] * lr / group["lr_max"]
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
        counts = [p.numel() // (shape[0] * shape[1]) for p in params]
        x = torch.empty(sum(counts), *shape, device=params[0].device, dtype=torch.bfloat16)
        for p, xs in zip(params, x.split(counts)):
            st = self.state[p]
            if "m" not in st:
                st["m"], st["v"], st["t"] = torch.zeros_like(p, dtype=torch.bfloat16), torch.zeros_like(p, dtype=torch.bfloat16), 0
            st["t"] += 1
            muon.muon_pre(p.grad, st["m"], xs, mom, st["v"], st["t"])
        g = self.param_groups[0]
        for p, o in zip(params, orthogonalize(x).contiguous().split(counts)):
            if hasattr(p, "widened") and g.get("widened", 1.0) != 1:
                for v in widened_views(o.view(p.shape), p.widened):
                    v.mul_(g["widened"])
            muon.muon_post(p, o, 0.18 * max(shape) ** 0.5, lr, decay)


@torch.compile(dynamic=False)
def _rows_step(w, g, v, size, cautious, decay, beta2, eps):
    v.mul_(beta2).add_(g.square().mean(1, keepdim=True), alpha=1 - beta2)
    u = g / (v.sqrt() + eps) * size
    w.sub_(u + torch.where(u * w > 0, w * cautious, 0) + w * decay)


class AdamW(torch.optim.AdamW):
    @torch.no_grad()
    def step(self):
        stepped = []
        for g in self.param_groups:
            for p in g["params"] if g.get("rows") else ():
                if p.grad is None:
                    continue
                st, beta2 = self.state[p], g["betas"][1]
                n = p.shape[-1]
                if "step" not in st:
                    st["step"], st["exp_avg_sq"] = torch.zeros((), device=p.device), p.new_zeros(p.numel() // n, 1,
                                                                                                 dtype=torch.float32)
                st["step"] += 1
                size = g["lr"] * (1 - beta2 ** st["step"]).sqrt()
                wd = (g["lr"] ** 2 * g["weight_decay"], 0.0) if g.get("cautious") else (0.0, g["lr"] * g["weight_decay"])
                _rows_step(p.view(-1, n), p.grad.view(-1, n), st["exp_avg_sq"], size,
                           *(torch.full((), x, device=p.device) for x in wd), beta2, g["eps"])
                if hasattr(p, "widened") and g.get("widened", 1.0) != 1:
                    for w, gw in zip(*(widened_views(t, p.widened) for t in (p.data, p.grad))):
                        w.sub_(gw / (st["exp_avg_sq"].sqrt() + g["eps"]) * (size * (g["widened"] - 1)))
                stepped.append((p, p.grad))
                p.grad = None
        super().step()
        for g in self.param_groups:
            for p in g["params"] if g.get("widened", 1.0) != 1 else ():
                if hasattr(p, "widened") and p.grad is not None:
                    st, (b1, b2) = self.state[p], g["betas"]
                    views = (widened_views(t, p.widened) for t in (p.data, st["exp_avg"], st["exp_avg_sq"]))
                    for w, m, v in zip(*views):
                        w.sub_(m / (1 - b1 ** st["step"]) / ((v / (1 - b2 ** st["step"])).sqrt() + g["eps"])
                               * (g["lr"] * (g["widened"] - 1)))
        for p, grad in stepped:
            p.grad = grad


def build(model, muon_lr):
    lr, weight_decay, betas, embed_lr, query_lr = LR, WD, BETAS, EMBED_LR, QUERY_LR
    projs = [(m.weight, (m.weight.shape[0] // m.heads, m.weight.shape[1])) for m in model.modules() if isinstance(m, Proj)]
    for m in model.modules():
        if isinstance(m, MoE):
            projs += [(m.w_gu, (m.hid, m.w_gu.shape[2])), (m.w_down, tuple(m.w_down.shape[1:]))]
    muon_ids = {id(p) for p, _ in projs}
    mults = mult_ids(model)
    decay, no_decay, mome, rows, embed, queries, pointer, multipliers = [], [], [], [], [], [], [], []
    for name, p in model.named_parameters():
        if id(p) in muon_ids:
            continue
        if id(p) in mults:
            multipliers.append(p)
        elif name.startswith("pointer."):
            pointer.append((name, p))
        elif name.endswith("mome.table"):
            mome.append(p)
        elif name == "bigram.table":
            rows.append(p)
        elif name == "embed.weight":
            embed.append(p)
        elif name.endswith(("dar1.query", "dar2.query", "final_dar")):
            queries.append(p)
        else:
            dar = ".dar1." in name or ".dar2." in name or name == "final_dar"
            (no_decay if (p.ndim < 2 and not name.endswith(".w")) or dar
             else decay).append(p)
    groups = [dict(params=decay, weight_decay=weight_decay, lr_max=lr), dict(params=no_decay, weight_decay=0.0, lr_max=lr)]
    if mome:
        groups.append(dict(params=mome, rows=True, weight_decay=0.001, betas=(0.0, 0.995),
                           lr_max=0.2 * (model.c.d / 768) ** -0.5))
    if rows:
        groups.append(dict(params=rows, rows=True, cautious=True, betas=(0.0, 0.95), weight_decay=0.005 * 5,
                           lr_max=0.008 * 70))
    if embed:
        groups.append(dict(params=embed, weight_decay=0.0, lr_max=embed_lr))
    if queries:
        groups.append(dict(params=queries, weight_decay=0.0, lr_max=query_lr))
    if pointer:
        groups += [dict(params=[p for n, p in pointer if n == "pointer.qk"], weight_decay=0.005 * lr, betas=(0.9, 0.99),
                        lr_max=lr),
                   dict(params=[p for n, p in pointer if n != "pointer.qk"], weight_decay=0.0, betas=(0.9, 0.99), lr_max=lr)]
    if multipliers:
        groups.append(dict(params=multipliers, weight_decay=2e-3, lr_max=lr))
    adamw = AdamW([g for g in groups if g["params"]], lr=lr, betas=betas, eps=1e-10, fused=True)
    for g in adamw.param_groups:
        g["lr"] = g["lr_max"]
    return Muon(projs, muon_lr), adamw


def set_lr(opts, frac, widened=1.0):
    for opt in opts:
        for g in opt.param_groups:
            g["lr"], g["widened"] = g["lr_max"] * frac, widened


def wsd(step, total, warmup, decay_frac, start=None):
    if step < warmup:
        return (step + 1) / warmup
    start = total * (1 - decay_frac) if start is None else start
    if step < start:
        return 1.0
    return max(0.0, 1 - ((step - start) / (total - start)) ** 0.5)
