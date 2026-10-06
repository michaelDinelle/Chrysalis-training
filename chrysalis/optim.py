"""Muon for hidden matrices (per-head orthogonalization, DeepSeek V4 settings) and AdamW for everything else.

Evidence: research/02 (DeepSeek V4 Muon), research/03 (Qwen per-head split), research/04 (cautious WD ∝ lr²).
"""
import torch

from kernels import reference
from .model import MoE, Proj, _mult_grads, _scale, mult_ids, power_iters, pull_backs, widened_views

try:  # Triton (CUDA machines): Muon's momentum and update passes as one kernel each (kernels/muon.py), bit-exact
    from kernels import muon as kernels
except ImportError:
    kernels = reference

# DeepSeek V4: 8 Newton-Schulz steps with (3.4445, -4.7750, 2.0315), then 2 with (2, -1.5, 0.5).
NS_STEPS = [(3.4445, -4.7750, 2.0315)] * 8 + [(2.0, -1.5, 0.5)] * 2
# K2's Triton Newton-Schulz (kernels/muon.py): 2.7x faster, the same roundings, but its GEMMs sum in another order
# than cuBLAS's, so not bit-exact with the update Chrysalis 1-4 trained with. Off until that is ruled acceptable.
TRITON_NS = False


def orthogonalize(g):
    """Approximate U V^T of each matrix in a batch [B, m, n], in bf16."""
    x = g.bfloat16()
    norm = (x.mT if x.size(-2) > x.size(-1) else x).norm(dim=(-2, -1), keepdim=True)  # on the wide side, as before
    ns = reference.newton_schulz if not x.is_cuda or kernels is reference else (
        kernels.newton_schulz if TRITON_NS else kernels.newton_schulz_cublas)  # the latter: the reference, bit for bit
    return ns(x / (norm + 1e-7), NS_STEPS)


def clip_grads(params, max_norm):
    """clip_grad_norm_, without its pass over every gradient when the factor is exactly 1 (nearly every step), with one
    host sync. Returns the total norm as a float."""
    grads = [p.grad for p in params if p.grad is not None]
    norm = torch.nn.utils.get_total_norm(grads)
    coef = (max_norm / (norm + 1e-6)).clamp(max=1.0)
    norm, coef = torch.stack([norm, coef]).tolist()
    if coef < 1:
        torch._foreach_mul_(grads, coef)
    return norm


# Parameters whose backward kernels add into .grad themselves (embedding, LM head, MoE experts; memory tables to be safe)
GRAD_IN_PLACE = ("embed.weight", "head.weight", "w_gu", "w_down", "table")
# ...and those of them whose .grad the kernels allocate too (the Engram tables' gradient is autograd's)
OWN_GRAD = ("embed.weight", "head.weight", "w_gu", "w_down", "mome.table", "bigram.table")


# Gradients that compiled code adds into in place (the routed experts', K6; MoME's tables', K8): CUDA graphs (train.py)
# read them at their addresses, so they stay allocated from step to step (zero_grads)
GRAPH_GRADS = ("w_gu", "w_down", "mome.table")


def zero_grads(model):
    """model.zero_grad(set_to_none=True), but the GRAPH_GRADS gradients are zeroed where they are: freed and allocated
    anew each step, they moved, and every CUDA graph reading them recorded again (2.7x slower steps). The rest are
    freed as before, so a parameter without a gradient in a step is one the optimizers skip."""
    keep = [(p, p.grad) for n, p in model.named_parameters() if p.grad is not None and n.endswith(GRAPH_GRADS)]
    model.zero_grad(set_to_none=True)
    for p, g in keep:
        p.grad = g.zero_()


class SmallGrads:
    """Sums the small parameters' gradients over a step's micro-batches with one foreach add per micro-batch, where
    autograd launches an AccumulateGrad add per parameter (~280 at rung B): the same fp32 additions, in the same order.
    Each micro-batch's gradients are taken off the parameters (autograd then stores the next ones without adding) and
    put back at the end. Big parameters keep autograd's accumulation: holding their fresh gradients until the backward
    ends would raise peak memory. So do those whose kernels add into .grad themselves.
    With CUDA graphs (train.py), a gradient autograd stores is a graph's output, which the graph's next replay
    overwrites: the first one each parameter gets in a step is copied here (the sums and the big parameters' .grad,
    into which autograd then adds in place), right after the backward that made it, as are later ones that start a sum."""

    def __init__(self, model, max_numel=2**20):
        self.params = [p for n, p in model.named_parameters()
                       if p.requires_grad and p.numel() < max_numel and not n.endswith(GRAD_IN_PLACE)]
        small = {id(p) for p in self.params}
        self.big = [p for n, p in model.named_parameters()
                    if p.requires_grad and id(p) not in small and not n.endswith(OWN_GRAD)]
        self.acc, self.owned = None, set()

    def collect(self):
        """After a micro-batch's backward."""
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
        """After the step's last micro-batch: the sums become the gradients."""
        for p, a in zip(self.params, self.acc or []):
            p.grad = a
        self.acc = None


class Muon(torch.optim.Optimizer):
    """Nesterov momentum 0.95, update RMS matched to AdamW (0.18 * sqrt(max(m, n))), cautious decay ∝ lr².

    Matrices whose per-head (or per-expert) blocks share a shape are orthogonalized together in one batched
    Newton-Schulz, so a step launches a few dozen kernels instead of ~40 per matrix.
    """

    def __init__(self, params_blocks, lr, momentum=0.95, weight_decay=0.1, vs=False, lookahead=0.0):
        """params_blocks: (parameter, block shape) pairs; the parameter is viewed as a stack of blocks of that shape
        (attention heads, MoE experts' gate/up/down matrices), each orthogonalized separately. vs: Muon-VS (arXiv
        2601.14603): the Nesterov proxy divided element-wise by the root of an EMA of the gradient's variance around the
        momentum before orthogonalizing, which damps noisy entries (our experts each see ~1/40 of a batch).
        lookahead: EMA-Nesterov's gamma (arXiv 2605.25395; 0 = off): the weights hold the lookahead point y = x + beta * m,
        m an fp16 EMA of the updates; the trainer sets the group's la_beta (this step's beta) and la_beta_next."""
        super().__init__([p for p, _ in params_blocks], dict(lr=lr, lr_max=lr, momentum=momentum, weight_decay=weight_decay,
                                                             la_beta=0.0, la_beta_next=0.0))
        self.vs, self.lookahead = vs, lookahead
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
        k = kernels if params[0].is_cuda else reference
        counts = [p.numel() // (shape[0] * shape[1]) for p in params]
        x = torch.empty(sum(counts), *shape, device=params[0].device, dtype=torch.bfloat16)
        for p, xs in zip(params, x.split(counts)):
            st = self.state[p]
            if "m" not in st:  # bf16 momentum (DeepSeek V3 keeps optimizer moments in bf16)
                st["m"] = torch.zeros_like(p, dtype=torch.bfloat16)
                if self.vs:
                    st["v"], st["t"] = torch.zeros_like(p, dtype=torch.bfloat16), 0
            if self.vs:
                st["t"] += 1
                k.muon_pre(p.grad, st["m"], xs, mom, st["v"], st["t"])
            else:
                k.muon_pre(p.grad, st["m"], xs, mom)  # m = mom*m + (1-mom)*g; x = g + mom/(1-mom) * m
        g, la = self.param_groups[0], ()
        for p, o in zip(params, orthogonalize(x).contiguous().split(counts)):
            if hasattr(p, "widened") and g.get("widened", 1.0) != 1:  # width growth's copies at their own LR (set_lr)
                for v in widened_views(o.view(p.shape), p.widened):
                    v.mul_(g["widened"])
            if self.lookahead:  # m_{t+1} = (gamma + (1 - gamma) beta_t) m_t + (1 - gamma) u; the first update seeds m
                st = self.state[p]  # with the whole step, as the authors' code does
                first = "la" not in st
                if first:
                    st["la"] = torch.zeros_like(p, dtype=torch.float16)  # fp16 holds the EMA's steps (kernels/muon.py)
                c2 = 1.0 if first else 1 - self.lookahead
                la = (st["la"], self.lookahead + (1 - self.lookahead) * g["la_beta"], c2, g["la_beta_next"])
            # cautious decay: only where the update already pushes the weight toward zero
            k.muon_post(p, o, 0.18 * max(shape) ** 0.5, lr, decay, *la)


@torch.compile(dynamic=False)
def _rows_step(w, g, v, size, cautious, decay, beta2, eps):
    """AdamW's step for a rows group, rows w [R, n]: one row reduction and one pass over the table, in place, as
    Inductor fuses it (2.7 ms at 327,680 x 768, no table-sized temporaries; eager PyTorch took 13-45 ms on the shared
    box). cautious: the record's decay where the update pushes toward zero; decay: AdamW's, on every row."""
    v.mul_(beta2).add_(g.square().mean(1, keepdim=True), alpha=1 - beta2)
    u = g / (v.sqrt() + eps) * size
    w.sub_(u + torch.where(u * w > 0, w * cautious, 0) + w * decay)


class AdamW(torch.optim.AdamW):
    """torch's fused AdamW, and for a group marked rows=True (the bigram table, MoME's tables) record #360's lean Adam
    (modded-nanogpt track_1_short/ngram_table.py and perf/kernels/ngram_adam.py; MIT): beta1 = 0 and one fp32 second
    moment per row, the mean of the row's squared gradient, 4 bytes a row where AdamW keeps 8 per weight (a row: a
    vector along the table's last dim, so one of MoME's slots). Per step: v = beta2 v + (1 - beta2) mean(g^2),
    u = lr sqrt(1 - beta2^t) g / (sqrt(v) + eps), p -= u, and the decay: cautious=True (the record's), lr^2 wd p where
    u p > 0, so a row with no gradient doesn't move; else AdamW's lr wd p on every row. Its state sits in self.state, so
    checkpoints and depth growth carry it as AdamW's."""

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
                if hasattr(p, "widened") and g.get("widened", 1.0) != 1:  # width growth's copies: their update again,
                    for w, gw in zip(*(widened_views(t, p.widened) for t in (p.data, p.grad))):  # x (widened - 1)
                        w.sub_(gw / (st["exp_avg_sq"].sqrt() + g["eps"]) * (size * (g["widened"] - 1)))
                stepped.append((p, p.grad))
                p.grad = None  # stepped: the fused AdamW below skips it
        super().step()
        for g in self.param_groups:  # width growth's copies at their own learning rate (set_lr): their Adam update
            for p in g["params"] if g.get("widened", 1.0) != 1 else ():  # again, x (widened - 1), from the new moments
                if hasattr(p, "widened") and p.grad is not None:
                    st, (b1, b2) = self.state[p], g["betas"]
                    views = (widened_views(t, p.widened) for t in (p.data, st["exp_avg"], st["exp_avg_sq"]))
                    for w, m, v in zip(*views):
                        w.sub_(m / (1 - b1 ** st["step"]) / ((v / (1 - b2 ** st["step"])).sqrt() + g["eps"])
                               * (g["lr"] * (g["widened"] - 1)))
        for p, grad in stepped:  # back where they were (zero_grads keeps MoME's: CUDA graphs read it in place)
            p.grad = grad


class MetaStep:
    """First-order meta-gradient across a step's two halves of micro-batches (NanoGPT Slowrun PRs #98, #99): after the
    first half, the MLP matrices move eta (L2, over all of them together) against the first half's gradient; the second
    half's gradients are taken there; the move is undone before the optimizer step, which sees the sum of both halves.
    To first order the second half then carries -eta H_B g_A, the gradient of the halves' agreement (the Reptile/MAML
    term): a random direction of the same norm gained nothing in the PR's control, the ascent direction lost. The move
    is kept in bf16 (2 bytes per moved weight); undoing it restores the weights to within fp32 rounding. The experts'
    (moes: the model's MoE layers) move in the copies their kernels compute from alone (MoE.cache), never in W, so no
    move is kept for them (1.8 GB at rung B) and restore() only has their copies remade.
    mults: the model's (weight, Mult) pairs. A moved weight's ∂L/∂W_eff is pulled back at the weights each half took it
    at. With the PC layer, whose VJP reads W, per half: the first half's here, before the move, then set aside
    (Mult.hold); the second half's by the step's pull_backs, before restore(). Without it, ∂L/∂W =
    diag(1 + r) ∂L/∂W_eff diag(1 + c) reads no W, so both halves' ∂L/∂W_eff sum in W.grad as they come, with no second
    copy of the gradient (3.6 GB for the experts at rung B), and the step's pull_backs maps the sum: at the moved
    weights W' = W - d, shift() adding the first half's difference in ∂L/∂r and ∂L/∂c (which read W), Σ d (1 + c)
    ∂L/∂W_eff and its column counterpart; for the experts at W, so the second half's ∂L/∂r and ∂L/∂c miss
    Σ d (1 + c) ∂L/∂W_eff, ~|d| / |W| of them (5e-4 at rung B). The PC layer's vectors are fitted to the moved weights:
    the move can take a zero-initialized matrix off zero, where they were never fitted (s = uᵀWv from random vectors
    would then blow W / s up)."""

    def __init__(self, params, eta, mults=(), moes=()):
        ids = {id(p) for p in params}
        self.params, self.eta, self.moves = params, eta, None
        self.mults = [(w, mu) for w, mu in mults if id(w) in ids and mu.pc]
        self.plain = {id(w): mu for w, mu in mults if id(w) in ids and not mu.pc}
        self.cached = {id(getattr(m, "w_" + n)): (m, n) for m in moes for n in ("gu", "down")
                       if id(getattr(m, "w_" + n)) in ids}

    def _grad(self, p):
        """A moved weight's ∂L/∂W: its gradient, or a new tensor from the ∂L/∂W_eff a weight with a plain Mult holds."""
        mu = self.plain.get(id(p))
        if mu is None:
            return p.grad
        n, m = p.shape[-2:]
        return _scale(p.grad.view(-1, n, m), mu.r.view(-1, n), mu.c.view(-1, m)).view_as(p)

    @torch.no_grad()
    def shift(self):
        pull_backs(self.mults)
        grads = [p.grad for p in self.params if id(p) not in self.plain]
        norms = list(torch._foreach_norm(grads)) if grads else []
        norms += [torch.linalg.vector_norm(self._grad(p)) for p in self.params if id(p) in self.plain]  # one at a time
        scale = self.eta / torch.linalg.vector_norm(torch.stack(norms)).clamp(min=1e-12)
        self.moves = []
        for p in self.params:  # no host sync: the scale stays on the device
            d = (self._grad(p) * scale).bfloat16()
            if id(p) in self.cached:  # an expert stack: its kernels' copies at W - d, W itself untouched
                m, name = self.cached[id(p)]
                m.cache(name, p - d.float())
                continue
            p.sub_(d.float())
            self.moves.append(d)
            mu = self.plain.get(id(p))
            if mu is not None:  # the step's pull_backs takes the first half's at W' too: add Σ d (1 + c) ∂L/∂W_eff, ...
                n, m = p.shape[-2:]
                gr, gc, _ = _mult_grads(p.grad.view(-1, n, m), d.float().view(-1, n, m), mu.r.view(-1, n), mu.c.view(-1, m))
                for t, g in ((mu.r, gr), (mu.c, gc)):
                    t.grad = g.view_as(t) if t.grad is None else t.grad + g.view_as(t)
        for w, mu in self.mults:
            mu.hold(w)
        power_iters(self.mults)

    @torch.no_grad()
    def restore(self):
        for p, d in zip([p for p in self.params if id(p) not in self.cached], self.moves):
            p.add_(d.float())
        for m, _ in self.cached.values():  # the experts' copies, remade from W at the next forward (MoE.sync), also
            m._synced = None  # when the optimizer step that would have remade them is skipped
        self.moves = None


def build(model, lr, weight_decay=0.1, betas=(0.9, 0.95), embed_lr=None, table_lr=None, muon_wd=None, query_lr=None,
          momentum=0.95, muon_vs=False, lookahead=0.0):
    """(Muon over every Proj, AdamW over the rest). Scalars like A_log, dt_bias and sinks get no weight decay, nor do
    ExoFormer's mixing weights (as in its code: decay would pull them toward 0, not toward their init).
    embed_lr: the input embedding's own peak LR and no weight decay (a row only learns when its token appears); None: as
    the rest. table_lr: Engram / MoME memory tables' peak LR (default 5x lr; grouped MoME tables, mome_group > 1, the
    paper's 0.2 (d / 768)^-1/2, in a group of their own with its other settings). muon_wd: Muon's own weight decay (None:
    weight_decay); Chrysalis 6 matches it to the run length (0.35, research/10x 07-optimizer) while the AdamW group keeps
    0.1. query_lr: AttnRes pseudo-queries and their key gains, and DAR's query pairs, at this peak LR, no decay (Marin
    #9438: 0.1x the AdamW LR; a fast query sharpens the depth mix before later blocks mature); None: as the rest. DAR's
    other parameters (vectors, scalars, [2d, <= 4] maps) get no decay either. CPLM's pointer gets Adam's betas
    (0.9, 0.99), as PR #379 trains it: its projections decay by 0.005 lr^2 a step there (cautiously), which AdamW's
    lr * weight_decay is at the peak LR with weight_decay 0.005 lr; its sink and gain don't decay. The bigram table
    (Config.bigram) takes record #360's lean Adam at the record's settings (AdamW.step), and grouped MoME's tables the
    same family per slot at the paper's LR, beta2 and decay (beta1 0.8 becomes 0; 9 MB of moments where AdamW's took
    2.4 GB at rung B). Learnable multipliers (Mult, zero-centred): a group of their own at lr, decayed 2e-3 toward the
    identity."""
    projs = [(m.weight, (m.weight.shape[0] // m.heads, m.weight.shape[1])) for m in model.modules() if isinstance(m, Proj)]
    for m in model.modules():
        if isinstance(m, MoE):  # each expert's gate, up and down matrices separately (PolyNorm: one up matrix)
            projs += [(m.w_gu, (m.hid if m.poly else m.f, m.w_gu.shape[2])), (m.w_down, tuple(m.w_down.shape[1:]))]
    muon_ids = {id(p) for p, _ in projs}
    mults = mult_ids(model)
    decay, no_decay, tables, mome, rows, embed, queries, pointer, multipliers = [], [], [], [], [], [], [], [], []
    for name, p in model.named_parameters():
        if id(p) in muon_ids:
            continue
        if id(p) in mults:
            multipliers.append(p)
        elif name.startswith("pointer."):
            pointer.append((name, p))
        elif name.endswith("mome.table") and model.c.mome_group > 1:
            mome.append(p)
        elif name == "bigram.table":
            rows.append(p)
        elif name.endswith(("engram.table", "mome.table")):
            tables.append(p)
        elif embed_lr is not None and name == "embed.weight":
            embed.append(p)
        elif query_lr is not None and name.endswith(("res1.query", "res1.w", "res2.query", "res2.w", "final_res.query",
                                                     "final_res.w", "dar1.query", "dar2.query", "final_dar")):
            queries.append(p)
        else:
            dar = ".dar1." in name or ".dar2." in name or name == "final_dar"
            (no_decay if (p.ndim < 2 and not name.endswith(".w")) or name.endswith(("poly_a", "poly_b", "exo.lam")) or dar
             else decay).append(p)
    groups = [dict(params=decay, weight_decay=weight_decay, lr_max=lr), dict(params=no_decay, weight_decay=0.0, lr_max=lr)]
    if tables:  # Engram and MoME memory: Adam at 5x LR, no weight decay (DeepSeek V4.1; research/02)
        groups.append(dict(params=tables, weight_decay=0.0, lr_max=5 * lr if table_lr is None else table_lr))
    if mome:  # grouped MoME memory at the paper's code settings (arXiv 2609.15126, configs/nanochat/d12_mome_c2_m24.sh),
        groups.append(dict(params=mome, rows=True, weight_decay=0.001, betas=(0.0, 0.995),  # on the lean Adam
                           lr_max=0.2 * (model.c.d / 768) ** -0.5 if table_lr is None else table_lr))
    if rows:  # the bigram table: record #360's lean Adam (AdamW.step), its Adam base lr 0.008 and wd 0.005 times 70 and 5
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
    if multipliers:  # learnable multipliers (TII 2601.04890 §4.1): the base LR, a light decay toward 1 against drift
        groups.append(dict(params=multipliers, weight_decay=2e-3, lr_max=lr))
    adamw = AdamW(groups, lr=lr, betas=betas, eps=1e-10, fused=True)
    for g in adamw.param_groups:
        g["lr"] = g["lr_max"]
    return Muon(projs, lr, momentum=momentum, weight_decay=weight_decay if muon_wd is None else muon_wd, vs=muon_vs,
                lookahead=lookahead), adamw


def set_lr(opts, frac, widened=1.0):
    """Scale every group's learning rate to frac * its peak; width growth's copies (Parameter.widened, train.py) update
    at `widened` times it, their weight decay at the group's."""
    for opt in opts:
        for g in opt.param_groups:
            g["lr"], g["widened"] = g["lr_max"] * frac, widened


def wsd(step, total, warmup, decay_frac, start=None):
    """Warmup-stable-decay with a 1 - sqrt decay over the last decay_frac of training (Laguna, Nemotron). start: where
    the decay begins, when not decay_frac's (a decay stretched to extend a run keeps its own)."""
    if step < warmup:
        return (step + 1) / warmup
    start = total * (1 - decay_frac) if start is None else start
    if step < start:
        return 1.0
    return max(0.0, 1 - ((step - start) / (total - start)) ** 0.5)
