"""PyTorch versions of every custom kernel, with no Triton import: the references tests/test_kernels.py checks the
Triton kernels against, and the code path on machines without Triton (a Mac runs inference and evaluation on them).
Each Triton module re-exports its function here as `reference`."""
import torch


def depth_attn(sources, qs, eps=1e-6):
    """Depth attention (Attention Residuals) in fp32: (out [NQ, N, D], lse [NQ, N]). sources: list of [N, D], or
    stacked [S, N, D]; qs: [NQ, D] pseudo-queries. Each source is scored by q . RMSNorm(source) and the raw sources are
    mixed. Written for few GPU ops (decoding on a Mac is launch-bound): 36 tokens/s, vs 27 as a loop over sources, 26
    mixing with bmm and 19 with einsum (M4 Max, 635M model). The mix holds [NQ, S, N, D] at once: ~2 GB on a 30k-token
    eval pack (which kernels/metal.depth_attn runs instead)."""
    x = (sources if torch.is_tensor(sources) else torch.stack(sources)).float()  # [S, N, D]
    scores = (x @ qs.float().T).permute(2, 0, 1) * torch.rsqrt(x.pow(2).mean(-1) + eps)  # [NQ, S, N]
    return (scores.softmax(1).unsqueeze(-1) * x).sum(1), scores.logsumexp(1)


def merge(out, lse, partial, q, eps=1e-6):
    """Depth attention over (the sources behind out/lse) + [partial]: fold one more source into the softmax."""
    p = partial.float()
    lp = (p @ q) * torch.rsqrt(p.pow(2).mean(-1) + eps)
    m = torch.maximum(lse, lp)
    wa, wb = torch.exp(lse - m), torch.exp(lp - m)
    return (out * wa[:, None] + p * wb[:, None]) / (wa + wb)[:, None]


def grouped_linear(x, w, offs):
    """Per-expert matmuls in fp32: rows offs[e]:offs[e+1] of x (sorted by expert) times w[e]^T."""
    out = torch.empty(x.shape[0], w.shape[1], device=x.device, dtype=torch.float32)
    for e in range(w.shape[0]):
        s, t = int(offs[e]), int(offs[e + 1])
        out[s:t] = x[s:t].float() @ w[e].float().T
    return out


def linear_softcap_ce(h, weight, targets, cap):
    """mean(cross_entropy(cap * tanh((h @ weight.T) / cap), targets)) in fp32. targets [N, S]: each row's loss is the mean
    over its labels, -1 marks an empty slot, and a row with none counts as zero."""
    z = cap * torch.tanh((h.float() @ weight.float().T) / cap)
    if targets.dim() == 1:
        return torch.nn.functional.cross_entropy(z, targets.long())
    valid = targets >= 0
    picked = (z.log_softmax(-1).gather(1, targets.long().clamp(min=0)) * valid).sum(1)
    return (-picked / valid.sum(1).clamp(min=1)).mean()


def quantile_balance(scores, bias, k, iters=4, stride=4):
    """Quantile Balancing's dual steps (kernels/moe_balance.py) with topk and kthvalue."""
    s = scores[::stride]
    kth = int((1 - k / s.shape[1]) * (s.shape[0] - 1)) + 1
    b = bias.clone()
    for _ in range(iters):
        alpha = (s + b).topk(k + 1, dim=-1).values[:, -1:]
        b = -torch.kthvalue(s - alpha, kth, dim=0).values
        b = b - b.mean()
    return b


def newton_schulz(x, steps):
    """Newton-Schulz on a normalized bf16 batch [B, m, n] as Chrysalis 1-4 trained with it (kernels/muon.py): each step
    x' = a x + (b S + c S S) x with S = x x^T (on x^T for tall matrices), every scaling and sum a separate bf16 op."""
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.mT
    for a, b, c in steps:
        s = x @ x.mT
        x = a * x + (b * s + c * s @ s) @ x
    return x.mT if tall else x


def muon_pre(g, m, x, mom):
    """Muon's momentum and Nesterov step as Chrysalis 4 trained with them: m = lerp(m, bf16(g), 1 - mom) (bf16, in
    place), x = bf16(g + mom / (1 - mom) * m)."""
    torch._foreach_lerp_([m], [g.bfloat16()], 1 - mom)
    x.view(-1).copy_(torch._foreach_add([g.float()], [m.float()], alpha=mom / (1 - mom))[0].view(-1))


def muon_post(p, o, scale, lr, decay):
    """Muon's update with cautious weight decay, in place: p -= lr * (scale * o + decay * p where o * p > 0)."""
    o = o.float().view_as(p) * scale
    p.add_(o + decay * p * ((o * p) > 0), alpha=-lr)
