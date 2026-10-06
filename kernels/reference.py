"""PyTorch versions of every custom kernel, with no Triton import: the references tests/test_kernels.py checks the
Triton kernels against, and the code path on machines without Triton (a Mac runs inference and evaluation on them).
Each Triton module re-exports its function here as `reference`."""
import torch
import torch.nn.functional as F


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


def dar_attn(sources, qs, eps=1e-5):
    """Dual Attention Residuals' depth attention (arXiv 2607.18730, Eqs. 8-10), in the queries' dtype (fp32):
    (out [NQ, N, 2, D], lse [NQ, N, 2]). sources: stream pairs [N, 2, D]; qs [NQ, 2, D]: per query, a pseudo-query for
    each output stream. Output stream j scores a source by q_j . RMSNorm(its stream 1 - j) (cross key; no gain, the
    released code's eps) and mixes the sources' stream j (self value). A source at a time, in two passes (scores, then
    the mix): no [S, N, 2, D] stack."""
    scores = []
    for s in sources:
        x = s.to(qs.dtype)
        r = torch.rsqrt(x.pow(2).mean(-1) + eps)  # [N, 2]
        scores.append((x.flip(1) * qs[:, None]).sum(-1) * r.flip(1))  # stream j keyed by stream 1 - j: [NQ, N, 2]
    scores = torch.stack(scores)
    a = scores.softmax(0)
    return sum(a[i, ..., None] * s.to(qs.dtype) for i, s in enumerate(sources)), scores.logsumexp(0)


def dar_merge(out, lse, partial, q, eps=1e-5):
    """dar_attn over (the sources behind out/lse) + [partial]: fold one more stream pair into both streams' softmax."""
    p = partial.to(q.dtype)
    lp = (p.flip(1) * q).sum(-1) * torch.rsqrt(p.pow(2).mean(-1) + eps).flip(1)  # [N, 2]
    m = torch.maximum(lse, lp)
    wa, wb = torch.exp(lse - m), torch.exp(lp - m)
    return (out * wa[..., None] + p * wb[..., None]) / (wa + wb)[..., None]


def kha(v, w_up, w_down):
    """Knocking-Heads Attention's value MLP (chrysalis.model.KHA) on v [..., D]: [u | g] = v W_up^T,
    h = 2 (v + u) sigmoid(g), out = h + h W_down^T. Under autocast the matmuls run in bf16 and the pointwise math in
    fp32 (so a zero-initialized KHA is exactly the identity)."""
    u, g = F.linear(v, w_up).float().chunk(2, -1)
    h = 2 * (v.float() + u) * torch.sigmoid(g)
    return (h + F.linear(h, w_down).float()).to(v.dtype)


def pair_norm(x, eps=1e-5):
    """DAR's mixing norm: each row's stream pair x [N, 2, D] as one [N, 2D] vector, RMS-normalized without a gain, eps
    over 2D (the released code's)."""
    x = x.flatten(1)
    return torch.nn.functional.rms_norm(x, (x.shape[-1],), eps=eps / x.shape[-1])


def dar_read(h, w, bias, scale, eps=1e-5):
    """A DAR branch's read of its attended stream pair h [N, 2, D] (arXiv 2607.18730, Eqs. 11-13): its input
    alpha_0 h_0 + alpha_1 h_1 [N, D] and its write gates beta [N, 2], alpha = sigmoid(z_0,1 scale_0 + bias_0,1),
    beta = 2 sigmoid(z_2,3 scale_1 + bias_2,3), z = pair_norm(h) w^T (w [4, 2D]). In fp32: autocast would round the
    map to bf16."""
    with torch.autocast(h.device.type, enabled=False):
        z = pair_norm(h, eps) @ w.T
    alpha = torch.sigmoid(z[:, :2] * scale[0] + bias[:2])
    return (alpha[..., None] * h).sum(1), 2 * torch.sigmoid(z[:, 2:] * scale[1] + bias[2:])


def dar_keep(p, w, bias, scale, eps=1e-5):
    """How much of each stream a DAR block's partial pair p [N, 2, D] keeps before a later branch's write (Eq. 14):
    rho = sigmoid((pair_norm(p) . w) scale + bias) [N], w [2D]; the pair becomes rho p + (1 - rho) p.flip(1)."""
    with torch.autocast(p.device.type, enabled=False):
        z = pair_norm(p.to(w.dtype), eps) @ w
    return torch.sigmoid(z * scale + bias)


def dar_layer(sources, qs, w, bias, scale, dtype, eps=1e-5):
    """A DAR layer's reads before its mixer: both of its query pairs' attention over the sources (dar_attn), then the
    mixer's read of its own (dar_read). Returns (x, beta, out_1, lse_1): the mixer's input and write gates, and the
    MLP query's attention, which dar_read2 completes once the mixer has written; x and out_1 in `dtype`, the block's
    (bf16 under autocast, as the other activations it keeps)."""
    out, lse = dar_attn(sources, qs, eps)
    x, beta = dar_read(out[0], w, bias, scale, eps)
    return x.to(dtype), beta, out[1].to(dtype), lse[1]


def dar_partial(u, beta, y):
    """A DAR layer's partial pair after its mixer: the mixer's output u [N, D] written to stream j as beta_j u, plus
    Engram's y to both (y: None without Engram), in u's dtype (bf16, as AttnRes's partial sum): [N, 2, D]."""
    return ((0 if y is None else y[:, None]) + beta[..., None] * u[:, None]).to(u.dtype)


def dar_read2(out, lse, u, beta, y, q, w, bias, scale, kw, kbias, kscale, eps=1e-5):
    """A DAR layer's MLP read: the MLP query pair's attention over the sources (out, lse) with the mixer's write
    p = dar_partial(u, beta, y) folded in (dar_merge), the MLP's read of that (dar_read), and p's keep rho (dar_keep).
    Returns (x, beta, rho), x in out's dtype."""
    p = dar_partial(u, beta, y)
    x, beta = dar_read(dar_merge(out, lse, p, q, eps), w, bias, scale, eps)
    return x.to(out.dtype), beta, dar_keep(p, kw, kbias, kscale, eps)


def dar_write(u, beta, y, rho, beta2, m, dtype):
    """A DAR layer's output pair (Eq. 15), in dtype: its partial pair dar_partial(u, beta, y) kept by rho [N]
    (dar_keep), plus the MLP's output m [N, D] written to stream j as beta2_j m."""
    p, rho = dar_partial(u, beta, y), rho[:, None, None]
    return (rho * p + (1 - rho) * p.flip(1) + beta2[..., None] * m[:, None]).to(dtype)


def grouped_linear(x, w, offs):
    """Per-expert matmuls in fp32: rows offs[e]:offs[e+1] of x (sorted by expert) times w[e]^T."""
    out = torch.empty(x.shape[0], w.shape[1], device=x.device, dtype=torch.float32)
    for e in range(w.shape[0]):
        s, t = int(offs[e]), int(offs[e + 1])
        out[s:t] = x[s:t].float() @ w[e].float().T
    return out


def copy_mix(p_lm, alpha, p_copy, a_sink):
    """CPLM's mixture probability (modded-nanogpt PR #379), the one place it is written in PyTorch: p_lm the head's softmax
    over every column, <copy> included, at the tokens wanted; alpha its <copy> column; p_copy the pointer's mass on those
    tokens, a_sink its sink's (copy_pointer). Broadcast together: p_lm (1 + alpha a_sink / (1 - alpha)) + alpha p_copy.
    Over the real vocabulary (every column but <copy>) it sums to 1: the LM side holds 1 - alpha + alpha a_sink, the
    pointer alpha (1 - a_sink). The NLL is -log(p + 1e-9)."""
    return p_lm * (1 + alpha * a_sink / (1 - alpha).clamp(min=1e-6)) + alpha * p_copy


def copy_pointer(q, k, sink, tok, tgt, cu):
    """CPLM's copy pointer (kernels/copy.py) in fp32: row i attends over the strictly earlier rows j of its segment (cu:
    [S+1] boundaries) and a sink, scores q_i . k_j / sqrt(D) and q_i . sink / sqrt(D). Returns (p_copy [N]: the mass on
    the rows whose token tok_j is row i's target tgt_i, -1 for none; a_sink [N]: the sink's). One segment at a time,
    autocast off (it would round the scores to bf16)."""
    with torch.autocast(q.device.type, enabled=False):
        q, k, sink = q.float(), k.float(), sink.float()
        s0 = (q @ sink) * q.shape[1] ** -0.5
        p_copy, a_sink = [], []
        for a, b in zip(cu[:-1].tolist(), cu[1:].tolist()):
            s = (q[a:b] @ k[a:b].T) * q.shape[1] ** -0.5
            s = s.masked_fill(~torch.ones_like(s, dtype=torch.bool).tril(-1), float("-inf"))  # strictly earlier rows
            attn = torch.cat([s, s0[a:b, None]], 1).softmax(1)  # the sink last
            p_copy.append((attn[:, :-1] * (tok[a:b][None, :] == tgt[a:b][:, None])).sum(1))
            a_sink.append(attn[:, -1])
    return torch.cat(p_copy), torch.cat(a_sink)


def mx_quantize(x, dim=-1):
    """MXFP8 (kernels/grouped_gemm.mx_cast): (e4m3 values, e8m0 scale exponents + 127 as uint8, one per 32 consecutive
    elements along dim). Each block's scale is the smallest power of two 2^e with amax / 2^e <= 448 (NVIDIA's MXFP8
    recipe, arXiv 2506.08027: rounding the scale up never saturates), read off amax's exponent and mantissa bits
    (448 = 1.75 * 2^8), so every step is exact."""
    x = x.float().movedim(dim, -1).unflatten(-1, (-1, 32))
    bits = x.abs().amax(-1).view(torch.int32)
    e = (((bits >> 23) & 0xFF) - 135 + ((bits & 0x7FFFFF) > 0x600000).int()).clamp(min=-127)
    q = (x * ((127 - e) << 23).view(torch.float32)[..., None]).to(torch.float8_e4m3fn)
    return q.flatten(-2).movedim(-1, dim), (e + 127).to(torch.uint8).movedim(-1, dim)


def linear_softcap_ce(h, weight, targets, cap, weights=None, row_weights=None, gamma=0.0, candidates=None,
                      gamma_norm=False, copy=None, p_copy=None, a_sink=None):
    """mean(cross_entropy(cap * tanh((h @ weight.T) / cap), targets)) in fp32. targets [N, S]: each row's loss is the mean
    over its labels, -1 marks an empty slot, and a row with none counts as zero. weights [N, S]: each label's weight in
    place of the mean (row loss -sum_j w_j log p(t_j)); row_weights [N]: times each row's loss; gamma: each row's loss
    times (1 + H)^gamma, H its predictive entropy, a constant to autograd (MiLe; kernels/linear_ce.py), and with
    gamma_norm over the factors' mean on the rows with a label. candidates: sorted unique vocabulary ids [P], a sampled
    softmax: the cross-entropy over those rows only, every label one of them. copy: CPLM, the <copy> column's id (one of
    the candidates): every label scored over the real vocabulary (every column but <copy>), but with the pointer's
    p_copy and a_sink [N], slot 0's by the mixture (copy_mix)."""
    if candidates is not None:
        t = targets.long()
        pos = torch.searchsorted(candidates, t).clamp(max=len(candidates) - 1)
        assert bool((candidates[pos] == t)[t >= 0].all()), "a label outside the candidates"
        if copy is not None:
            assert bool((candidates == copy).any()), "<copy> outside the candidates"
            copy = int((candidates < copy).sum())  # its column among them
        return linear_softcap_ce(h, weight[candidates], torch.where(t >= 0, pos, -1), cap, weights, row_weights, gamma,
                                 gamma_norm=gamma_norm, copy=copy, p_copy=p_copy, a_sink=a_sink)
    z = cap * torch.tanh((h.float() @ weight.float().T) / cap)
    if targets.dim() == 1 and weights is None and row_weights is None and not gamma and copy is None:
        return torch.nn.functional.cross_entropy(z, targets.long())
    t = targets.reshape(len(z), -1).long()
    valid = t >= 0
    logp = z.log_softmax(-1)
    picked = logp.gather(1, t.clamp(min=0))
    if copy is not None:  # log-probabilities over the real vocabulary, slot 0's under the mixture when it is on
        alpha = logp[:, copy].exp()
        real = picked - (1 - alpha).clamp(min=1e-6).log()[:, None]
        if p_copy is None:
            picked = real
        else:
            mix = (copy_mix(picked[:, 0].exp(), alpha, p_copy.float(), a_sink.float()) + 1e-9).log()
            picked = torch.cat([mix[:, None], real[:, 1:]], 1)
    if weights is None:
        loss = -(picked * valid).sum(1) / valid.sum(1).clamp(min=1)
    else:
        loss = -(picked * weights.float().reshape(t.shape) * valid).sum(1)
    if row_weights is not None:
        loss = loss * row_weights
    if gamma:
        f = (1 - (logp.exp() * logp).sum(1)).detach() ** gamma
        loss = loss * f
        if gamma_norm:
            has = valid.any(1)
            loss = loss * (has.sum().clamp(min=1) / (f * has).sum())
    return loss.mean()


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


def muon_pre(g, m, x, mom, v=None, step=None):
    """Muon's momentum and Nesterov step as Chrysalis 4 trained with them: m = lerp(m, bf16(g), 1 - mom) (bf16, in
    place), x = bf16(g + mom / (1 - mom) * m).

    With v, Muon-VS (arXiv 2601.14603 v2, Algorithm 1; step: this update's count, from 1): before m moves,
    v = Γ = mom Γ + mom (1 - mom) (m - g)^2 (in place); m as above; then, with M̂ = m / bc, Γ̂ = Γ / bc,
    bc = 1 - mom^step: x = bf16((g + mom / (1 - mom) M̂) / (sqrt(Γ̂) + 1e-8)). The paper gives no ε value; 1e-8 is
    its authors' code's. Every op rounds to fp32 separately, as kernels/muon.py's kernel does them.
    v is bf16, like m: an EMA moving by 1 - mom (2-5%) a step, computed in fp32 and rounded once, so its rounding
    noise (~0.4% of Γ) is far under the estimator's own (~20% over its ~40-step window), and bf16 keeps fp32's
    exponent range, so tiny squares don't underflow."""
    if v is not None:
        d = m.float() - g  # M_{t-1} - G_t: the momentum before this step's update
        v.copy_(v.float() * mom + d * d * (mom * (1 - mom)))
    torch._foreach_lerp_([m], [g.bfloat16()], 1 - mom)
    if v is None:
        x.view(-1).copy_(torch._foreach_add([g.float()], [m.float()], alpha=mom / (1 - mom))[0].view(-1))
        return
    bc = 1 - mom**step
    x.view(-1).copy_(((g + m.float() * (mom / (1 - mom) / bc)) / ((v.float() * (1 / bc)).sqrt() + 1e-8)).view(-1))


def muon_post(p, o, scale, lr, decay, la=None, c1=0.0, c2=0.0, beta=0.0):
    """Muon's update with cautious weight decay, in place: p -= lr * (scale * o + decay * p where o * p > 0).

    With la, EMA-Nesterov (arXiv 2605.25395, Algorithm 1) with p holding the lookahead point y_t = x_t + β_t m_t, so
    Muon steps from it (x_{t+1} = y_t + u, u the update above) and m_{t+1} = γ m_t + (1 - γ)(x_{t+1} - x_t):
    la = c1 la + c2 u (m, in place), then p = (p + u) + beta la = y_{t+1}, with the new la; c1 = γ + (1 - γ) β_t,
    c2 = 1 - γ, beta = β_{t+1}. p + u rounds as without la, so beta = 0 leaves plain Muon's p. Every other op rounds
    to fp32 separately, as kernels/muon.py's kernel does them."""
    o = o.float().view_as(p) * scale
    t = o + decay * p * ((o * p) > 0)
    if la is not None:
        la.copy_(la.float() * c1 + t * -lr * c2)
    p.add_(t, alpha=-lr)
    if la is not None:
        p.add_(la.float() * beta)
