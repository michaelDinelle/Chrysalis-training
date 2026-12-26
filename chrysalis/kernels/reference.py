import torch


def dar_attn(sources, qs, eps=1e-5):
    scores = []
    for s in sources:
        x = s.to(qs.dtype)
        r = torch.rsqrt(x.pow(2).mean(-1) + eps)
        scores.append((x.flip(1) * qs[:, None]).sum(-1) * r.flip(1))
    scores = torch.stack(scores)
    a = scores.softmax(0)
    return sum(a[i, ..., None] * s.to(qs.dtype) for i, s in enumerate(sources)), scores.logsumexp(0)


def dar_merge(out, lse, partial, q, eps=1e-5):
    p = partial.to(q.dtype)
    lp = (p.flip(1) * q).sum(-1) * torch.rsqrt(p.pow(2).mean(-1) + eps).flip(1)
    m = torch.maximum(lse, lp)
    wa, wb = torch.exp(lse - m), torch.exp(lp - m)
    return (out * wa[..., None] + p * wb[..., None]) / (wa + wb)[..., None]


def pair_norm(x, eps=1e-5):
    x = x.flatten(1)
    return torch.nn.functional.rms_norm(x, (x.shape[-1],), eps=eps / x.shape[-1])


def dar_read(h, w, bias, scale, eps=1e-5):
    with torch.autocast(h.device.type, enabled=False):
        z = pair_norm(h, eps) @ w.T
    alpha = torch.sigmoid(z[:, :2] * scale[0] + bias[:2])
    return (alpha[..., None] * h).sum(1), 2 * torch.sigmoid(z[:, 2:] * scale[1] + bias[2:])


def dar_keep(p, w, bias, scale, eps=1e-5):
    with torch.autocast(p.device.type, enabled=False):
        z = pair_norm(p.to(w.dtype), eps) @ w
    return torch.sigmoid(z * scale + bias)


def dar_layer(sources, qs, w, bias, scale, dtype, eps=1e-5):
    out, lse = dar_attn(sources, qs, eps)
    x, beta = dar_read(out[0], w, bias, scale, eps)
    return x.to(dtype), beta, out[1].to(dtype), lse[1]


def dar_partial(u, beta, y):
    return ((0 if y is None else y[:, None]) + beta[..., None] * u[:, None]).to(u.dtype)


def dar_read2(out, lse, u, beta, y, q, w, bias, scale, kw, kbias, kscale, eps=1e-5):
    p = dar_partial(u, beta, y)
    x, beta = dar_read(dar_merge(out, lse, p, q, eps), w, bias, scale, eps)
    return x.to(out.dtype), beta, dar_keep(p, kw, kbias, kscale, eps)


def dar_write(u, beta, y, rho, beta2, m, dtype):
    p, rho = dar_partial(u, beta, y), rho[:, None, None]
    return (rho * p + (1 - rho) * p.flip(1) + beta2[..., None] * m[:, None]).to(dtype)


def copy_mix(p_lm, alpha, p_copy, a_sink):
    return p_lm * (1 + alpha * a_sink / (1 - alpha).clamp(min=1e-6)) + alpha * p_copy


def mx_quantize(x, dim=-1):
    x = x.float().movedim(dim, -1).unflatten(-1, (-1, 32))
    bits = x.abs().amax(-1).view(torch.int32)
    e = (((bits >> 23) & 0xFF) - 135 + ((bits & 0x7FFFFF) > 0x600000).int()).clamp(min=-127)
    q = (x * ((127 - e) << 23).view(torch.float32)[..., None]).to(torch.float8_e4m3fn)
    return q.flatten(-2).movedim(-1, dim), (e + 127).to(torch.uint8).movedim(-1, dim)


