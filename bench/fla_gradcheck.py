"""Check FLA's Gated DeltaNet (GDN) and KDA training kernels against a float32 PyTorch reference.

RECIPE.md adopts the 3:1 linear-attention layout only if this passes on the RTX 5090 (sm_120):
FLA issue #913 reports NaN / wrong gradients from the gated-delta backward pass on Blackwell.

  python bench/fla_gradcheck.py             # GPU, needs fla-core: every check below
  python bench/fla_gradcheck.py --selftest  # CPU (works on the Mac): sanity-checks the reference
"""
import argparse

import torch
import torch.nn.functional as F

LOWER_BOUND = -5.0  # Kimi K3's KDA gate floor (research/01)
PASS, WARN = 0.02, 0.05  # relative-error thresholds for bf16 kernels vs the fp32 reference


def delta_rule_ref(q, k, v, g, beta, scale):
    """Gated delta rule, one token at a time, in float32.

    q, k: [B, T, H, K]   v: [B, T, H, V]   beta: [B, T, H]
    g: log-space decay, [B, T, H] for GDN (per head) or [B, T, H, K] for KDA (per key channel).
    Each step: S = diag(exp g) S;  S += k (beta (v - S^T k))^T;  o = S^T (scale q).
    """
    q, k, v, g, beta = (x.float() for x in (q, k, v, g, beta))
    B, T, H, K = q.shape
    S = q.new_zeros(B, H, K, v.shape[-1])
    out = []
    for t in range(T):
        decay = g[:, t].exp()
        S = S * (decay[..., None] if decay.dim() == 3 else decay[..., None, None])
        u = beta[:, t, :, None] * (v[:, t] - torch.einsum("bhk,bhkv->bhv", k[:, t], S))
        S = S + torch.einsum("bhk,bhv->bhkv", k[:, t], u)
        out.append(torch.einsum("bhk,bhkv->bhv", scale * q[:, t], S))
    return torch.stack(out, dim=1)


def kimi_gate(g_raw, A_log, dt_bias):
    """Kimi's KDA gate as Chrysalis computes it (fp32): lower_bound * sigmoid(exp(A_log) * (g + dt_bias))."""
    H, K = g_raw.shape[-2:]
    return LOWER_BOUND * torch.sigmoid(A_log.float().exp()[:, None] * (g_raw.float() + dt_bias.float().view(H, K)))


def make_inputs(kind, B, T, H, D, seed=0):
    """bf16 leaves as the kernel sees them; q and k L2-normalised, as the model will feed them."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    r = lambda *shape: torch.randn(*shape, device="cuda", generator=gen)
    if kind == "gdn":  # log decay per head, mostly near 0 (long memory stresses cross-chunk accumulation)
        g = F.logsigmoid(2 * r(B, T, H) + 3)
    elif kind == "kda":  # same, per key channel
        g = F.logsigmoid(2 * r(B, T, H, D) + 3)
    else:  # kda-kimi*: raw gate input; the gate runs in fp32 PyTorch (kda-kimi) or in FLA's fast mode (kda-kimi-fast)
        g = r(B, T, H, D)
    x = {"q": F.normalize(r(B, T, H, D), dim=-1), "k": F.normalize(r(B, T, H, D), dim=-1), "v": r(B, T, H, D),
         "g": g, "beta": torch.sigmoid(r(B, T, H))}
    x = {n: t.bfloat16().requires_grad_() for n, t in x.items()}
    if kind.startswith("kda-kimi"):
        x["A_log"] = (0.5 * r(H)).requires_grad_()  # fp32, like the model's parameters
        x["dt_bias"] = (0.5 * r(H * D)).requires_grad_()
    return x


def kernel(kind, x, cu_seqlens=None):
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from fla.ops.kda import chunk_kda

    args = (x["q"], x["k"], x["v"], x["g"], x["beta"])
    scale = x["q"].shape[-1] ** -0.5
    if kind == "gdn":
        return chunk_gated_delta_rule(*args, scale=scale, cu_seqlens=cu_seqlens)[0]
    if kind == "kda":
        return chunk_kda(*args, scale=scale, cu_seqlens=cu_seqlens)[0]
    if kind == "kda-kimi":  # what Chrysalis runs: Kimi's gate in fp32 PyTorch, then the full-precision kernel
        g = kimi_gate(x["g"], x["A_log"], x["dt_bias"]).to(x["q"].dtype)
        return chunk_kda(x["q"], x["k"], x["v"], g, x["beta"], scale=scale, cu_seqlens=cu_seqlens)[0]
    # kda-kimi-fast: FLA's safe_gate fast mode (bounded gate, M=16 tensor-core path), gate fused in-kernel. Its
    # A_log / dt_bias gradients come out 1.5-2% / 7% off whether or not the gate is fused (measured 2026-09-30), so
    # Chrysalis doesn't use it. Check it with --kinds kda-kimi-fast.
    return chunk_kda(*args, scale=scale, cu_seqlens=cu_seqlens, use_gate_in_kernel=True, safe_gate=True,
                     lower_bound=LOWER_BOUND, A_log=x["A_log"], dt_bias=x["dt_bias"])[0]


def reference(kind, x, cu_seqlens=None):
    g = kimi_gate(x["g"], x["A_log"], x["dt_bias"]) if kind.startswith("kda-kimi") else x["g"]
    scale = x["q"].shape[-1] ** -0.5
    bounds = [0, x["q"].shape[1]] if cu_seqlens is None else cu_seqlens.tolist()
    return torch.cat([delta_rule_ref(x["q"][:, s:e], x["k"][:, s:e], x["v"][:, s:e], g[:, s:e], x["beta"][:, s:e], scale)
                      for s, e in zip(bounds, bounds[1:])], dim=1)


def rel(a, b):
    if a is None:  # the kernel returned no gradient for this input
        return float("inf")
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()


def grads(out, leaves, do):
    return torch.autograd.grad(out, leaves, do, allow_unused=True)


def all_finite(tensors):
    return all(torch.isfinite(t).all().item() for t in tensors if t is not None)


def compare(kind, B, T, H, D, cu_seqlens=None):
    """Forward output and every input gradient, kernel (bf16) vs reference (fp32 copies of the same inputs)."""
    x = make_inputs(kind, B, T, H, D)
    x32 = {n: t.detach().float().requires_grad_() for n, t in x.items()}
    o = kernel(kind, x, cu_seqlens)
    o_ref = reference(kind, x32, cu_seqlens)
    do = torch.randn_like(o_ref)
    got = grads(o, list(x.values()), do.to(o.dtype))
    want = grads(o_ref, list(x32.values()), do)
    errs = {"o": rel(o, o_ref)} | {f"d{n}": rel(a, b) for n, a, b in zip(x, got, want)}
    finite = all_finite([o, *got])
    worst = max(errs.values())
    verdict = "FAIL" if not finite or worst > WARN else "WARN" if worst > PASS else "PASS"
    label = f"{kind:<9} B={B} T={T} H={H}" + (" varlen" if cu_seqlens is not None else "")
    print(f"{verdict}  {label:<32} finite={finite}  " + "  ".join(f"{n}={e:.1e}" for n, e in errs.items()))
    return verdict


def long_run(kind, B=4, T=4096, H=12, D=128):
    """Rung-E-sized kernel fwd+bwd: finite, repeatable, and how long it takes."""
    from timing import timed

    x = make_inputs(kind, B, T, H, D)
    do = torch.randn_like(x["v"])

    def step():
        return grads(kernel(kind, x), list(x.values()), do)

    a, b = step(), step()
    finite = all_finite(a) and all(t is not None for t in a)
    repeat = max((p.float() - q.float()).abs().max().item() for p, q in zip(a, b) if p is not None)
    ms = 1e3 * timed(step, iters=10)
    verdict = "PASS" if finite else "FAIL"
    print(f"{verdict}  {kind:<9} B={B} T={T} H={H} fwd+bwd {ms:6.1f} ms  finite={finite}  run-to-run max diff={repeat:.1e}")
    return verdict


def oracle_check():
    """Our reference against FLA's own naive recurrences (argument order differs: GDN's takes beta before g)."""
    from fla.ops.gated_delta_rule.naive import naive_recurrent_gated_delta_rule
    from fla.ops.kda.naive import naive_recurrent_kda

    for kind, naive in (("gdn", lambda x, s: naive_recurrent_gated_delta_rule(x["q"], x["k"], x["v"], x["beta"], x["g"], s)),
                        ("kda", lambda x, s: naive_recurrent_kda(x["q"], x["k"], x["v"], x["g"], x["beta"], s))):
        x = {n: t.detach().float() for n, t in make_inputs(kind, 1, 256, 4, 64).items()}
        err = rel(reference(kind, x), naive(x, 64 ** -0.5)[0])
        print(f"{'PASS' if err < 1e-4 else 'FAIL'}  oracle {kind}: our reference vs FLA naive rel.err={err:.1e}")


def selftest():
    torch.manual_seed(0)
    B, H, D = 2, 3, 4
    q, k, v = torch.randn(3, B, 1, H, D).unbind(0)
    # One token, no decay (g = 0), beta = 1: S = k v^T, so o = scale (q . k) v.
    o = delta_rule_ref(q, k, v, torch.zeros(B, 1, H), torch.ones(B, 1, H), scale=0.5)
    assert torch.allclose(o, 0.5 * (q * k).sum(-1, keepdim=True) * v, atol=1e-6)
    # A per-channel (KDA) gate that is constant across channels must equal the per-head (GDN) gate.
    T = 16
    q, k = (F.normalize(torch.randn(B, T, H, D), dim=-1) for _ in range(2))
    v, beta, g = torch.randn(B, T, H, D), torch.rand(B, T, H), -torch.rand(B, T, H)
    per_head = delta_rule_ref(q, k, v, g, beta, 0.5)
    per_channel = delta_rule_ref(q, k, v, g[..., None].expand(-1, -1, -1, D), beta, 0.5)
    assert torch.allclose(per_head, per_channel, atol=1e-6)
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="CPU-only check of the reference")
    ap.add_argument("--kinds", default="gdn,kda,kda-kimi", help="also: kda-kimi-fast (FLA's safe_gate mode)")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    import fla

    print("fla", fla.__version__, "| torch", torch.__version__, "|", torch.cuda.get_device_name(),
          "sm_%d%d" % torch.cuda.get_device_capability())
    oracle_check()
    verdicts = []
    for kind in args.kinds.split(","):
        for H in (8, 12):  # rung C, rung E
            verdicts.append(compare(kind, 1, 1024, H, 128))
        docs = torch.tensor([0, 700, 1300, 2048], device="cuda")  # packed documents, as in training
        verdicts.append(compare(kind, 1, 2048, 8, 128, cu_seqlens=docs))
        verdicts.append(long_run(kind))
    print("\nOVERALL:", "FAIL" if "FAIL" in verdicts else "WARN" if "WARN" in verdicts else "PASS")


if __name__ == "__main__":
    main()
