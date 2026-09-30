"""Decoding checks: prefill + one token at a time (Model.step with a Cache) must reproduce the full forward pass, and
the PyTorch path must keep packed documents apart. Runs anywhere (CPU, fp32): python tests/test_generate.py"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch.nn.functional as F  # noqa: E402

from chrysalis.generate import top_p_top_k  # noqa: E402
from chrysalis.model import Cache, Config, Model, Seq, chunk_gated_delta  # noqa: E402

TOK = os.path.join(ROOT, "tokenizer/tokenizer.json")
CONFIGS = {  # every mixer and residual the stack has, tiny
    "chrysalis (gdn, attention, AttnRes, Engram, MoE)": dict(residual="attnres", attnres_blocks=2, engram_rows=101,
                                                             engram_layers=(1, 2), moe_experts=4, moe_topk=2, d_ff=96),
    "kda": dict(linear="kda"),
    "plain transformer": dict(attn_every=1, attn_gate=False, sink=False, gated_norm=False),
}


def tiny(**kw):
    torch.manual_seed(0)
    base = dict(vocab=512, d=64, layers=4, d_ff=128, head_dim=32, kv_heads=1, attn_every=2, tokenizer=TOK)
    m = Model(Config(**{**base, **kw}))
    for p in m.parameters():  # zero-initialized output projections would hide most of the computation
        p.data.normal_(0, 0.05)
    for mo in m.moes:
        mo.bias.normal_(0, 0.01)  # a non-trivial routing bias: selection must still match
    return m.eval()


def one_doc(n):
    cu = torch.tensor([0, n])
    return Seq(cu.int(), cu, torch.arange(n), n)


def test_chunked_delta_rule_matches_recurrence():
    """The chunked gated delta rule (prompts, evaluation) equals the token-by-token recurrence (decoding) in fp32, over
    a length that isn't a multiple of 64 and from a non-zero state."""
    torch.manual_seed(0)
    T, H, D = 150, 3, 32
    q, k = F.normalize(torch.randn(T, H, D), dim=-1) * D ** -0.5, F.normalize(torch.randn(T, H, D), dim=-1)
    v, g, beta, S = torch.randn(T, H, D), -torch.rand(T, H) * 0.5, torch.rand(T, H), torch.randn(H, D, D) * 0.1
    o, S1 = chunk_gated_delta(q, k, v, g, beta, S)
    ref = []
    for t in range(T):  # FLA's naive_recurrent_gated_delta_rule
        S = S * g[t].exp()[:, None, None]
        S = S + (beta[t, :, None] * k[t])[:, :, None] * (v[t] - (k[t][:, :, None] * S).sum(1))[:, None, :]
        ref.append(torch.einsum("hk,hkv->hv", q[t], S))
    ref = torch.stack(ref)
    err = max(((o - ref).abs().max() / ref.abs().max()).item(), ((S1 - S).abs().max() / S.abs().max()).item())
    assert err < 1e-5, err
    print(f"ok  chunked delta rule matches the recurrence (outputs and final state): max rel. diff {err:.1e}")


def test_decode_matches_forward():
    """Logits from a 150-token forward pass equal those from prefilling 13 tokens, then 87 more (two 64-token chunks
    that start from the carried state), then decoding 50 one at a time, per architecture. The two schedules sum in a
    different order (attention over 150 keys at once or a few at a time; chunked delta rule or recurrence), and in a
    model with linear attention that ~1e-7 fp32 difference can flip a bf16 rounding it makes on purpose (FLA's input
    rounding, AttnRes sources, experts): those get a bf16-sized bound. The plain transformer has no such rounding and
    is held to fp32, as is the chunked math itself (test above)."""
    for name, kw in CONFIGS.items():
        m = tiny(**kw)
        idx = torch.randint(1, 512, (150,))
        with torch.no_grad():
            full = m(idx, one_doc(150))
        cache = Cache(len(m.blocks))
        steps = [m.step(idx[:13], cache), m.step(idx[13:100], cache)] + [m.step(idx[t:t + 1], cache) for t in range(100, 150)]
        err = ((torch.cat(steps) - full).abs().max() / full.abs().max()).item()
        rounds = kw.get("attn_every", 2) > 1  # has linear-attention layers
        assert err < (2e-2 if rounds else 1e-5), (name, err)
        print(f"ok  decode matches the full forward ({name}): max rel. diff {err:.1e}")


def test_packed_documents_stay_apart():
    """Without Triton, attention, the delta rule and Engram run one document at a time. Exact test, as in
    tests/test_model.py: the gradient from document B's logits into document A's inputs is exactly zero. (Comparing
    outputs is not exact: AttnRes keeps its sources in bf16, and fp32 noise from a different batch shape can flip one
    rounding.)"""
    for name, kw in CONFIGS.items():
        m = tiny(**kw)
        a, b = torch.randint(1, 512, (30,)), torch.randint(1, 512, (20,))
        cu = torch.tensor([0, 30, 50])
        grab = {}

        def keep(mod, inp, out):  # returns None: a forward hook's return value would replace the output
            out.retain_grad()
            grab["x"] = out

        hook = m.embed.register_forward_hook(keep)
        logits = m(torch.cat([a, b]), Seq(cu.int(), cu, torch.cat([torch.arange(30), torch.arange(20)]), 30))
        hook.remove()
        logits[30:].pow(2).sum().backward()
        g = grab["x"].grad
        assert g[30:].abs().sum() > 0 and g[:30].abs().max().item() == 0.0, (name, g[:30].abs().max().item())
        print(f"ok  no leakage between packed documents ({name}): gradient into document A is exactly 0")


def test_top_p_top_k():
    """Top-k keeps the k most likely tokens; top-p the smallest set reaching p; the rest get zero probability."""
    logits = torch.tensor([4.0, 3.0, 2.0, 1.0, 0.0])
    p = logits.softmax(-1)
    assert (top_p_top_k(logits, 1.0, 2).softmax(-1) > 0).tolist() == [True, True, False, False, False]
    keep = (p.cumsum(-1) - p) < 0.9  # a token stays if the tokens before it haven't reached p yet
    assert (top_p_top_k(logits, 0.9, 0).softmax(-1) > 0).tolist() == keep.tolist()
    assert torch.equal(top_p_top_k(logits, 1.0, 0), logits)
    print("ok  top-p and top-k keep exactly the intended tokens")


if __name__ == "__main__":
    test_chunked_delta_rule_matches_recurrence()
    test_decode_matches_forward()
    test_packed_documents_stay_apart()
    test_top_p_top_k()
