"""Metal decoding kernels (kernels/metal.py) against the PyTorch paths they replace, on the MPS device, eager and
compiled. Runs on a Mac: python tests/test_metal.py"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import chrysalis.model as M  # noqa: E402
from kernels import metal  # noqa: E402
from chrysalis.model import Attention, Config, LinearAttention, MoE, Seq  # noqa: E402

TOK = os.path.join(ROOT, "tokenizer/tokenizer.json")
DEV = torch.device("mps")  # the tests run only where MPS exists (see __main__)


def both(f, *args):
    """f(*args) with the Metal kernels and with the PyTorch paths, under the decoding step's autocast."""
    out = []
    for on in (True, False):
        M.METAL = on
        with torch.no_grad(), torch.autocast("mps", dtype=torch.bfloat16):
            out.append(f(*args).float())
    M.METAL = True
    return out


def close(a, b):
    return ((a - b).abs().max() / b.abs().max()).item()


def test_moe_decode():
    """One token through a MoE layer: router, top-k, the chosen and shared experts. Every routing decision must match
    and the output agree to bf16 precision (each matmul output is rounded to bf16 on both paths, but their fp32 sums
    run in different orders), eager and compiled, for 40 tokens and two shapes."""
    for d, d_ff, E, k in ((768, 2048, 32, 3), (256, 768, 8, 2)):
        torch.manual_seed(0)
        c = Config(vocab=512, d=d, layers=2, d_ff=d_ff, moe_experts=E, moe_topk=k, moe_shared=1, tokenizer=TOK)
        m = MoE(c).eval()
        assert metal.moe_fits(E, k, d, m.f), "this shape would test the PyTorch path against itself"
        for p in m.parameters():
            p.data.normal_(0, 0.05)
        m.bias.normal_(0, 0.1)
        for lin in (m.router, m.shared.gate, m.shared.up, m.shared.down):  # as generate.load() stores them
            lin.weight.data = lin.weight.data.to(torch.bfloat16)
        m = m.to(DEV)
        m.sync()
        compiled = torch.compile(m, dynamic=False)
        worst = 0.0
        for t in range(40):
            x = torch.randn(1, d, device=DEV)
            for f in (m, compiled):
                got, ref = both(f, x)
                worst = max(worst, close(got, ref))
        assert worst < 1e-2, (d, E, worst)
        print(f"ok  MoE decoding step (d {d}, {E} experts, top-{k} + shared), eager and compiled: max rel. diff {worst:.1e}")


def test_attend_decode():
    """A full-attention layer decoding 300 tokens one at a time from its cache (GQA 6:2, head dim 128, sink, output
    gate): the Metal attention reads only the keys so far, PyTorch masks the whole buffer. Every step must agree to bf16
    precision, eager and compiled."""
    torch.manual_seed(0)
    c = Config(vocab=512, d=768, layers=2, d_ff=2048, head_dim=128, kv_heads=2, tokenizer=TOK)
    m = Attention(c).eval()
    for p in m.parameters():
        p.data.normal_(0, 0.05)
    for lin in (m.qkv, m.gate, m.o):
        lin.weight.data = lin.weight.data.to(torch.bfloat16)
    m = m.to(DEV)
    compiled = torch.compile(m, dynamic=False)
    worst = {}
    for name, f in (("eager", m), ("compiled", compiled)):
        caches, cu = [{"cap": 512}, {"cap": 512}], torch.tensor([0, 1], device=DEV)
        for t in range(300):
            x = torch.randn(1, 768, device=DEV)
            seq = Seq(cu.int(), cu, torch.tensor([t], device=DEV), 512)
            out = []
            for on, cache in zip((True, False), caches):
                M.METAL = on
                with torch.no_grad(), torch.autocast("mps", dtype=torch.bfloat16):
                    out.append(f(x, seq, cache).float())
            M.METAL = True
            worst[name] = max(worst.get(name, 0.0), close(*out))
    assert max(worst.values()) < 1e-2, worst
    print(f"ok  attention decoding over 300 cached tokens: max rel. diff eager {worst['eager']:.1e}, compiled {worst['compiled']:.1e}")


def test_gdn_decode():
    """A Gated DeltaNet layer: a 40-token prompt through the PyTorch path, then 300 decoding steps on both paths from
    copies of its cache. Outputs, the delta-rule state and the convolution window must agree, eager and compiled."""
    torch.manual_seed(0)
    c = Config(vocab=512, d=768, layers=2, d_ff=2048, head_dim=128, tokenizer=TOK)
    m = LinearAttention(c).eval()
    for p in m.parameters():
        p.data.normal_(0, 0.05)
    m.conv.weight.data.normal_(0, 0.5)
    for lin in (m.qkv, m.b, m.a, m.gate, m.o):
        lin.weight.data = lin.weight.data.to(torch.bfloat16)
    m = m.to(DEV)
    cu = torch.tensor([0, 40], device=DEV)
    prompt = {}
    with torch.no_grad(), torch.autocast("mps", dtype=torch.bfloat16):
        m(torch.randn(40, 768, device=DEV), Seq(cu.int(), cu, torch.arange(40, device=DEV), 40), prompt)
    cu = torch.tensor([0, 1], device=DEV)
    for name, f in (("eager", m), ("compiled", torch.compile(m, dynamic=False))):
        caches, worst = [{k: v.clone() for k, v in prompt.items()} for _ in range(2)], 0.0
        for t in range(300):
            x = torch.randn(1, 768, device=DEV)
            seq = Seq(cu.int(), cu, torch.tensor([40 + t], device=DEV), 41 + t)
            out = []
            for on, cache in zip((True, False), caches):
                M.METAL = on
                with torch.no_grad(), torch.autocast("mps", dtype=torch.bfloat16):
                    out.append(f(x, seq, cache).float())
            M.METAL = True
            worst = max(worst, close(*out))
        state, conv = close(caches[0]["state"], caches[1]["state"]), close(caches[0]["conv"].float(), caches[1]["conv"].float())
        assert worst < 1e-2 and state < 1e-2 and conv == 0, (name, worst, state, conv)
        print(f"ok  Gated DeltaNet decoding, 300 steps ({name}): max rel. diff output {worst:.1e}, final state {state:.1e}")


if __name__ == "__main__":
    if not torch.backends.mps.is_available():
        print("skip  no MPS device: the Metal kernels run only on a Mac")
        sys.exit(0)
    test_moe_decode()
    test_attend_decode()
    test_gdn_decode()
