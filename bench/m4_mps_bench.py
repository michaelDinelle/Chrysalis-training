# Measures matmul peak (MLX + torch MPS) and real GPT-2-small training throughput (torch MPS).
import time, torch, torch.nn as nn, torch.nn.functional as F
import mlx.core as mx

def mlx_mm(n=8192, dt=mx.bfloat16, it=20):
    a, b = mx.random.normal((n, n)).astype(dt), mx.random.normal((n, n)).astype(dt)
    for _ in range(3): mx.eval(a @ b)
    t = time.time()
    for _ in range(it): mx.eval(a @ b)
    return 2 * n**3 * it / (time.time() - t) / 1e12

def torch_mm(n=8192, dt=torch.bfloat16, it=20):
    a, b = torch.randn(n, n, device="mps", dtype=dt), torch.randn(n, n, device="mps", dtype=dt)
    for _ in range(3): a @ b
    torch.mps.synchronize(); t = time.time()
    for _ in range(it): a @ b
    torch.mps.synchronize()
    return 2 * n**3 * it / (time.time() - t) / 1e12

class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.h = h
        s.n1, s.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv, s.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        s.up, s.down = nn.Linear(d, 4 * d, bias=False), nn.Linear(4 * d, d, bias=False)
    def forward(s, x):
        B, T, C = x.shape
        q, k, v = s.qkv(s.n1(x)).view(B, T, 3, s.h, C // s.h).transpose(1, 3).unbind(2)
        x = x + s.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, C))
        return x + s.down(F.gelu(s.up(s.n2(x))))

class GPT(nn.Module):  # GPT-2 small: 12L, 768d, 12 heads
    def __init__(s, V=50304, d=768, L=12, h=12, T=1024):
        super().__init__()
        s.tok, s.pos = nn.Embedding(V, d), nn.Embedding(T, d)
        s.blocks = nn.Sequential(*[Block(d, h) for _ in range(L)])
        s.nf, s.head = nn.LayerNorm(d), nn.Linear(d, V, bias=False)
        s.head.weight = s.tok.weight
    def forward(s, idx):
        x = s.tok(idx) + s.pos(torch.arange(idx.shape[1], device=idx.device))
        return s.head(s.nf(s.blocks(x)))

def train_tput(B=8, T=1024, steps=10):
    m = GPT().to("mps")
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, fused=False)
    N = sum(p.numel() for p in m.parameters())
    x = torch.randint(0, 50304, (B, T + 1), device="mps")
    def step():
        with torch.autocast("mps", dtype=torch.bfloat16):
            loss = F.cross_entropy(m(x[:, :-1]).flatten(0, 1).float(), x[:, 1:].flatten())
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    for _ in range(3): step()
    torch.mps.synchronize(); t = time.time()
    for _ in range(steps): step()
    torch.mps.synchronize()
    tps = B * T * steps / (time.time() - t)
    flops = (6 * N + 12 * 12 * 768 * T) * tps  # params + attention (PaLM formula)
    return N, tps, flops / 1e12

print(f"MLX   bf16 matmul 8192: {mlx_mm():.1f} TFLOPS")
print(f"MLX   fp16 matmul 8192: {mlx_mm(dt=mx.float16):.1f} TFLOPS")
print(f"torch bf16 matmul 8192: {torch_mm():.1f} TFLOPS")
N, tps, tf = train_tput()
print(f"torch MPS GPT-2 small ({N/1e6:.0f}M) train: {tps:,.0f} tok/s = {tf:.1f} TFLOPS effective")
