# Hardware measurements and rental prices (2026-09-29)

## M4 Max, binned (14C CPU / 32C GPU, 36 GB): measured

Measured with [bench/m4_mps_bench.py](../bench/m4_mps_bench.py), run via `uv run --python 3.12 --with torch --with mlx bench/m4_mps_bench.py`.

| Test | Result |
|---|---|
| MLX bf16 matmul, 8192² | 12.0 TFLOPS |
| MLX fp16 matmul, 8192² | 12.0 TFLOPS |
| torch MPS bf16 matmul, 8192² | 11.9 TFLOPS |
| torch MPS GPT-2 small (124M) training, B=8, T=1024, AdamW, eager | 7,649 tok/s ≈ 6.6 TFLOPS effective (55% of matmul peak) |

- **Takeaway:** fine for writing and debugging code, but about 20× slower than a 5090 for training.
- **Conversion:** a full day of the Mac's GPU is roughly 20–25 minutes of one H100.

## GPUs compared for training

| | M4 Max (32c) | RX 7900 XTX | RTX 5090 |
|---|---|---|---|
| bf16 peak (spec) | ~13 TFLOPS | 122.8 | 209.5 (cuBLAS measured at 233–240; see 06) |
| Real training, bf16 | 6.6 (measured here) | ~30–45 (estimate; no measured number found) | ~135: 858M model, torch.compile, 26,144 tok/s (published) |
| FP8 | no | no (RDNA3) | 37,621 tok/s on the same 858M model, with other optimizations (published); 238 TFLOPS/GPU at 1.5B with TE FP8 (Puro-2B) |
| Memory | 36 GB unified, 410 GB/s | 24 GB, 960 GB/s | 32 GB, 1,792 GB/s |
| Power | ~100 W | 355 W | 575 W |

**ROCm problems on the 7900 XTX** (from a 2026 write-up):
- bf16 mixed precision silently falls back to FP32 in some operators.
- torch.compile with Triton can miscompile.
- FSDP is unreliable.

**Two 7900 XTXs:** about 1.8–1.9× one card with DDP over PCIe (estimate). That's still below one 5090, and the software risk is higher.

**Published 5090 throughput** ([Hugo Vergnes](https://hugovergnes.github.io/little-lm-3-8b/)):
- 858M model: 26,144 tok/s in bf16 with torch.compile, and 37,621 tok/s with FP8 plus other optimizations.
- 150M model in FP8: 184,662 tok/s.

## Rental prices (snapshot 2026-09-29; these change hourly)

Vast.ai public API, single RTX 5090:

| Type | $/h | Location | Reliability | Download |
|---|---|---|---|---|
| On-demand | 0.378 | India | 0.61 | 79 Mbps |
| On-demand | 0.402 | China | 0.99 | 1.4 Gbps |
| On-demand | 0.410 | US | 0.97 | 490 Mbps |
| On-demand | **0.421** | **Texas, US** | **0.98** | **2.2 Gbps** |
| On-demand | 0.468 | British Columbia, CA | 0.996 | 938 Mbps |
| Interruptible | 0.24 | Nepal | 0.996 | — |
| Interruptible | 0.28 | Germany | 0.96 | — |
| Interruptible | 0.34 | Massachusetts, US | 0.99 | — |

RunPod:

| GPU | Community cloud | Secure cloud |
|---|---|---|
| RTX 5090 | $0.69/h | $0.99/h |
| H100 PCIe | $1.99/h | $2.89/h |
| H100 SXM | $2.69/h | $3.49/h |
| H100 NVL | $2.59/h | $3.19/h |

Price trackers also list HyperAI at about $0.35/h. The median 5090 price across 16 providers was about $0.67/h.

Re-run the Vast query:

```bash
curl -s -G 'https://console.vast.ai/api/v0/bundles/' --data-urlencode 'q={"gpu_name":{"eq":"RTX 5090"},"num_gpus":{"eq":1},"rentable":{"eq":true},"order":[["dph_total","asc"]],"type":"on-demand","limit":15}'
```

- **Hosts:** Vast hosts are individuals' machines. Keep no secrets on them.
- **Interruptible instances** need a trainer that checkpoints and resumes.

## Compute conversions (estimates)

- nanochat's best leaderboard run is 1.80 h × 8 H100 = 14.4 H100-hours, which is about 1–2 days on one 5090.
- A week on one 5090 costs about $70 of rental ($90–100 with disk and bandwidth). That's about 30–35 H100-hours of compute.

## Sources

- https://console.vast.ai/api/v0/bundles/ (queried live)
- https://www.runpod.io/pricing
- https://getdeploying.com/gpus/nvidia-rtx-5090
- https://llmhosting.ai/gpus/rtx-5090
- https://hugovergnes.github.io/little-lm-3-8b/
- https://news.ycombinator.com/item?id=44997957
- https://pickuma.com/for-dev/rocm-pytorch-rx-7900-xtx-research-2026/
- https://cprimozic.net/notes/posts/machine-learning-benchmarks-on-the-7900-xtx/
