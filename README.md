# Project Chrysalis

A state-of-the-art small-scale LLM pretraining recipe built from the open labs' September 2026 techniques. Development runs on a single rented RTX 5090. The recipe is designed to move unchanged to H100/B200 clusters once a result is worth scaling.

**Status (2026-09-29):** research done, recipe v0 drafted, no training code yet.

## Goal

- Beat nanochat's best leaderboard entry (CORE 0.2690, 8×H100, 1.80 h, March 2026) at equal or lower compute, using the same model shape (1536 wide × 24 deep).
- Only keep techniques whose gains hold across a ladder of model sizes, so a winner can be scaled to a large cluster.

## Decisions

| Date | Decision | Why |
|---|---|---|
| 2026-09-29 | PyTorch stack (not MLX) | Same code runs on Mac (MPS), 5090, and CUDA clusters |
| 2026-09-29 | Develop on a rented RTX 5090 (~$0.42/h) | ~20× the M4 Max for training; same CUDA stack as the clusters |
| 2026-09-29 | Commercial-safe data only; no ClimbMix | ClimbMix is CC BY-NC, and its 400B tokens run out at cluster scale ([research/07](research/07-data-and-license-decision.md)) |
| 2026-09-29 | Libraries + torch.compile + Triton fusions; no hand-written GEMM/attention | Libraries already reach 90–100% of 5090 peak; sm_120, sm_90 and sm_100 use incompatible tensor-core instructions ([research/06](research/06-rtx5090-kernels.md)) |

## Layout

- [ROADMAP.md](ROADMAP.md): build order and status
- [RECIPE.md](RECIPE.md): the plan, covering the size ladder, default techniques, ablations, kernel policy, data and the first-rental checklist
- [research/](research/): dated research notes, with sources
  - [00](research/00-frontier-map-2026-09.md) open-weight frontier map (who released what, when)
  - [01](research/01-kimi-k3.md) Kimi K3 · [02](research/02-deepseek-v4.md) DeepSeek V4 / V4.1 · [03](research/03-qwen38-next-and-glm5.md) Qwen3.8-Next (Qwen4 preview) and GLM-5.x
  - [04](research/04-small-scale-evidence.md) speedrun, optimizers, small-model reports · [05](research/05-other-labs-and-open-data.md) MiMo, MiniMax, Hy4, Nemotron, Laguna, open datasets
  - [06](research/06-rtx5090-kernels.md) RTX 5090 kernel tooling · [07](research/07-data-and-license-decision.md) data and license decision · [08](research/08-hardware-and-pricing.md) hardware measurements and rental prices
- [bench/m4_mps_bench.py](bench/m4_mps_bench.py): the matmul and GPT-2-small training benchmark used on the M4 Max
- [CLAUDE.md](CLAUDE.md): context for Claude Code sessions in this repo

## Next steps

1. First 5090 rental (~20 min, <$0.50): FP8 vs BF16 GEMM benchmark, FLA GDN/KDA gradient check on sm_120, and SDPA attention backends.
   - `python3 rental/find_offers.py --dc` lists hosts. Rent one in the Vast console with your SSH key added.
   - `rental/remote.sh PORT USER@HOST` copies `bench/` over, runs [rental/bootstrap.sh](rental/bootstrap.sh) there, and pulls `results/` back.
2. Tokenizer (65,536-token BPE) and uint16 token shards in object storage.
3. A single-file trainer with every recipe component behind a flag, checked for correctness on Mac MPS.
4. Rung A baseline, then the data-mixture search, then the ladder ablations.
