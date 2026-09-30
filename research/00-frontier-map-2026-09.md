# Open-weight frontier map (as of 2026-09-29)

**Method:** discovery searches came first: release timelines, Artificial Analysis, and searching by lab name. Only then were reports read. The deep reads are in 01–06. Sizes are given as total / active parameters.

## Releases

| Lab | Model | Date | Size | Notes |
|---|---|---|---|---|
| Moonshot | Kimi K3 | 2026-07-16 | 2.8T (104B active, per the report abstract) | KDA : Gated-MLA at 3:1, Block AttnRes, LatentMoE with 896 experts (top-16), Per-Head Muon, 1M context, natively multimodal. [arXiv 2607.24653](https://arxiv.org/html/2607.24653v1) |
| Alibaba | Qwen3.8-Max | 2026-08-12 (text weights) | 2.4T / 95B | |
| Alibaba | Qwen3.8-Flash / Flash-Next | 2026-08-26 | 125B / 6B, plus 51B of n-gram tables and a 4B MTP module | Described as an "early preview of the architecture used in Qwen4". [arXiv 2608.30320](https://arxiv.org/html/2608.30320) |
| Alibaba | Qwen3.8-27B | 2026 | 27B dense | Apache-2.0 |
| Alibaba | Qwen 4 | — | — | **Not released.** Announced at Apsara on 2026-09-22 as in training, in Max / Plus / Flash / 27B tiers |
| Zhipu (Z.ai) | GLM-5.2 | 2026-06 | 744B / 40B | Lineage of the GLM-5 report ([arXiv 2602.15763](https://arxiv.org/html/2602.15763)) |
| Zhipu | GLM-5.3 | 2026-08-14 | Same base as 5.2 (some sources say 753B) | All gains are from post-training |
| Zhipu | GLM-5.3-Flash | 2026-08-26 | 320B / 18B | New base model: KDA with MLA/DSA at 3:1 and no position encoding (NoPE), mHC, multimodal, trained on Chinese chips. MIT |
| DeepSeek | V4-Pro / V4-Flash | 2026-04-24 | 1.6T / 49B and 284B / 13B | CSA/HCA attention, mHC, Muon, FP8. [arXiv 2606.19348](https://arxiv.org/pdf/2606.19348) |
| DeepSeek | V4-Flash-Vision-Exp | 2026-08-21 | — | Experimental multimodal variant |
| DeepSeek | V4.1-Flash | 2026-09 | — | 45T multimodal tokens, CSA2 sparse attention trained from scratch at 64K, 196B Engram, Single-Pass mHC. Tech report PDF on HF |
| Xiaomi | MiMo-V2.6 Pro / Flash | 2026-09-22 | 1.02T / 42B and 309B / 15B | SWA : global hybrid (Pro has 60 SWA + 10 global layers), 128-token window, attention sinks. Mostly an RL release. The announced MiMo-V3 architecture is HySparse2 ([arXiv 2609.26368](https://arxiv.org/abs/2609.26368)) |
| MiniMax | M3 | Announced 2026-06-01 (one source says 08-24) | 428B / ~23B | MSA block-sparse attention ([arXiv 2606.13392](https://arxiv.org/abs/2606.13392)). The "MiniMax-H3" seen in FlashInfer PRs is a video/audio diffusion model, not a language model |
| Tencent | Hy4 preview | 2026-08-28 | 770B / 49B | Gated DSA + IndexCache, 4-stream hyper-connections. No report |
| NVIDIA | Nemotron 3 Super / Ultra | 2026-03 / 2026-06-04 | 120B / 12B and 550B / 55B | Mamba-2 hybrid, LatentMoE, NVFP4 pretraining, open data |
| Poolside | Laguna M.1 / XS.2 | 2026-05 | 225.8B / 23.4B and 33.4B / 3B | SWA at 3:1, Muon, a fitted LR scaling law. [arXiv 2605.27605](https://arxiv.org/abs/2605.27605) |
| AMD | Instella-MoE | 2026-09 | 16B / 2.8B | Fully open. [arXiv 2609.00791](https://arxiv.org/pdf/2609.00791) |
| Mistral | Small 4 | 2026-03 | 119B / 6.5B | MLA MoE |
| Sakana | Fugu Ultra v2.0 | 2026-09-11 | — | Not researched |
| Bilibili | Index-1.9B report | 2026-07 (the model itself is from 2024) | 1.9B | [arXiv 2607.09885](https://arxiv.org/abs/2607.09885) |

The top open-weight models on September 2026 leaderboards are Kimi K3, GLM-5.3 / 5.3-Flash, Qwen3.8, DeepSeek V4 and MiMo-V2.6. Exact index scores differ between sources and index versions.

## Small-scale references

- **modded-nanogpt:** record #92, "ANVIL2", 39.9 s on 8×H100, merged 2026-09-28 (details in 04).
- **nanochat time-to-GPT-2 leaderboard:** the best CORE is 0.2690, in 1.80 h on 8×H100 (2026-03-09, mean of 5 runs). The GPT-2 target is 0.256525.

## Where labs converged (mid/late 2026)

- **3:1 linear-attention hybrids:** GDN in Qwen, KDA in Kimi and GLM-5.3-Flash.
- **Sliding-window : global hybrids:** Poolside and Xiaomi.
- **Muon, split per head:** Kimi, GLM, Qwen, DeepSeek.
- **Sigmoid output gates** on attention.
- **Upgraded residual streams:** AttnRes, Gated Residual, mHC, iHC.
- **Hashed n-gram memory:** Engram at DeepSeek, n-gram embedding at Qwen, the speedrun's bigram/trigram table.
- **Sparse attention with indexers** for 256K–1M context.

## Sources

- https://www.thundercompute.com/blog/best-open-source-llms
- https://artificialanalysis.ai/articles/recent-open-weights-model-launches
- https://www.requesty.ai/blog/open-weight-frontier-august-2026-glm-qwen-hy4
- https://thenewstack.io/qwen38-flash-previews-qwen4/
- https://llm-stats.com/llm-updates
- https://www.scmp.com/tech/big-tech/article/3365433/zhipu-ai-shares-jump-viral-ox-alpha-model-revealed-glm-53-flash-chinese-chips
- https://www.deepseek.com/en/news/deepseek-v4-1-flash/
- https://github.com/karpathy/nanochat/blob/master/dev/LEADERBOARD.md
- https://github.com/KellerJordan/modded-nanogpt
