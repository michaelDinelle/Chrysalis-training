# MiMo, MiniMax, Hy4, Nemotron, Laguna, and open pretraining data

This deep read was done on 2026-09-29.

## Part A: labs and models

### 1. Xiaomi MiMo-V2.6 (2026-09-22) and "MiMo-V3" (HySparse2)

**V2.6** is mostly a large RL release built on the V2.5 backbone. The V2.5 card says about 48T tokens, FP8 mixed precision and 3 MTP modules.

| | V2.6 Pro | V2.6 Flash |
|---|---|---|
| Size (total / active) | 1.02T / 42B | 309B / 15B |
| Layers | 70 (60 SWA + 10 global) | 48 (39 SWA + 9 global) |
| Experts | 384, top-8, no shared expert | 256, top-8 |

- **Pro details:** d=6144, 128 query / 8 KV heads, QK dim 192 / V dim 128. Layer 1 is global attention with a dense FFN.
- **Both models:** a 128-token SWA window, a learnable attention-sink bias, and a 5-layer DFlash-style drafter that predicts 7 tokens.
- **Not found:** V2.6's optimizer and token counts. The technical report PDF on HF redirects to a CDN that couldn't be fetched.

**HySparse2** ([arXiv 2609.26368](https://arxiv.org/abs/2609.26368)) is what press reports call the MiMo-V3 architecture.
- **YOCO-style split:**
  - A self-decoder (SWA + full attention) and a cross-decoder (full + token-level sparse attention).
  - The cross-decoder's KV is projected from the self-decoder's full-attention hidden states, so prefill can stop halfway.
- **Sparse selection:** 1,024 global tokens plus 128 forced local tokens. MQA with 64 query / 1 KV head, head dim 256.
- **Position encoding:** partial RoPE on SWA layers (64 dims, θ=1e4); no positional encoding (NoPE) on full and sparse layers.
- **Other components:**
  - Sigmoid output gates and per-head sink biases.
  - A simplified mHC.
  - 1 MTP layer during pretraining "to aid convergence".
- **Setup:**
  - 80B total / 3B active, 49 layers, d=2048, with 5 full-attention layers (the hybrid-SWA baseline needed 9).
  - About 500B tokens at 32K context with Muon and a WSD schedule (peak LR 1e-3), then 100B tokens at 256K.
- **Results:**
  - Roughly equal on general evals, and RULER-v2 +18.65 over hybrid SWA.
  - At 1M context: 5.02× fewer prefill FLOPs, and a 2.69 GB vs 12.09 GB KV cache.
- **Ablations:**
  - Token-level selection beats block-level by +6.57 RULER-v2.
  - KV Bridging made little difference at 290B total / 8B active on 1.8T tokens.

### 2. MiniMax M3

- **Date:** announced 2026-06-01, with the HF repo created 06-02. One source says 08-24.
- **config.json:**
  - 428B total / ~23B active, 60 layers, d=6144.
  - GQA with 64 query / 4 KV heads (head dim 128).
  - 128 experts, top-4 + 1 shared, with the first 3 layers dense and a sigmoid router.
  - Per-head QK-norm, partial RoPE (0.5, θ=5M), and no attention output gate.
- **MTP** is present (`num_mtp_modules`=7, `nextn`=1); how to read those two fields is unclear.
- **MiniMax Sparse Attention** (MSA, [arXiv 2606.13392](https://arxiv.org/abs/2606.13392)): block-sparse attention on top of GQA.
  - 128-token blocks: top-16 blocks per GQA group (2,048 KV tokens) plus the local block.
  - A small index branch is trained with LM loss plus a KL-alignment loss, with stop-gradient on its input. Without the stop-gradient they saw gradient-norm spikes and divergence.
  - Test model (109B total / 6B active, 3T tokens): training sparse from scratch, after a 40B-token indexer warmup, gives about the same loss as full attention, with 28.4× fewer attention FLOPs at 1M.
- **Data:** they claim a >100T-token pipeline with text, image and video mixed from step 0. No breakdown was published.
- **"MiniMax-H3" is not an LLM.** It's a 33.1B video + stereo-audio diffusion transformer (weights released 2026-08-03). The FlashInfer kernels are for its non-causal (bidirectional) attention.

### 3. Tencent Hy4 preview (2026-08-28)

- No technical report.
- 770B total / 49B active, 78 layers (1 dense + 77 MoE), with 256 routed experts + 1 shared, top-8.
- **Attention:** Gated DeepSeek Sparse Attention (indexer top-2048), plus IndexCache, which reuses sparse indices across layers.
- iHC identity hyper-connections with 4 residual streams, and 1 MTP layer. Apache-2.0.
- Token count, optimizer and precision are not disclosed.

### 4. NVIDIA Nemotron 3

**Super** (Mar 2026, 120B total / 12B active):
- **Architecture:**
  - 88 layers of Mamba-2 plus LatentMoE, with a few GQA attention "anchor" layers (32 query / 2 KV heads).
  - LatentMoE projects 4096 → 1024 latent, with 512 experts, top-22.
  - MTP: 2 shared-weight layers, loss weight 0.3.
- **All 25T tokens trained in NVFP4:**
  - 16-element blocks with E4M3 scales, 2D weight scaling, Hadamard transforms on the weight-gradient inputs, and stochastic rounding on gradients.
  - Kept in BF16: the last 15% of layers, attention/QKV, latent projections, MTP and embeddings. The Mamba output projection uses MXFP8.
  - Zero-gradient elements grew to 7% of the weights (underflow).
- **Optimizer and schedule:**
  - AdamW (0.9 / 0.95, weight decay 0.1) with a ~25M-token batch.
  - WSD: a 200B-token warmup to 4.5e-4, then minus-sqrt decay over the last 5T tokens to 4.5e-6.
- **Data curriculum:** 20T tokens of diverse data, then 5T of high-quality data.
- **Averaging recent checkpoints during the stable phase scored 2–4 points above the raw checkpoint.**

**Ultra** (2026-06-04, 550B total / 55B active):
- 108 layers, latent width 2048, top-22 routing, MTP loss weight 0.1.
- 20T tokens (15T + 5T), peak LR 2.5e-4. The NVFP4 vs BF16 loss gap is about 0.25–0.28%.
- **It diverged at about 8T tokens,** caused by accumulating output-layer gradients in BF16 instead of FP32. A second divergence at about 16T was handled by annealing early.

### 5. Poolside Laguna M.1 / XS.2 ([arXiv 2605.27605](https://arxiv.org/abs/2605.27605), May 2026)

- **Sizes:** M.1 is 225.8B total / 23.4B active; XS.2 is 33.4B total / 3B active (Apache-2.0).
- **Tokens:** over 30T at 4K context, then 32K → 128K (100B tokens each).
- **XS.2 architecture:**
  - SWA : global at 3:1 with a 512-token window and 8 KV heads.
  - Global layers use θ=500k with 50% partial RoPE and softplus per-head gates.
  - 256 experts, top-8, plus a shared expert.
- **Training:**
  - Muon throughout. WSD with a 1−√ decay over the last 30% (M.1 used cosine).
  - **Fitted learning-rate law:** lr* = 10^4.488 · N^−0.4639 · D^−0.2661, with √batch scaling. It was fit on MoEs with 0.3–2.2B active parameters and 30–480B tokens.
- **Data mix:** code 30.6%, web 25.2%, synthetic 25.4%, math 9%. The mixture was chosen by "AutoMixer": about 60 proxy runs (0.5B MoE, 60B tokens) plus a surrogate regressor.
- **Stability fixes:**
  - Moonlight-style LR/weight-decay scaling to stop expert collapse.
  - FP32 all-reduce for the LM head's gradients.

## Part B: open pretraining datasets (Sept 2026)

| Dataset (date) | Tokens | License | Best for | Small-scale evidence |
|---|---|---|---|---|
| ClimbMix (NVIDIA, 2025) | 400B | **CC BY-NC** | ≤1B models | nanochat, Mar 2026: GPT-2-level CORE in 2.02 h vs 2.75 h on FineWeb-Edu (~27% faster). Swaps to FineWeb, DCLM and OLMo data did worse |
| Nemotron-CC v2 + v2.1 | 6.6T + 2.5T (about 2.4T synthetic rephrases) | NVIDIA Data Agreement (gated) | Main web source | open-sci-ref (0.13–1.7B, ≤1T tokens): Nemotron-CC-HQ > DCLM > FineWeb-Edu (from a search snippet) |
| FinePhrase (HF, Mar 2026) | 486B synthetic | ODC-BY | Synthetic share of the mix | 1.2B model on 21B tokens: 17.18 vs DCLM 13.77, Nemotron-HQ-Synth 13.54, REWIRE 13.49. A 50/50 mix with real data beats all-synthetic |
| Ultra-FineWeb-L3 (May 2026) | 400B+ English | Apache-2.0, plus a no-verbatim-redistribution condition | Synthetic Q&A and rewrites | Claims it beats FinePhrase, FineWeb-Edu and DCLM; no numbers found |
| DCLM-baseline | 4T | CC-BY-4.0 | Mixing with synthetic data | Best real-data partner for FinePhrase |
| FineWeb-Edu | ~1.3T+ (through CC-2025-26) | ODC-BY | Baseline | — |
| FinePDFs-Edu | 350B+ (69 languages) | ODC-BY | Knowledge benchmarks (MMLU, ARC) | HF's tested mix: 50% FinePDFs-Edu / 30% DCLM / 20% FineWeb-Edu |
| UltraData-Math (Feb 2026) | L1 170B / L2 34B / L3 88B | Apache-2.0 | Math | 1.2B model on 100B tokens: +3.62 MATH500 and +3.34 GSM8K vs Nemotron-CC-Math |
| Nemotron-CC-Math-v1 | 133B (3+) / 52B (4+) | NVIDIA Open Data License | Math | 8B model: MATH 44.2 vs FineMath 34.6 |
| UltraData-Code (2026-09-07) | ~400B filtered + ~150B synthetic | Apache-2.0, plus each repo's own license | Code | 1B model on 10B tokens: +4.37 EvalPlus vs Stack-Edu, +4.46 vs SwallowCode-v2 |
| The Stack v3 (Jul 2026) | ~3.6T per the card (~4.9T per press) | ODC-BY plus per-file licenses | Raw whole-repo code | None |
| Nemotron Specialized-v1.2 (2026) | ~42B synthetic Q&A | CC-BY | Knowledge Q&A | SimpleQA 40.2 → 50.2 |

## Judgment for 100M–2B on one RTX 5090

- **Data matters more than architecture here.**
- **The final 20% of training:** weight up FinePDFs-Edu, UltraData-Math L3 and UltraData-Code, following Nemotron's 80/20 curriculum.
- **Techniques to adopt:**
  - Muon (with AdamW for embeddings and head).
  - WSD with 1−√ decay, plus checkpoint averaging.
  - QK-norm, a sigmoid-gated attention output with a sink bias, and partial RoPE.
  - FP8 linear layers.
- **Skip at this scale:**
  - MoE.
  - NVFP4 pretraining: it needs BF16 islands and runs into underflow and FP32-accumulation traps.
  - Sparse attention and Mamba hybrids, which are built for 256K–1M contexts.
- **Revisit 3:1 SWA/global** once we scale context.
- **Mixture search:** 100M-scale proxies are enough. AutoData ([arXiv 2609.19754](https://arxiv.org/abs/2609.19754)) used 125M proxies to select data from ClimbMix.

The data choice itself is settled in [07](07-data-and-license-decision.md): commercial-safe sources only.

## Unverified

- V2.6's pretraining details (the report couldn't be read).
- M3's release date, and what its MTP config fields mean.
- Hy4 (it has no report).
- The Stack v3's token count: the card and press disagree.
- Ultra-FineWeb-L3's numbers.
- The Nemotron-Pretraining-Code-v3 files appear to hold only commit IDs and file paths (8.2 GB for 173B tokens).
- open-sci-ref and the Stack v3 release date come from search snippets only.

## Sources

- https://sebastianraschka.com/blog/2026/mimo-v2-6-pro-architecture-training-notes.html
- https://mimo.mi.com/docs/en-US/updates/model
- https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL
- https://huggingface.co/XiaomiMiMo/MiMo-V2.5
- https://arxiv.org/abs/2609.26368
- https://www.minimax.io/blog/minimax-m3
- https://huggingface.co/MiniMaxAI/MiniMax-M3
- https://arxiv.org/abs/2606.13392
- https://www.tencent.com/tencent-releases-and-open-sources-tencent-hy4-preview/
- https://huggingface.co/tencent/Hy4-preview
- https://research.nvidia.com/labs/nemotron/Nemotron-3/
- https://arxiv.org/html/2604.12374v1
- https://arxiv.org/html/2606.15007
- https://arxiv.org/abs/2605.27605
- https://huggingface.co/datasets/nvidia/Nemotron-CC-v2
- https://huggingface.co/datasets/nvidia/Nemotron-CC-v2.1
- https://huggingface.co/datasets/nvidia/Nemotron-ClimbMix
- https://huggingface.co/datasets/nvidia/Nemotron-CC-Math-v1
- https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-Specialized-v1.2
- https://huggingface.co/datasets/HuggingFaceFW/finephrase
- https://arxiv.org/abs/2604.13977
- https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu
- https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
- https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0
- https://huggingface.co/datasets/openbmb/UltraData-Math
- https://huggingface.co/datasets/openbmb/UltraData-Code
- https://huggingface.co/datasets/openbmb/Ultra-FineWeb-L3
- https://huggingface.co/datasets/HuggingFaceCode/stack-v3-train
- https://arxiv.org/abs/2609.19754
- https://arxiv.org/html/2509.09009v1 (open-sci-ref, snippet only)
