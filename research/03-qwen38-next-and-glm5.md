# Qwen3.8-Next (Qwen4 architecture preview) and GLM-5.x

This deep read was done on 2026-09-29. Qwen 4 itself is announced as in training (Apsara, 2026-09-22) and has not been released. Alibaba calls Qwen3.8-Flash-Next "an early preview of the architecture used in Qwen4".

## Part A: Qwen3.8-Flash-Next

Released 2026-08-26; architecture paper [arXiv 2608.30320](https://arxiv.org/html/2608.30320).

**Size:** 125B total parameters with 6B active per token. On top of that come 51B of n-gram tables kept in host RAM and a 4B MTP module. It has 48 layers, d=2560, and a 262K context.

### Attention

- **Layout:** 12 × (3 GDN layers + 1 full-attention layer).
  - **GDN layers:** 16 QK heads and 48 V heads of size 128, conv4, L2-normalized q/k, and a *sigmoid* output gate that beat SiLU "consistently".
  - **Full-attention layers:** 24 Q heads and 2 KV heads of size 256, partial RoPE on 64 dims, and a sigmoid output gate.
  - Zero-centred RMSNorm is used everywhere, with weight decay on the norm weights.
- **Ablation** (28 layers, 25B total / 3B active, 400B tokens at 4K + 80B at 32K), average score:

  | Attention | Score |
  |---|---|
  | Full attention | 49.87 |
  | SWA(128) hybrid | 51.15 |
  | **GDN hybrid** | **53.81** |

- **Removing positional encoding (NoPE)** in the full-attention layers looked identical during pretraining, but **after post-training it caused endless generation**. RoPE was kept.

### QSA (Qwen Sparse Attention)

Used only in 256K continued pretraining.
- A 4-head MQA indexer scores blocks of 4 mean-pooled tokens and selects the top 2048 tokens.
- The indexer is first KL-distilled from dense attention (1k steps, ~2B tokens), then trained jointly with the model (~200B tokens). The loss gap is about 1e-4.
- Speedup at 1M context: 7.6× on prefill and 4.9× on decode. Ablations ran at 35B total / 3B active.

### Gated Residual (GR)

- **Design:**
  - The residual stream becomes 4 branches, each with its own RMSNorm.
  - **Reads:** an elementwise sigmoid gate predicted from all branches (rank d/8).
  - **Writes:** a scalar gate 2σ(·).
  - GR replaces pre-norm. The branch-mixing matrix was dropped because it "adds little", which also saves one full read of the residual state per block.
- **GatedNorm,** the building block of GR (verified in the paper text, Eq. 29):

  `GatedNorm(u) = RMSNorm(u) ⊙ σ(W₂ · SiLU(W₁ · RMSNorm(u)))`, where W₁ and W₂ form a low-rank bottleneck.
- **Results:**
  - 25B total / 3B active, 560B tokens: loss 1.617→1.590; average 50.91→54.66. mHC-dynamic reached 1.594 / 54.47.
  - Widening the stream with static operators was worth 1.58 average points over pre-norm, and making reads and writes data-dependent added another 1.98.
  - The loss gap between static and dynamic mHC was only 0.002, yet the benchmark gap was substantial: loss understated the change.
  - At 28 layers, GR's loss (1.762) matches full Attention-Residuals. GatedNorm helped every residual variant.

### N-gram embedding

- **Design:**
  - Hashed 2- and 3-grams with 8 hash heads (from the config), feeding a 20M × 2560 table.
  - A single injection at layer 2; more layers gave no gain. It uses Engram-style contextual gating.
  - The table is trained with Adam and no weight decay.
- **Results:**
  - Adding it cut loss from 1.585 to 1.541.
  - More slots keep lowering loss (20× → 200× vocabulary size: 1.553→1.526), but **benchmark scores saturate**.
  - Trading experts for table slots at a fixed parameter count gave no benchmark gain.
  - The ablation scale is not stated, only "300 tokens per active parameter".

### MoE and MTP

- 512 experts: 10 routed + 1 shared, FFN width 640.
- Global-batch load balancing (aux weight 1e-3) and a normalized router init.
- One MTP layer, trained multi-step.

### Optimizer

- **Muon settings:**
  - Nesterov 0.95 with Polar-Express coefficients.
  - 8 Newton–Schulz steps, chosen because they give fewer gradient spikes.
  - Update scale 0.2·√max(A,B).
- **AdamW** is kept for embeddings, the LM head, the router (Muon destabilized it early), output gates, GR's low-rank weights, and vector parameters.
- **Per-head splitting:**
  - Splitting the fused QKV/GDN projections per head before orthogonalizing improved both loss and benchmarks.
  - Splitting gate/up gave a small benchmark gain.
- Gradient clip 0.5.

### Hyperparameters

- A refit scaling law pointed to a larger batch size and learning rate.
- **Batch size** (10.8B total / 0.89B active, 4T tokens): going from 12.6M to 25.2M lowered loss by 7.2e-3. Loss is flat above the optimum and steep below it.
- **Batch-size warmup gave no gain and cost 18.8% more steps,** so it was dropped.
- **New recipe** (156B total / 7B active, 419B tokens): η=1.76e-3 with an 8.4M batch beat the old recipe by 7.8e-3 loss and +4.1 average points.

### Stability

- **Stress test:** learning rate held constant at 2–4× the optimum (28 layers, 25B total / 3B active). A spike means loss more than 0.1 above the 201-step rolling median.

  | At 4× the optimal LR | Loss spikes per 10k steps |
  |---|---|
  | AdamW | 183 |
  | Muon | never hit the clip threshold |
  | Muon + Gated Residual | 0 |

- **GatedNorm alone** (AdamW at 3×) cut spikes from 32 to 3.2 per 10k steps.
- **Their explanation:** without a multiplicative gate, the network rescales itself by growing activation outliers.
- **Production:** the run had zero spikes and needed neither QK-clip nor SwiGLU-clip.

### Efficiency

- FlashQLA is 2–3× faster forward and about 2× faster backward than FLA's Triton kernels on Hopper.
- Storing the residual in FP8 halves its memory traffic.

## Part B: Z.ai GLM

There is no dedicated technical report for GLM-5.2, 5.3 or 5.3-Flash. All the model cards cite the February 2026 GLM-5 report ([arXiv 2602.15763](https://arxiv.org/html/2602.15763)).

### GLM-5 report (the lineage of 5.2 and 5.3)

- **Architecture:**
  - 744B total / 40B active, 78 layers.
  - MLA-256 (head dim 256, ⅓ fewer heads).
  - 256 experts, top-8 + 1 shared, plus 3 dense layers.
- **Optimizer:** Muon plus "Muon Split", which orthogonalizes the MLA up-projections per head. This closed MLA's gap to GQA-8 and kept attention logits stable without clipping.
- **Schedule:** cosine decay with batch-size warmup. LR 0→2e-4→4e-5, then 4e-5→1e-5 during mid-training.
- **Data:** 27T pretraining tokens + 1T at 32K + 500B at 128K + 50B at 200K, for 28.5T in total.
- **DSA** was added through continued pretraining: 1k steps of indexer warmup at LR 5e-3, then 20B tokens of sparse adaptation.
- **MTP:** 3 steps with shared parameters.
- **Conversion study** (GLM-9B, 190B tokens at 64K, 1:1 hybrids):
  - SWA and GDN lose retrieval; for GDN, RULER@128K dropped from 75.3 to 64.0.
  - DSA was near lossless (tested on GLM-4.7-Flash with 150B tokens).

### GLM-5.2 (June)

- The same architecture plus IndexShare: one indexer shared per 4 DSA layers, starting from 128K mid-training. This cut FLOPs 2.9× at 1M context.
- MTP gained index/KV sharing, rejection sampling and a TV loss. Acceptance length went from 4.56 to 5.47.

### GLM-5.3

The same base model as 5.2; all gains are from post-training.

### GLM-5.3-Flash: a new base model

- 320B total / 18B active, 45 layers.
- **Attention:** 34 KDA (Kimi Delta Attention) layers plus 11 MLA/DSA layers (one every 4th layer), with no positional encoding (NoPE).
- **IndexPool:** 4 indexer keys pooled into 1 with learned weights.
- **Other components:**
  - mHC with 4 streams (20 Sinkhorn iterations).
  - 288 experts, top-8 + 1 shared, with a sigmoid router and no auxiliary loss.
  - SwiGLU clamped at 10, and one MTP layer.
- **Data:** 30T multimodal tokens.
- **Not disclosed:** optimizer, schedule and precision.

## Judgment for 100M–2B on one RTX 5090

### (a) Use now, in plain PyTorch

- **Muon, configured the way both labs do it:**
  - Per-head QKV and gate/up splits before orthogonalizing.
  - AdamW on embeddings, head, gates and vectors.
  - RMS-matched update scaling.
  - The many small split matrices make the optimizer step launch-bound, so compile it or capture it in a CUDA graph.
- **No batch-size warmup;** push batch size and LR up.
- **Sigmoid output gates, zero-centred RMSNorm, and partial RoPE** in the full-attention layers.
- **Try GatedNorm first.** Treat Gated Residual as an ablation: it quadruples residual memory traffic and is slow without fused kernels.
- **Stability screen:** the constant-high-LR stress test.
- **N-gram embedding is the most promising small-scale lever.**
  - It adds parameters without adding FLOPs, and fits in VRAM or host RAM with sparse Adam.
  - Expect loss gains larger than benchmark gains.
- **Judge on benchmarks, not loss alone.** N-gram table size, sparse GR reads and NoPE all looked fine on loss but weren't.

### (b) Only pays off at large scale or long context

- QSA, DSA, IndexShare and IndexPool, whose gains start around 64K context.
- MTP, which is mainly for speculative decoding; neither lab showed a small-scale ablation.
- Ultra-sparse MoE with global balancing, mHC, FP8 residual storage, host prefetch, and distributed Muon.

### (c) Needs custom kernels

- **GDN and KDA** need FLA's Triton kernels (MIT license). A FlashKDA CUDA training backend is still an open PR (#1112).
- **FLA on sm_120:**
  - FLA has treated sm_120 as Blackwell since June (PR #940).
  - Issue #913 reports GDN backward failures on Blackwell with FLA 0.5.x: misaligned-address errors and silent NaN gradients, including on an RTX PRO 6000 (sm_120).
  - It was closed as stale, not fixed, and users pinned FLA 0.4.2.
  - Gradient-check against the recurrent reference before trusting it.
- **FlashQLA (MIT):** it lists SM120 support, but its v0.1.2 SM120 path is forward-only and bf16-only, so it gives no training speedup on a 5090.
- **QSA and GR fused kernels** are not in Qwen's release repo.
- **Whether to use GDN at all:** its speed advantage is small at ≤4K context. Adopt it only if our own ablation shows a quality gain.

## Unverified or undisclosed

- **Qwen:** pretraining token count, precision, and LR-schedule shape.
- **GLM:** GLM-5 pretraining precision, and the whole GLM-5.3-Flash recipe.
- **Ablation scales:** for the n-gram and Muon-Split ablations.
- **The "KDA" name** appears only in the config and transformers code; the blog just says "linear".
- **"Qwen 4 is in training"** comes from search snippets and press, not a primary Alibaba source that we read.

## Sources

- https://arxiv.org/html/2608.30320
- https://huggingface.co/Qwen/Qwen3.8-Flash-Next (README.md, config.json)
- https://qwen.ai/blog?id=qwen3.8-flash-next
- https://qwen.ai/blog?id=flashqla
- https://github.com/QwenLM/Qwen3.8-Flash-Next
- https://github.com/QwenLM/FlashQLA
- https://thenewstack.io/qwen38-flash-previews-qwen4/
- https://github.com/fla-org/flash-linear-attention (README, INSTALL.md; issues #913 and #999; PRs #940, #1094, #1112, #1239)
- https://huggingface.co/zai-org/GLM-5.3-Flash
- https://huggingface.co/zai-org/GLM-5.3
- https://huggingface.co/zai-org/GLM-5.2 (README + config.json for each)
- https://github.com/zai-org/GLM-5
- https://z.ai/blog/glm-5.3-flash
- https://z.ai/blog/glm-5.2
- https://arxiv.org/html/2602.15763
- https://github.com/huggingface/transformers/blob/main/src/transformers/models/glm5_next/modular_glm5_next.py
