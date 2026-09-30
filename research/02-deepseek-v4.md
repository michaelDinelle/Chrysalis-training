# DeepSeek V4 / V4.1: pretraining techniques

This deep read was done on 2026-09-29. The V4 model card has almost no technical detail. Everything below comes from:
- the V4 tech report (arXiv 2606.19348)
- the V4.1-Flash tech report (PDF on HF, Sept 2026)
- the mHC and Engram papers
- HF configs and code, and GitHub repos

## 1. Attention

- **CSA (V4):**
  - The KV of each group of 4 tokens is pooled into one entry (learned weights, overlapping windows).
  - A lightning indexer scores the compressed entries: 64 low-rank heads of dim 128, score = Σ w·ReLU(q·K).
  - The top 512 entries are kept (Flash), or 1024 (Pro).
- **HCA (V4):** 128:1 compression with dense attention over all compressed entries.
- **Both** add a 128-token sliding-window (SWA) branch and attention sinks.
- **V4-Flash hybrid ratio:** 2 SWA-only layers, then CSA and HCA alternating 1:1.
- **CSA2 (V4.1):**
  - CSA2 only, no HCA. The compressor is simpler, with 32 indexer heads and top-512 selection.
  - Layers share KV and selected indices, in three modes: Full, Reindex or Reuse.
  - The encoder uses 2:1 compression in groups of one Full layer + 5 Reuse layers. The decoder uses no compression (1:1) in groups of one Full/Reindex layer + 3 Reuse layers.
  - A hierarchical indexer is added only in post-training.
  - Sparse attention is trained from scratch at 64K. V4 instead used dense attention for its first 1T tokens.
- **Short context:** neither report claims a quality gain, only efficiency. By the reader's arithmetic, V4's CSA is effectively dense up to about 2K tokens (512 entries × 4).

## 2. mHC (manifold-constrained hyper-connections)

- **Design:** the residual stream is widened to 4 streams, X ∈ R^{4×d}, updated as X' = BX + C·F(AX).
  - A = σ(·) and C = 2σ(·).
  - B = Sinkhorn(exp B̃) with 20 iterations. This makes B doubly stochastic (on the Birkhoff polytope), so ‖B‖₂ ≤ 1.
- **Stability:** worst-case signal gain is about 3000 for plain hyper-connections vs about 1.6 for mHC.
- **Gains** (27B MoE, 4.14B active): loss −0.021; BBH +7.2; GSM8K +7.1.
- **Smaller scale:** the paper says the gain holds down to 3B (612M active). Those numbers appear only in a figure and were not verified.
- **Overhead:** 6.7% of training time, with fused kernels.
- **Single-Pass mHC (V4.1):** each block reuses the previous block's input-mixing coefficients (A_{l−1}). The report calls the loss "negligible".
  - This lets the Mega-mHC kernel halve activation I/O.
  - It is used for deployment only; pretraining keeps the multi-kernel version.

## 3. Engram (conditional n-gram memory)

- **Lookup:**
  - Token IDs are first mapped to canonical forms (e.g. lowercase).
  - Suffix n-grams are then hashed with multiplicative-XOR across 8 heads into prime-sized tables.
- **Fusion:** a gate σ(norm(h)·norm(W_K e)) scales W_V e, which is added to the residual stream.
- **V4.1 config:** 196B parameters in two modules at layers 1 and 14; n-grams of 2–4; FP8 tables; learning rate ×5.
- **Gains at 27B** (same total parameters, 3.8B active):
  - Loss 1.634→1.622; BBH +5.0; MATH +2.4.
  - Needle-in-a-haystack retrieval 84.2→97.0.
- **Scaling:**
  - The best split moves 20–25% of the sparse parameter budget from experts into Engram (a U-shaped curve).
  - Adding memory alone improves loss log-linearly.
- **Smallest test:** a 3B MoE (0.56B active, 100B tokens) went from loss 1.808 to 1.768 with a 1.6B-parameter table at layers 2 and 6.
- **Never tested** on a dense backbone or below about 0.5B active.

## 4. Optimizer

- **V4:**
  - Muon with momentum 0.95, Nesterov, weight decay 0.1.
  - Update RMS scaled by 0.18·√max(n,m), so AdamW's learning rate can be reused.
  - Newton–Schulz: 8 steps with (3.4445, −4.7750, 2.0315), then 2 steps with (2, −1.5, 0.5).
  - AdamW (0.9/0.95, ε=1e-20, weight decay 0.1) for embeddings, LM head, norms, and mHC biases/gates.
  - No QK-Clip; per-head Q/KV normalization is used instead.
- **V4.1:**
  - Head-wise Muon for Q and K.
  - Embeddings, LM head and Engram use momentum plus Sinkhorn row/column balancing (11 iterations, γ=0.18, no weight decay).
  - Both changes are claimed to beat the alternatives, with no numbers given.

## 5. Precision

- **Pretraining is mixed FP8.** No FP4 pretraining is described.
- **V4:** FP4 appears only in post-training quantization-aware training (QAT).
  - It covers MXFP4 expert weights and the indexer's Q/K path.
  - The FP4 weights dequantize losslessly to FP8.
- **V4.1:** adds QAT for an FP4 KV cache (E2M1 values with one E4M3 scale per 16 channels, NVFP4-style without the global scale).
- **Inconsistency:** the V4.1 introduction says FP4 KV is used "during training", but §2.4.4 says post-training.

## 6. MoE, MTP, normalization, positions, stability

- **MoE:** 1 shared expert plus 256 (Flash) or 384 (Pro, V4.1) routed experts, top-6.
  - Router scores use √softplus.
  - Load balancing without an auxiliary loss (bias update speed 0.001).
- **MTP:** depth 1 in V4, with loss weight 0.3 falling to 0.1. **V4.1 drops MTP from pretraining.**
- **Normalization and positions:** per-head Q/KV RMSNorm; RoPE on only 64 of 512 dims, plus reverse RoPE on the outputs.
- **Stability:**
  - SwiGLU is clamped at ±10.
  - "Anticipatory Routing" computes routing with slightly stale parameters, and switches on only when a loss spike is detected.

## 7. Data and schedule

- **V4:**
  - 32–33T tokens. Templated and batch-generated web text is filtered out.
  - Peak LR 2.7e-4 (Flash) or 2.0e-4 (Pro), 2000-step warmup, cosine decay to 10% at the end.
  - Sequence length grows 4K→16K→64K→1M.
- **V4.1:**
  - 45T multimodal tokens, text-only to multimodal at 7:1.
  - **Text generated by weaker models is dropped as "implicit duplication".** Synthetic data was explored but not used at scale.
  - Batch fixed at 100.6M tokens.
  - LR 2.6e-4 until 28T tokens, then cosine to 2.6e-5 by 40T, then held. Context extended to 1M from 34T.

## 8. Ablations

- The V4 and V4.1 reports publish almost no ablation numbers. V4 admits keeping "preliminarily validated components and tricks".
- The only small-scale numbers are in the mHC and Engram papers.

## Judgment for 100M–2B on one RTX 5090

### (a) Worth using

- The V4 Muon recipe plus head-wise Q/K.
- Try the Sinkhorn-balanced update for embeddings and LM head against Adam.
- QK-norm, attention sinks, SwiGLU clamping, and masking attention within each packed sample.
- A constant → cosine → hold learning-rate schedule.
- **mHC:** worth testing, but its evidence starts at 612M active. Without fused kernels at small width, expect overhead above 6.7% (the reader's estimate).
- **Engram:** the best lever for adding parameters without adding compute. A 1.6B-parameter BF16 table with its momentum and gradients (about 10–16 GB) fits.

### (b) Only matters at huge scale

CSA/HCA/CSA2 and their indexers, the V4.1 encoder–decoder split, FP4 KV and QAT, Anticipatory Routing, MTP and the speculative-decoding drafter, and multi-GPU expert-parallel kernels.

### (c) Custom kernels

DeepSeek open-sourced them, but none officially support sm_120.

- **FlashMLA:** SM100/SM103 only; the 2026-09-30 release dropped Hopper. Community SM120 PRs (#146, and #189, a port to older-style MMA instructions) were closed unmerged.
- **DeepGEMM:** main supports SM90/SM100 only, and Mega-mHC is SM100-only.
  - SM120 kernels exist only on the `nv_dev` branch.
  - That branch has open wrong-result bugs reported on an RTX 5090 D (#430, #433).
- **TileKernels** (mHC and Engram, written in TileLang): SM90/SM100 only.
  - A PR claiming it runs on the 5090 (#21) was closed unmerged.
  - It ships pure-PyTorch reference implementations in `tile_kernels/torch/`.
- **DeepSelect** (top-k kernel): the README does not say which GPU architectures it supports.
- **TileLang itself:** SM120 support is being added upstream (open PRs).
- **On the 5090,** plain PyTorch (torch.compile, SDPA) covers everything in (a).

## Sources

- https://fe-static.deepseek.com/chat/transparency/deepseek-V4-model-card-EN.pdf
- https://arxiv.org/pdf/2606.19348
- https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf
- https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash
- https://www.deepseek.com/en/news/deepseek-v4-1-flash/
- https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro
- https://arxiv.org/pdf/2512.24880 (mHC)
- https://arxiv.org/pdf/2601.07372 (Engram)
- https://github.com/deepseek-ai/FlashMLA
- https://github.com/deepseek-ai/DeepGEMM
- https://github.com/deepseek-ai/TileKernels
- https://github.com/deepseek-ai/DeepSelect
- https://github.com/deepseek-ai/Engram
