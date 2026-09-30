# Kimi K3 (Moonshot AI): pretraining techniques

This deep read was done on 2026-09-29 from the full report (v1 HTML and v2 PDF; the pretraining text is the same in both). The blog adds nothing technical. **NOT IN REPORT** marks gaps.

## 1. Attention

- **KDA (Kimi Delta Attention):**
  - State update: `S_t = (I − β_t k_t k_tᵀ) Diag(α_t) S_{t−1} + β_t k_t v_tᵀ`, and the output is `o_t = S_tᵀ q_t`.
  - q and k are `L2Norm(Swish(ShortConv(Wx)))`. v is `Swish(ShortConv(Wx))`, and β is `sigmoid(W_β x)`.
  - The decay logit is low-rank: `z = W↑W↓x + b_h`.
  - **New in K3:** `g = −5·sigmoid(e^{A_h} z)`, with `A_h` initialized to 0, and `α = e^g`. This keeps the inverse decay over a 16-token tile below e^80, which fits in BF16, so every tile can use tensor cores.
  - Output: `W_o[sigmoid(W_g x) ⊙ RMSNorm(o)]`, with a full-rank gate. 96 heads, head dim 128.
- **Hybrid layout:** 3 KDA layers + 1 Gated-MLA layer per block, plus a final MLA layer (69 + 24 = 93 layers).
  - The MLA layers use no position encoding (NoPE) and the same sigmoid output gate.
  - Flash-attention output stays in FP32 during training.
- **AttnRes:** each sublayer's input is a softmax mix over depth sources, with weights ∝ `exp(w_lᵀ RMSNorm(src))` where `w_l` is a learned vector.
  - **Block AttnRes** sources: the embedding, the completed-block sums, and the current block's partial sum.
  - K3 uses 12-layer blocks, which gives 9 sources.

## 2. MoE

- **Stable LatentMoE:** `y = Σ_{2 shared} E_j(x) + W↑·RMSNorm(Σ_{top-16} p_i E_i(W↓x))`.
  - Latent width is d/2. There are 896 routed experts (width 3072), and the first layer is dense.
  - The added RMSNorm "consistently improves validation loss". No numbers are given.
- **SiTU-GLU:** `[4·tanh(W_g x/4) ⊙ σ(W_g x)] ⊙ 25·tanh(W_u x/25)`.
  - Its output is bounded (|out| ≤ 100), and it matches SwiGLU near 0.
- **Router:** `s = sigmoid(W_r x)`.
  - The top-k are chosen on `s + b`, but the weights are `s / Σ_selected s`, so the bias never enters the weights.
- **Quantile Balancing** (no auxiliary loss):
  - Route the top-(k+1). The cutoff `α_i` is the (k+1)-th biased score.
  - Next-step bias: `b_j = −quantile_{1−k/n}(s_{:,j} − α)`, then mean-centred.
  - This is an exact dual step on the balanced-assignment LP, so there is no step size to tune.
  - At scale, the quantile is taken from a per-expert histogram (a few hundred to 1000 bins) with one all-reduce.

## 3. Optimizer

- **Muon** on matrix parameters, "following K2".
- **Per-Head Muon:** Newton–Schulz runs on each head's slice of the Q/K/V momentum.
  - This evens out update scale across heads.
  - The report claims it helps stability "at larger scales".
- K2's QK-Clip is kept but not restated. Weight decay is 0.1.
- **NOT IN REPORT:** LR, Newton–Schulz settings, update-RMS matching, momentum, and which parameters use AdamW.

## 4. Normalization, position, init, stability

- RMSNorm everywhere; KDA's q and k use L2Norm instead.
- No positional encoding: KDA's decay carries position. The only init given is `A_h = 0`.
- Stability measures:
  - SiTU caps and bounded decay
  - Latent RMSNorm and FP32 attention output
  - QK-Clip, and a vision encoder trained from scratch
- No z-loss or logit softcap is mentioned.

## 5. Precision

- **NOT IN REPORT:** the pretraining GEMM precision (BF16 implied).
- Activations are stored in block-wise FP8 and offloaded.
- MXFP4 expert weights and MXFP8 activations (quantization-aware training) are used in post-training only.

## 6. Data and schedule

- **NOT IN REPORT:** token count, batch size, peak LR, and mix proportions.
- Web, code, math and knowledge text plus vision data are mixed from step 0. The mix was chosen through small-model ablations.
- Knowledge and math data are rephrased the K2 way, with a fidelity check.
- **Schedule:** cosine with 1% warmup. **It beat WSD when each schedule got its own tuning.**
- **Context:** 8K→64K during pretraining, then 256K→1M during cooldown, using upsampled and synthetic long data.

## 7. Ablations and scaling

- **The "2.5× scaling efficiency over K2"** comes from fitted validation-loss-vs-FLOPs curves (axis ticks at 1e20 and 1e21).
  - It lumps architecture, data and retuned hyperparameters together.
  - It is **NOT broken down by component**, and there are no quantitative per-component ablations at any scale.
- **The AttnRes paper** ([arXiv 2603.15031](https://arxiv.org/pdf/2603.15031)) is a secondary source:
  - On KDA-hybrid MoE models with 194M–528M active parameters, Block AttnRes lowered validation loss by 0.020–0.026, about 1.25× compute.
  - Its pseudo-queries must be zero-initialized.

## 8. MTP

- One MTP layer in pretraining, later fine-tuned into an EAGLE-3 draft model.
- **NOT IN REPORT:** loss weight and effect on quality.

## Judgment for 100M–2B on one RTX 5090

### (a) Use

- **Block AttnRes:** zero-init, 2–4-layer blocks. It has the best small-scale evidence.
- **Sigmoid output gates** on attention.
- **SiTU-GLU:** free, and most useful with FP8.
- **Muon with per-head Newton–Schulz,** weight decay 0.1.
- **3:1 KDA/NoPE hybrid with `g_min = −5`:** the gain at ≤8K context is unproven; the main payoff is long context.
- **Quantile Balancing, if using MoE:** take the exact quantile with `torch.quantile` instead of a histogram.
- **Cosine schedule:** tune it separately if comparing against WSD.

### (b) Only matters at scale

LatentMoE with 896 experts, histogram-based QB, MoonEP, KDA context parallelism, FP8 activation offload, MXFP4 QAT, the 1M-context curriculum, MLA (use GQA instead), and MTP.

### (c) Kernels

- **KDA training:** `fla-org/flash-linear-attention` (Triton).
  - Use `chunk_kda(..., use_gate_in_kernel=True, safe_gate=True, lower_bound=-5)`, which has both forward and backward.
    - *Measured 2026-09-30:* `safe_gate=True` costs 7% dt_bias gradient precision on sm_120; Chrysalis computes the gate in fp32 and runs the full-precision kernel instead (RECIPE.md).
- **MoonshotAI/FlashKDA** (CUTLASS, supports sm120a) is **forward-only** in its public release.
  - FLA refuses to use it when gradients are enabled.
  - The report says Moonshot also uses it for training.
- **AttnRes:** `fla.ops.attnres.fused_attnres`, or plain PyTorch.
- **RTX 5090 risk:**
  - FLA issue #913 reports NaN gradients on Blackwell in the gated-delta backward pass. It was closed as stale, not fixed, and FLA has no sm_120 CI.
  - On the 5090, gradient-check `chunk_kda` against `fla.ops.kda.naive` first.
  - Whether KDA itself is affected is unverified.

## Sources

- https://arxiv.org/html/2607.24653v1
- https://arxiv.org/html/2607.24653v2
- https://arxiv.org/pdf/2607.24653
- https://www.kimi.ai/blog/kimi-k3
- https://huggingface.co/moonshotai/Kimi-K3
- https://github.com/MoonshotAI/FlashKDA
- https://github.com/fla-org/flash-linear-attention
- https://github.com/fla-org/flash-linear-attention/issues/913
- https://arxiv.org/pdf/2603.15031
