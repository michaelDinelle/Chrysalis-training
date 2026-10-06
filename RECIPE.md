# Recipe v0 (2026-09-29)

**Locked recipe (2026-10-02): Chrysalis 4.** It is v0 below as screened, plus five changes; the evidence is in
[research/10-next-run.md](research/10-next-run.md) and [research/11-chrysalis-4.md](research/11-chrysalis-4.md):
- **MoME memory instead of Engram, at the MoME paper's settings.** One row per token (`mome_rows` = vocabulary) and table
  LR 0.2 (`--table-lr`).
- **Depth growth from 8 to 12 layers at 50%** (`--grow-at 0.5`), at **LR 0.004**.
- **Token superposition.** Bags of 8 tokens for the first 20% of steps (`--tst-frac 0.2 --tst-bag 8`), with MoME
  reading the mean of each bag's rows, so it trains through the bags.
- **Data pools sized so that no source is read more than once.** Bags read 2.4× the positions' text.
- **The decay stays 25%:** a 50% decay starts at the growth and screened worse. **No NVFP4 for now:** at most 3% faster
  on our shapes, and the 5090 has no hardware stochastic rounding.

This is a draft built from the research in [research/](research/). Anything marked **ablate** is tested on the size ladder before it becomes a default.

Evidence pointers:
- [01] Kimi K3
- [02] DeepSeek V4 / V4.1
- [03] Qwen3.8-Next and GLM-5
- [04] small-scale evidence
- [05] other labs and open data
- [06] 5090 kernels
- [07] data decision
- [08] hardware

## Success criteria

- **Headline.** Primary metric is CORE (the DCLM 22-task ensemble that nanochat uses), measured at the 1536×24 shape.
  - The number to beat is nanochat's best, **0.2690**: 8×H100 for 1.80 h, about 14.4 H100-hours. My estimate is that this equals roughly 1–2 days on one 5090.
  - A win means higher CORE at equal or lower compute.
- **Every ablation reports benchmarks, not only loss** [03].
- **Report gains as compute multipliers** across at least three ladder rungs. A technique counts only if its multiplier holds or grows with model size.

## Size ladder

These apply to every rung:
- head_dim 128
- Layers in groups of 4: [GDN, GDN, GDN, full attention]
- Sequence length 4096
- Vocabulary 65,536, so token IDs fit in uint16
- Untied embeddings

| Rung | d_model | Layers | Heads | d_ff | Non-embedding params | Tokens (20×) | Est. time on 5090 (FP8) | Est. cost at $0.42/h |
|---|---|---|---|---|---|---|---|---|
| A | 512 | 8 | 4 | 1408 | 26M | 0.5B | ~40 min | $0.30 |
| B | 768 | 12 | 6 | 2048 | 85M | 1.7B | ~3.5 h | $1.50 |
| C | 1024 | 16 | 8 | 2816 | 206M | 4.1B | ~12 h | $5 |
| D | 1280 | 20 | 10 | 3456 | 397M | 7.9B | ~1.7 days | $17 |
| **E** | **1536** | **24** | **12** | **4096** | **680M** | **13.6B** | **~3.5–5 days** | **$35–50** |
| F | 2048 | 24 | 16 | 5504 | 1.21B | 24B | ~2 weeks | $145 |

How the estimates were made:
- **Parameter counts** assume standard attention plus SwiGLU. GDN layers and gates will shift them by about ±10%.
- **Times** assume about 170 TFLOPS effective: FP8, minus overhead from the new components. Puro-2B measured 238 TFLOPS per 5090 [06].
- **FLOPs** count the LM head and attention, not just 6N.
- Replace all of these with measured numbers after the first rental.

How each rung is used:
- **A–C** are the everyday ablation loop: about $9 and about a day for all three.
- **D** is for finalists only.
- **E** is the flagship. It has the same shape as nanochat d24.
- **F** is the ceiling. It fits in 32 GB, but is faster on a rented 8×H100 node.

## Defaults

### Optimizer [02][03][04]

- **Muon on hidden matrices.**
  - Split Q/K/V (and gate/up) per head before Newton–Schulz. Qwen measured better loss and benchmarks from this; Kimi (Per-Head Muon), GLM (Muon Split) and DeepSeek V4.1 (head-wise Q/K) all do it.
  - Nesterov momentum 0.95.
  - Newton–Schulz uses the DeepSeek V4 schedule: 8 steps with (3.4445, −4.7750, 2.0315), then 2 steps with (2, −1.5, 0.5). Qwen instead uses Polar Express coefficients for 8 steps; comparing the two is a low-priority ablation.
  - The update is scaled by 0.18–0.2·√max(m, n), so Muon can share AdamW's learning rate.
- **Weight decay.**
  - 0.1, cautious, with per-step decay ∝ λ·η_t²/η_max [04].
  - This is the most sensitive knob, so sweep it.
- **AdamW (β 0.9/0.95)** for embeddings, LM head, norms, gates and scalars.
- **N-gram tables** use Adam with no weight decay and LR ×5 [02].
- **Gradient clipping** at 0.5 [03].
- **Starting LR.**
  - Poolside's law, lr* = 10^4.488 · N^−0.4639 · D^−0.2661. It was fit on MoEs with 0.3–2.2B active parameters [05].
  - Scale LR ∝ √batch, then re-sweep on rungs A–C.
- **Expected gains are modest.**
  - Muon beats tuned AdamW by 1.4× at 130M but only 1.1× at 1.2B [04].
  - Its bigger value is stability. In Qwen's test at 4× the optimal LR, AdamW had 183 loss spikes per 10k steps and Muon had none [03].

### Architecture

- **Attention group: 3 × Gated DeltaNet (GDN) + 1 × full attention.**
  - Qwen3.8-Next measured 53.81 for this hybrid, against 49.87 for all-full attention and 51.15 for a sliding-window hybrid (25B total / 3B active, 4K context) [03].
  - Kimi K3 and GLM-5.3-Flash use the same 3:1 layout with KDA [01][03].
  - **Cleared on the 5090 (2026-09-30):** FLA 0.5.2's GDN and KDA kernels match the fp32 reference (~4e-3 relative error on outputs and all gradients), including packed documents, with no NaNs and bitwise-repeatable results ([results/2026-09-30_0358_NVIDIA_GeForce_RTX_5090](results/2026-09-30_0358_NVIDIA_GeForce_RTX_5090/fla_gradcheck.txt)). FLA issue #913 did not reproduce.
  - **KDA gate:** FLA's `safe_gate=True` fast mode (bounded gate, M=16 tensor-core path) costs gate-parameter gradient precision: dt_bias 7%, A_log 1.5–2% off, whether the gate is fused in-kernel or computed by us (measured 2026-09-30). Chrysalis computes the gate in fp32 PyTorch (fused by torch.compile) and calls the full-precision kernel: every gradient within 0.6% of fp32 (`bench/fla_gradcheck.py`).
  - The fallback, if needed later, is sliding-window (128–512 token window) : global at 3:1 [05].
- **GDN layers** [03]:
  - head_dim 128, a width-4 convolution, and L2-normalized q/k.
  - Sigmoid output gate, which beat SiLU in Qwen's tests.
- **Full-attention layers:**
  - GQA with 2 KV heads and head_dim 128.
  - RoPE on half the dims, QK-norm, a sigmoid output gate, and an attention sink.
  - **Never NoPE.** Qwen saw endless generation after post-training [03].
- **Normalization** [03]:
  - Zero-centred RMSNorm, with weight decay on the norm weights.
  - GatedNorm: `GatedNorm(u) = RMSNorm(u) ⊙ σ(W₂·SiLU(W₁·RMSNorm(u)))`, where W₁ and W₂ are low-rank. It cut loss spikes from 32 to 3.2 per 10k steps (AdamW at 3× LR).
- **MLP:** SwiGLU with d_ff ≈ 8/3·d, clamped to ±10 [02][03].
- **Embeddings and head:**
  - Untied embeddings and a logit softcap [04].
  - Our own BPE tokenizer with a 65,536-token vocabulary.
- **Attention masking:** attention is masked within documents in packed sequences [02][04].
- **No MTP in pretraining.**
  - DeepSeek V4.1 dropped it, and a 1.4B test found no gain [02][04].
  - It can be added later as a speculative-decoding head.

### Schedule [01][03][04][05]

- **WSD:** warmup, a stable phase, then a 1−√ decay over the last 20–30%.
  - Kimi reports cosine beat WSD when each was tuned separately [01]; that's an optional ablation.
- **Fixed batch size**, with no batch-size warmup. Qwen found warmup cost 18.8% more steps for no gain [03].
  - Use a bigger batch and LR than old rules of thumb suggest.
- **Checkpoint averaging** or a tail EMA at the end. Nemotron got +2–4 points from it [05].
- **Sequence length 4096.** Only one layer in four pays the quadratic attention cost.

### Precision [05][06]

- **BF16 baseline first**, then FP8 GEMMs through cuBLASLt or Transformer Engine blockwise scaling.
  - **Measured on our 5090** ([results/2026-09-30_0358_NVIDIA_GeForce_RTX_5090](results/2026-09-30_0358_NVIDIA_GeForce_RTX_5090/gemm_bench.txt)): BF16 GEMMs run at 205–229 TFLOPS, sustained 213 at the 575 W power limit. FP8 with tensorwise scaling runs 435–625 TFLOPS, **2.0–2.9× BF16** at ladder shapes. Rowwise scaling is 1.7–2.0×, and fast accumulation makes no difference.
  - Puro-2B measured 1.36× end-to-end [06]; the non-GEMM work limits the end-to-end gain.
- **Keep the LM head's gradient accumulation in FP32.** Nemotron Ultra diverged from accumulating it in BF16 [05].
- **No FP4/NVFP4** during the 5090 phase.

### Data: commercial-safe only [07]

- **Web:** Nemotron-CC v2 High-Quality (plus the High-Quality-Synthetic and Diverse-QA subsets) and DCLM-baseline.
- **Synthetic:** up to about 50% rephrased data (FinePhrase, ODC-BY) [05].
- **Decay phase** (last ~20%): weight up FinePDFs-Edu, UltraData-Math L3 and UltraData-Code [05].
- **Mixture weights:** found by a search on rung-A proxy models, about 20–30 runs, $6–10 and a day.

## Ablations (run on A→C; finalists on D)

1. **Residual stream.** Compare three designs:
   - **Block AttnRes** [01]: 4-layer blocks matching one attention group, zero-initialized pseudo-queries. Its paper measured −0.020 to −0.026 loss at 194–528M active parameters, about 1.25× compute.
   - **Gated Residual** [03]: Qwen's 4-branch design.
   - **mHC** [02]: DeepSeek's design; 6.7% overhead even with fused kernels.
2. **Engram-style hashed n-gram memory.**
   - Design: 2- and 3-grams, 8 hash heads, injected at layer 2 through a contextual gate.
   - Starting size: about 1M rows × 512, roughly 5 GB with Adam state.
   - Smallest published evidence: a 3B MoE with 0.56B active, where loss went from 1.808 to 1.768 [02]. It has never been tested on a dense model or below 0.5B active.
   - Judge it on benchmarks, not loss [03].
3. **Attention output gates on vs off.**
   - Kimi, Qwen, MiMo and Instella use them.
   - The 1.4B test dropped them [04][05].
4. **GDN vs KDA** [01][03].
5. **Optional:**
   - Cosine vs WSD.
   - SiTU-GLU vs clamped SwiGLU, if FP8 training turns out unstable [01].

## Deferred to the cluster phase (build the hooks, don't train them on the 5090)

- MoE, with a sigmoid router, auxiliary-loss-free or Quantile Balancing, and 1 shared expert [01].
- Sparse attention (DSA, CSA2, QSA, MSA) and context extension.
- MTP for speculative decoding.
- NVFP4.
- Distributed Muon.
- Fused mHC kernels.

On one 32 GB card, spend spare memory on the n-gram table rather than on experts.

## Kernels [06]

- **Libraries:**
  - **GEMMs:** cuBLASLt, via `torch.mm`, `torch._scaled_mm` or Transformer Engine.
  - **Attention:** behind one call site. cuDNN or SDPA's flash backend on the 5090. They measured a tie: 175–195 TFLOPS forward and 171–182 forward+backward, causal, head_dim 128. The efficient backend is 2–3.5× slower ([results/2026-09-30_0358_NVIDIA_GeForce_RTX_5090](results/2026-09-30_0358_NVIDIA_GeForce_RTX_5090/attn_bench.txt)); FA3 on H100; FA4 or cuDNN on B200.
  - **Everything else:** `torch.compile(fullgraph=True)`, CUDA graphs, and a compiled optimizer.
- **Custom kernels.** Write these in Triton first, since it is portable. Use CuTe or CUDA only where Triton falls short, built per architecture behind one interface, each with a PyTorch reference and a numerics test.
  1. ~~GDN chunked forward/backward for sm_120~~: not needed, because FLA passed on the 5090. Its fwd+bwd at B=4, T=4096, H=12 takes 2.4 ms for GDN and 4.7 ms for KDA, versus 4.1 ms for cuDNN attention at the same size.
  2. Batched per-head Newton–Schulz. The optimizer does many small matmuls, so it is limited by kernel launch overhead.
  3. Fused n-gram hash + gather + gate, plus sparse Adam.
  4. Fused linear + cross-entropy, or take Liger's or QuACK's.
  5. Fused GatedNorm + QK-norm + RoPE + FP8 quantize.
- **Metal kernels, for decoding and checkpoint scoring on a Mac** (approved by the user: decoding 2026-09-30, scoring
  2026-10-02): Triton can't target Apple GPUs, and a compiled PyTorch decoding step there is bound by its ~570 GPU
  dispatches per token, not by memory. Hand-written Metal ([kernels/metal.py](kernels/metal.py), via
  `torch.mps.compile_shader`), each op opaque to torch.compile, each with the model's PyTorch path as its reference and
  a numerics test ([tests/test_metal.py](tests/test_metal.py)). Measured on the M4 Max, 635M model: the MoE (router,
  chosen and shared experts, weights read in place) and full attention over only the cached keys (split over
  threadgroups) and the Gated DeltaNet step took decoding from 300 to 495 tokens/s. Scoring (eval/core.py, which
  eval/follow.py runs on each checkpoint during training): the delta-rule recurrence over a pack and the experts' mix,
  both bitwise equal to the PyTorch ops they replace, plus each question's shared prompt run once and the LM head on
  scored rows only, took a 500-per-task CORE scoring of Chrysalis 4 from ~2 h 20 min to 19.3 min, within 4.8 GB. A Metal
  GatedNorm was slower than Inductor's fused version (one threadgroup, a dependent chain) and was dropped.
- **Measured for Chrysalis 6 (2026-10-05, sm_120, shared GPU, interleaved ratios):**
  - The attention sink's exact gradient costs nothing: FA2's backward, given the post-sink output, adds the
    log-sum-exp term torch's `varlen_attn` drops (`_SinkAttn`). It calls torch 2.14's `torch_attn._varlen_attn` and
    `_varlen_attn_backward` directly, so re-check it on any torch upgrade.
  - A Triton varlen GQA attention (Triton's tutorial kernel, adapted) matches FA2 forward but runs its backward at
    1.34–1.39× FA2's time. A fused 256-wide-value pass (DCMHA) runs at 1.65–2.1×.
  - MXFP8 expert GEMMs via Triton's `tl.dot_scaled` (sm_120's block-scaled `mma.sync`): `torch._scaled_grouped_mm`
    rejects sm_120 and torchao 0.18's MXFP8 MoE needs sm_100. The MoE layer runs at 0.91× bf16's time from 768 wide.
  - Gated DeltaNet-2: FLA 0.5.2's kernels take 2.75× GDN's time; our rewrite of its backward reaches 1.63×. The floor
    is the extra fp32 per-channel decay and gate bytes, and Triton spilled registers on every fused design.
- **Why not hand-write everything:**
  - Libraries already reach 90–100% of the 5090's peak. cuBLAS BF16 measured 233–240 TFLOPS against a 209.5 spec, and cuDNN SDPA's forward pass reached 97% of theoretical.
  - The three GPU generations use incompatible tensor-core instructions: `mma.sync` on sm_120, `wgmma` on sm_90, `tcgen05` with TMEM on sm_100.
  - Shared memory per block is 99 KB on the 5090 versus 227 KB on the datacenter cards.
  - The current modded-nanogpt record uses no CUDA C++ at all.
  - The realistic target is 60–75% MFU.
- **Stack:**
  - PyTorch 2.14 (cu130), CUDA ≥ 12.8, Triton 3.8, Transformer Engine 2.19.
  - FLA 0.5.x, pinned. After issue #913, some users pinned 0.4.2.

## First rental checklist: done 2026-09-30 ([results/2026-09-30_0358_NVIDIA_GeForce_RTX_5090](results/2026-09-30_0358_NVIDIA_GeForce_RTX_5090/), about 30 min on the Alberta datacenter host)

1. Measure BF16 vs FP8 (tensorwise and MXFP8) GEMM TFLOPS at the ladder's matrix shapes.
2. Gradient-check FLA's `chunk_gated_delta_rule` and `chunk_kda` forward and backward against the naive recurrent reference, in bf16, at ladder shapes.
3. Compare cuDNN SDPA with FA2 and FA4-sm120 for the full-attention layers.
