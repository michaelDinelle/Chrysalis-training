# Roadmap

Build order for Project Chrysalis. Every item comes from the research in [research/](research/) or the 5090 measurements in [results/](results/).

Legend: ✅ done · ▶ in progress · ☐ next

## Path to a trained model (as of 2026-09-30 05:25 UTC)

GPU wall-clock on one RTX 5090. Throughput is measured for rungs A (243k tok/s) and C (89k tok/s); B, D and E are estimates until measured.

| # | Step | GPU time | Output |
|---|---|---|---|
| 1 | Finish the LR sweep, GPT-2 harness validation, and tokenizing the new data | ~30 min | Peak LR; confirmation that our CORE numbers compare with nanochat's |
| 2 | Rung A baseline at full length (0.57B tokens) on the current mix, then CORE | ~1 h | First trained model and a reference CORE score |
| 3 | Data mixture search: ~20 rung-A proxy runs over the 9 sources | ~3 h | Data mix |
| 4 | Ablation screen at rung A: AttnRes, Engram, KDA vs GDN, no attention gate, MoE, MTP | ~4–5 h | Surviving techniques |
| 5 | Confirm at rung B: baseline vs the winners combined | ~6–8 h | Scale check at the second rung |
| 6 | Confirm at rung C: baseline vs the full recipe | ~26 h | Third rung; a technique counts only if its gain holds across A, B and C |
| 7 | Flagship: rung D compute-optimal (≈ nanochat's best compute) or the E shape at that compute, then full CORE | ~40 h | **The trained model**, scored against nanochat's best (0.2690) |
| 8 | RLVR (§9) from the trained model and from three smaller shapes; the batched sampler and RL loop are built and tested first on the first full run's checkpoint | measured once the sampler runs | A reasoning model, and the base size at which RLVR starts to pay |

In parallel with steps 2–4, without needing the GPU: the MoE block, the MTP head, FP8 for K1's head GEMMs, and measured D/E throughput.

## 0. Foundations ✅

- ✅ Frontier survey (research/00–08): Kimi K3, Qwen3.8-Next (the Qwen4 preview), GLM-5.x, DeepSeek V4/V4.1, MiMo-V2.6, MiniMax M3, Hy4, Nemotron 3, Laguna, Instella-MoE, the speedrun, and open data.
- ✅ 5090 validation ([results/2026-09-30…](results/2026-09-30_0358_NVIDIA_GeForce_RTX_5090/)):
  - FLA's GDN and KDA kernels pass the gradient check on sm_120.
  - FP8 GEMMs run 2.0–2.9× faster than BF16.
  - cuDNN and flash attention tie at ~180 TFLOPS.

## 1. Data ✅ (except Nemotron-CC and the mixture search)

Code: [prep/data.py](prep/data.py). Runs on the box.

- ✅ **Tokenizer** ([tokenizer/tokenizer.json](tokenizer/tokenizer.json)): byte-level BPE, 65,536 tokens, digits split one at a time. Trained on a 3 GB mix: web 40%, rephrased 20%, PDFs 15%, math 10%, code 15%.
  - Held-out bytes/token: DCLM 4.27, FinePhrase 4.98, FinePDFs 4.44, code 3.83, math 3.05.
- ✅ **Token shards** (uint16, `<|bos|>`-separated, one held-out validation file per source), 5B tokens in total:

  | Source | Tokens |
  |---|---|
  | DCLM-baseline | 2B |
  | FinePhrase rephrases | 1B |
  | FinePDFs-Edu | 1B |
  | UltraData-Math L3 | 0.5B |
  | UltraData-Code L3 | 0.5B |

- ▶ **Ungated additions** (the user declined Nemotron-CC's contact-info gate, 2026-09-30):
  - `ew_hq`: our own top ~15% of Essential-Web v1.0 (ODC-BY), filtered on its per-document labels, 2B tokens.
  - `ufw_qa` and `ufw_style`: Ultra-FineWeb-L3 English Q&A and multi-style rewrites (Apache-2.0, no reposting), 1B each.
  - `nemo_spec`: Nemotron-Pretraining-Specialized-v1.2 knowledge Q&A (CC-BY, ungated), 0.5B.
  - The Nemotron-CC v2.1 entries stay in prep/data.py but are unused.
- ✅ **Loader** ([chrysalis/data.py](chrysalis/data.py)):
  - Weighted sampling across sources.
  - Packing into 4096-token rows, with document boundaries turned into `cu_seqlens` (varlen GDN) and a document mask (attention).
  - Deterministic and resumable: offsets and RNG state are saved in checkpoints.
- ☐ **Mixture search:**
  - About 25 rung-A proxy runs over source weights.
  - A regression surrogate picks the mix, as Laguna's AutoMixer and NVIDIA's CLIMB do.
  - Judged on the eval proxy set (§6), not loss alone.

## 2. Model: `chrysalis/model.py`

Every component sits behind a config flag and has a PyTorch reference test.

- ✅ **Backbone** ([chrysalis/model.py](chrysalis/model.py)). tests/test_model.py proves zero cross-document leakage: document B's logits are bitwise unchanged when document A changes.
  - Groups of `[GDN, GDN, GDN, full attention]` (Qwen3.8-Next measured 53.8 vs 49.9 for all-full attention).
  - Zero-centred RMSNorm with weight decay on the norm weights.
  - SwiGLU clamped at ±10.
  - Untied embeddings and a logit softcap.
- ✅ **Full attention:**
  - GQA with 2 KV heads, head_dim 128.
  - RoPE on half the dims (never NoPE: Qwen saw endless generation after post-training).
  - QK-norm, a sigmoid output gate, and an attention sink.
  - Document masking via `torch.nn.attention.varlen.varlen_attn` (flash). The sink uses its log-sum-exp output: `out · σ(lse − s)`.
- ✅ **GDN:**
  - FLA `chunk_gated_delta_rule` with `cu_seqlens`, a width-4 short convolution, L2-normalized q/k, and a sigmoid output gate.
  - **KDA variant:** Kimi's gate is computed in fp32 PyTorch with the full-precision kernel; FLA's `safe_gate` fast mode costs 7% dt_bias gradient precision, so it's off.
- ✅ **GatedNorm:** `RMSNorm(u) ⊙ σ(W₂·SiLU(W₁·RMSNorm(u)))`, low-rank. It cut loss spikes 10× in Qwen's tests.
- ☐ **Residual variants:** pre-norm (baseline), Block AttnRes (Kimi: ≈1.25× compute at 194–528M active), Gated Residual (Qwen), and mHC (DeepSeek).
- ☐ **Engram n-gram memory:** hashed 2- and 3-grams, 8 heads, injected at layer 2 through a contextual gate; sparse Adam, no weight decay, LR ×5.
- ☐ **MoE block:**
  - Sigmoid router with top-k chosen on biased scores and aux-free balancing (Quantile Balancing).
  - 1 shared expert.
  - Sized to fit 32 GB, about 1.5–2B total parameters.
- ☐ **MTP head:** one layer.

## 3. Optimizer and schedule: `chrysalis/optim.py`

- ✅ **Muon** ([chrysalis/optim.py](chrysalis/optim.py)):
  - Q/K/V and gate/up split per head before Newton–Schulz.
  - DeepSeek V4's 8+2 Newton–Schulz steps, or Polar Express.
  - Update scaled by 0.18·√max(m,n), Nesterov momentum 0.95.
  - Cautious weight decay ∝ lr².
  - AdamW (0.9/0.95) for embeddings, head, norms, gates and scalars. Gradient clipping at 0.5.
- ✅ **Schedule:**
  - WSD with a 1−√ decay over the last 20–30%, and no batch-size warmup.
  - Poolside's LR law as the starting point, then swept.
  - Tail EMA and checkpoint averaging (Nemotron: +2–4 points).
- ☐ **Stability screen:** hold LR constant at 2–4× the optimum and count loss spikes (Qwen's protocol).

## 4. Systems: `train.py`

- ✅ `torch.compile` per block, with a fixed max-length bound and dynamic `cu_seqlens` so batches don't recompile: 1.26× at rung C. ☐ CUDA graphs.
- ✅ FP8 GEMMs via torchao, tensorwise scaling: 1.41× with compile at rung C. The LM-head gradient is accumulated in FP32 inside K1.
- ✅ Checkpoint and resume, including loader state; metrics logged as JSONL.
- ✅ Profiling harness ([bench/profile_step.py](bench/profile_step.py)). Rung A went from 117k to 243k tokens/s and from 22% to 46% MFU. What's left is mostly GEMMs; the optimizer is ~3% of a step at a 0.5M-token batch, so K2 moves down the list.

## 5. Kernels: `kernels/`

All in Triton, with per-architecture configs (99 KB shared memory on sm_120, 227 KB on sm_90/100). Each gets a PyTorch reference and a numerics test.

- ✅ **K1 — fused linear + softcap + cross-entropy** ([kernels/linear_ce.py](kernels/linear_ce.py)):
  - d=512: 80 → 21 ms and 21.5 → 1.3 GB. d=1024: 94 → 39 ms.
  - Matches the fp32 reference to within 0.3%.
  - ☐ Next: its three head GEMMs are still BF16 and are now the largest single GEMMs at rung C; move them to FP8.
- ☐ **K2 — batched per-head Newton–Schulz for Muon.** Hundreds of small matmuls per step are launch-bound; one batched kernel plus a CUDA graph.
- ☐ **K3 — fused norm stack:** zero-centred RMSNorm / GatedNorm, QK-norm and partial RoPE, with an FP8 quantize epilogue.
- ☐ **K4 — Engram:** hash, gather and gate fused, plus sparse Adam for the table.
- ☐ **K5 — AttnRes / Gated-Residual mixing, fused.**

## 6. Evaluation: `eval/`

- ☐ Validation bits-per-byte per source.
- ▶ CORE ([eval/core.py](eval/core.py)): the 22-task DCLM suite with nanochat's protocol, packing many examples per forward pass.
  - Being validated: Hugging Face GPT-2 must reproduce the bundle's reference CORE numbers (gpt2 0.1139, gpt2-xl 0.2565).
- ✅ Fast proxy for ablations: `eval/core.py --max-per-task N`.

## 7. Experiments

- ▶ Rung A LR sweep: 0.002–0.032 at 100M tokens ([experiments/a_lr_sweep.sh](experiments/a_lr_sweep.sh)).
- ☐ Rung A/B/C baselines (see the ladder in RECIPE.md), plus an LR and weight-decay sweep at A and B to check they transfer.
- ☐ Ablations from A to C, with compute multipliers; finalists go to D:
  - Residual variant
  - Engram
  - Attention gates
  - GDN vs KDA vs SWA-hybrid
  - Attention ratio
  - MoE vs dense
  - MTP
- ☐ Run the stability screen on the winning configuration.

## 8. Flagship

- ☐ Rung E (1536 × 24, the same shape as nanochat d24) with the winning recipe:
  - FP8 training.
  - WSD, with the decay-phase curriculum weighting up FinePDFs-Edu, math L3 and code L3.
  - Checkpoint averaging at the end.
- ☐ Target: **CORE > 0.2690** (nanochat's best) at equal or lower compute.

## 9. Post-training: RLVR

Why (2026-10-01):
- 2026's capability gains came mostly from RL with verifiable rewards. GLM-5.3 and MiMo-V2.6 kept their base models (research/00, 05). MiMo-V2.6 took 30 large RL steps (~750k trajectories, under 6 days) for DeepSWE 48.8 → 65.7 (Flash) and 58.4 → 72.6 (Pro).
- It works below 1B without a teacher: Qwen3.5-0.8B with a Wikipedia-search tool went from 0.092 to 0.352 exact match. Sparse exact-match rewards were the weak point at that size ([arXiv 2609.28765](https://arxiv.org/abs/2609.28765)).
- Plain RLVR rather than on-policy distillation: standard on-policy distillation needs a teacher's probabilities over our vocabulary, and no open teacher uses our 65,536-token tokenizer.

Built and tested on the first full run's checkpoint, before the flagship exists:
- ☐ **Batched sampler on CUDA.** vLLM and SGLang don't support the architecture. Extend the single-sequence `Cache` and `Model.decode` ([chrysalis/model.py](chrysalis/model.py), used by [chrysalis/generate.py](chrysalis/generate.py)) to a batch of sequences of different lengths: attention keys/values, the GDN delta-rule state and convolution window, and Engram's recent tokens, per sequence. Test: each sequence's logits match a single-sequence decode.
- ☐ **Chat format** on the reserved special tokens (user, assistant, think, tool call, tool result), plus a short format-only fine-tune on commercial-safe chat data.
- ☐ **RL loop** in one file, data parallel over the 8 cards:
  - on-policy, one gradient step per batch of fresh samples;
  - advantage = reward − the mean of its group (several samples per prompt);
  - token-level normalization, no KL penalty, no clipping.
  - nanochat's `chat_rl.py` does exactly this on GSM8K; its score is the baseline.
- ☐ **Tasks with automatic checkers that fit 4K context:**
  - generated puzzles with adjustable difficulty, so even the first run's checkpoint gets a reward signal;
  - grade-school math (GSM8K-style);
  - small code problems with unit tests, run in a sandbox;
  - QA with a Wikipedia-search tool.
  - Partial-credit rewards, compared against exact match.
- ☐ **Decontamination:** RL prompts checked against every eval set by 13-gram overlap, as for pretraining data.
- ☐ **Readiness gate per task:** the base model's pass@64 must be clearly above zero. Otherwise the task drops to an easier difficulty or is skipped.

The experiment: at what base size does RLVR start to pay?
- ☐ RL from the base model at 384 × 6, 512 × 8, 640 × 10 and the flagship, with the same tasks and steps. Measure the pass@1 gain and the pass@64 ceiling against base size. A result counts only if it holds across the three smaller shapes.
- ☐ The same at the three smaller shapes with and without reasoning data in pretraining: does it make RL work at a smaller size?
- ☐ Evals: GSM8K, HumanEval and MBPP, CORE's knowledge and reading tasks, and nanochat's chat evals (ARC, MMLU, GSM8K, HumanEval, ChatCORE) against nanochat's fine-tuned and RL models.

## 10. Scale-out

- ☐ FSDP2 wrapping per block. Validate on a 2–4× 5090 box that sharded loss matches single-GPU loss.
- ☐ Kernel portability runs on H100 (sm_90) and B200 (sm_100).
- ☐ Context extension 4K → 32K → 128K, with the GDN hybrid carrying long context.
- ☐ A sparse-attention indexer (DSA/QSA-style) for ≥64K context.
