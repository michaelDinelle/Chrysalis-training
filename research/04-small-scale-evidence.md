# What works at 100M–2B: speedrun, optimizers, small-model reports

This deep read was done on 2026-09-29.

The current speedrun record (track 1) is **#92, "ANVIL2": 39.9 s on 8×H100, merged 2026-09-28.** It uses about 1194 steps and about 330M tokens. The older "81 s XSA" figure was record #82 (April 2026).
- **Track 2** (GPT-2 Medium, 350M params): 17.35 min (Dec 2025), using NorMuon, Polar Express and cautious weight decay.
- **Track 3** (optimizer only, fixed 124M model): 2690 steps, against 3250 for a tuned Muon + AdamW baseline.

## (a) Track-1 techniques (train_gpt.py + track_1_short/)

### Architecture

- **Shape:**
  - 11×768 blocks, cut down to 7 attention sublayers, with one layer removed.
  - MLP hidden size 2816, using ReLU² with a zero-initialized output projection.
- **Attention:**
  - Query/key width 64 on most layers, 128 on the two long-window layers.
  - QK-norm, RoPE on half the dims, and YaRN rescaling as the window grows.
  - FA3 varlen, with documents aligned to the BOS token.
- **Sliding windows:** in 128-token blocks, growing from (1,3) to (6,13), and widened to 20 at eval.
- **Partial key offset:** the key dims that RoPE doesn't rotate are shifted by one token, which gives cheap induction heads.
- **Paired-head attention:** neighbouring heads attend to each other's keys.
- **Gated XSA** (layers 1 and 3): y ← y − tanh(α)(y·v̂)v̂, where α comes from a zero-initialized gate.
- **Per-head output gates** on attention.
- **Value embeddings:** four gated token tables added into the attention values.
- **Hashed bigram+trigram table:**
  - 84.6M rows, about 65B params, 16 GB per GPU.
  - It uses a sign trick and is injected into the residual stream through gates.
  - It gets a sparse Adam update every 4 steps.
- **Smear:** a gated one-token look-back on the embeddings.
- **Residual wiring:**
  - The input embedding is re-injected into later layers.
  - A 3→6 skip plus backout, and learned residual scalars.
  - MUDD dense connections and a light dynamically-composable multi-head attention.
- **Output:** softcap 23·σ((z+5)/7.5). Embedding and head stay tied until the final stage.
- **Losses:** multi-token prediction and a prefix-token loss. A sampled softmax replaces the full one for about 93% of steps.

### Optimizer: ANVIL, a Muon descendant

- Nesterov momentum on a fast and a slow rail, with re-derived Polar Express maps.
- NorMuon equalization.
- Cautious weight decay applied ∝ lr², and lr 0.023·√max(1, rows/cols).
- Adam on embeddings and scalars, plus a tail EMA of the weights at the end.

### Schedules

- Batch grows from 131k to 393k tokens, with LR ∝ batch^0.5–0.6.
- Sequence length grows from 896 to 3072.
- LR is flat, then decays linearly over the last 80% of the run to 0.3×.

### Systems

- FP8 for the MLP (forward and backward), QKV and the output head.
- torch.compile, with the whole training step captured as a CUDA graph.
- Hand-written Triton kernels, one CUDA cross-entropy kernel, and a patched FA3.

### Eval only

It masks out next tokens the tokenizer could never produce.

### The record's own ablation (seconds saved)

| Change | Seconds saved |
|---|---|
| Sampled softmax | 8.4 |
| N-gram table | 7.0 |
| FP8 | 5.0 |
| Weight averaging | 3.8 |
| ANVIL's update rule vs the previous record's Muon | 0.33 |

## (b) Optimizer verdict

**Recommendation:**
- Muon on hidden matrices, with Polar Express, Nesterov momentum 0.95 (warmed up from 0.85) and cautious weight decay.
- AdamW on embeddings, head and scalars.

**Expect modest gains:**
- **Fantastic Optimizers:** 1.4× over well-tuned AdamW at 130M, falling to 1.1× at 1.2B. At 8× Chinchilla or more, SOAP and Kron beat Muon.
- **Track 3, steps to target:** tuned Muon 3250, SOAP-H 3125, Shampoo 4100. The best combined stack reaches 2690, 17% fewer than tuned Muon.
- **NVIDIA (8B and up):** Muon and KL-SOAP gain mostly through stability at 50–100M-token batches. That doesn't apply on a single 5090.

**Hyperparameter rules:**
1. Scale the Muon update by 0.2·√max(m,n), so Muon can share AdamW's LR and weight decay.
2. Scale LR ∝ √batch, and the optimal LR η* ∝ T^−1/3 across training lengths. Hidden-layer LR scales as 1/width (µP).
3. Weight decay is the most sensitive knob.
   - Make each step's decay ∝ λη_t²/η_max. Apte reports 21.7→29.4% fewer steps from 30M to 310M active params (MoE), though the baseline λ was not re-tuned.
   - nanochat's alternative: λ = 0.2 at depth 12, scaled by (12/depth)², decayed to 0.
4. Use WSD with a 50–80% linear decay, then a tail EMA of the weights.
5. Skip MuonH, which showed no gain. The 2026 Muon variants (Muown, DynMuon, PMuon) save only 1–5% of steps.

## (c) Small-model reports

### Index-1.9B (Bilibili)

The model is from 2024; only the report is from 2026.
- Llama-style, 36 layers × 2048 wide.
- AdamW (0.9, 0.95), weight decay 0.1, 2.8T tokens.
- WSD: flat at 5e-4, then decays to 1% over the final 400B tokens while curated books, papers and STEM text are weighted up.
- **Norm-Head** (normalized output-head weights), which allows a higher LR.
- Single-run ablations:
  - WSD with curated decay data scores 38.10, against 35.63 for cosine.
  - Deep beats shallow at equal size.
  - Instruction data in the decay phase adds about 7 MMLU points, which is benchmark inflation.

### Instella-MoE (AMD, Sep 2026; 2.8B active of 16B)

- 7.1T tokens, AdamW, weight decay 0.1, WSD from 4e-4 to 4e-5.
- A one-layer MTP head (weight 0.3), end-of-document masking, and expert load balancing without an auxiliary loss.
- A **gated attention output**, worth +0.47 in a single run.
- Data: Nemotron-CC-v2 and CC-Math, FineMath, RefineCode.
- Three mid-training variants averaged with equal weights score 80.90, against 79.73 for the best single variant.

## (d) Transfer caveats

The speedrun trains a 124M model on only about 2.7 tokens per parameter, so much of it won't carry over to normal training runs.

**Won't transfer:**
- The sampled softmax, which biases the gradient.
- Eval tricks: canonical masking and the copy-mixture PRs still pending.
- The 65B n-gram table, on memory grounds. DeepSeek's Engram paper does report that n-gram memory scales.
- Depth and width cuts. A narrower FFN cost 0.04 nats.
- Schedules fitted to about 1.2k steps.
- FA3, which is Hopper-only and so likely won't run on a 5090 (the reader's inference).

**nanochat's test at 1.4B params and about 11 tokens/param:**
- **Kept:** Muon with Polar Express and NorMuon, value embeddings, residual scalars, QK-norm, ReLU², untied embeddings, softcap, sliding windows.
- **Dropped:**
  - multi-token prediction: no gain
  - FP8 head: only about 1% faster
  - RoPE on half the dims
  - asymmetric softcap
  - backout
  - smear
  - attention gates
  - batch schedule
  - bigram embeddings: small gain
  - MuonH

**Optimizers that need long runs:** AdEMAMix, AdaMuon, schedule-free and Dion fail on the speedrun only because they need more than 1500 steps to warm up.

**Prime Intellect's autonomous agents** used about 14k H200-hours and reached 2930 steps, versus 2990 for the human record at the time, by recombining existing human methods. When search was restricted to novel ideas, it found nothing.

## Unverified

- The NVIDIA, Prime Intellect and djdumpling details came through a page summarizer.
- The Engram scaling claim came from a search snippet (the paper was read in 02).

## Sources

- https://github.com/KellerJordan/modded-nanogpt (README, train_gpt.py, track_1_short/, records/track_1_short/2026-08-30_ANVIL2/README.md, records/track_3_optimization/README.md)
- https://djdumpling.github.io/2026/05/27/modded-nanoGPT-WR.html
- https://www.primeintellect.ai/auto-nanogpt
- https://arxiv.org/html/2607.20548v1 (SOAP, Muon, and Beyond)
- https://arxiv.org/pdf/2607.23777 (Scale Weight Decay and Train Better)
- https://arxiv.org/abs/2509.02046 (Fantastic Pretraining Optimizers)
- https://arxiv.org/pdf/2609.00791 (Instella-MoE)
- https://arxiv.org/pdf/2607.09885 (Index SLM)
- https://github.com/karpathy/nanochat/discussions/481
