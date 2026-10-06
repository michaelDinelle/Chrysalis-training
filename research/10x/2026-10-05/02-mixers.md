| Lever | Expected | Confidence | Evidence |
|---|---|---|---|
| Canon short convolutions, placed where they still pay in a conv-equipped hybrid: a kernel-4 causal depthwise conv (identity-init, document-masked) on every MoE/MLP output and on the keys of the 3 full-attention layers. Gated DeltaNet keeps its own q/k/v convs | 1.04× | medium-high | In a KDA+MLA hybrid that already has q/k/v convs, Marin #9451 measured: MoE-output convs −0.0026 / −0.0049 at d512 / d768; key shift on the global layers −0.009 / −0.0039. Conv on the attention output and Canon-C were neutral. With no convs in the base, the gain is 1.24× / 1.13× net at d512 / d768 (Marin #8377) and 1.19× at d1024 (#7585). GDN+Canon-ACD over GDN+conv at 1.3B / 3B / 8B on 1T tokens: train loss −0.013 / −0.009 / −0.011, MMLU +3.0 / +1.7 / +0.9 (2512.17351; PhysicsLM4). Adopted by Inkling (975B) and Marin's 535B run |
| Gated DeltaNet-2 in the 9 linear layers: channel-wise decay plus erase and write gates (FLA `chunk_gdn2`, MIT, already in the pinned 0.5.2). Counts only if built at ≤5% step-time cost | 1.05× | medium | Over GDN in a 1.3B / 100B hybrid: WikiText ppl 16.00→15.62, average +1.7 (2605.22791). A KDA hybrid beats a GDN hybrid at 48B-A3B on 1.4T tokens: MMLU +1.6, BBH +2.3, GSM8K +2.2 (2510.26692). At d512 (Marin #9451): per-head decay costs +0.0129; erase/write gates give −0.0024. On our 5090, FLA 0.5.2's KDA-class kernel takes 2.1× GDN's time, so as built today the lever nets ≈1.0× |

# 02-mixers: mixers, linear attention and hybrid layouts (2026-10-05)

Lane researcher, one hop. Everything below was read at the primary source: arXiv HTML, GitHub issue and PR
threads through `gh`, and repository files. No code, training or benchmark was run. I parsed the published loss
curves in PhysicsLM4's HTML file and our own Chrysalis 4 log, and decoded the throughput plot in 2605.22791 from
its SVG. That is reading data, not running anything.

## How loss differences become multipliers

- **Our own slope.** I read it from Chrysalis 4's rerun log (`results/2026-10-02_chrysalis-4-rerun/log.jsonl`),
  mean validation loss over the stable phase after the depth growth. It falls from 2.3140 at step 4,250 to 2.2719 at
  step 5,250, which is −0.042 over ln(5250/4250) = 0.211, or **≈0.20 nats per e-fold of steps** (0.23 measured from
  step 4,000).
- **Marin's slope** (#9451 issue body): "**Fixed-time rule used throughout:** 1% of step time ≈ 0.0017 loss at
  d512." That is ≈0.17 nats per e-fold. Marin's noise floor (issue body, Objective): "Differences under ~0.005 are
  noise." Batch 11 adds: "Same-seed reruns differ by about 0.002."
- **Method.** Each source's Δloss is converted with that source's own slope. Multipliers transfer across setups
  better than raw loss gaps do. A speed cost divides the result.

---

## Row 1: Canon short convolutions (re-rated from 1.08× medium to 1.04× medium-high)

### What it is for Chrysalis 6

- **MoE/MLP output, all 12 layers:** a conv on the branch output before it joins the block's partial sum,
  `x = x + conv(mlp(...))` in `Block.forward`.
- **Keys of the 3 full-attention layers:** a conv on k right after its projection, 2 KV heads × 128 = 256 channels.
- **The conv itself:** kernel 4, depthwise, causal, identity-init so it is inert at step 0, zero taps across
  document starts (as the GDN conv already does with `cu_seqlens`), weights on AdamW.
- **Not added:** a conv on the attention output, Canon-C on the MoE input, a value conv and an extra conv on the
  GDN layers. In a hybrid with convs these measured as neutral or the smallest gain (quotes below).

### Verbatim evidence

**Marin #8377, matched controls, MoE GQA base with no convs anywhere** (issue body, "Results";
https://github.com/marin-community/marin/issues/8377):

> | d512 | 3.67605 | 3.62268 | -0.05337 | 366,600 tokens/s | 345,197 tokens/s | 0.9416 | 1.3189 | 1.2419 |
> | d768 | 3.29501 | 3.26632 | -0.02869 | 245,904 tokens/s | 231,991 tokens/s | 0.9434 | 1.1989 | 1.1311 |

> "Each pair uses the same model scale, optimizer, data mixture, evaluation, seed, sequence length, batch size, token
> budget, current recipe defaults, and v5p-8 topology. SConv is the model-level difference."

- **Columns:** control loss, SConv loss, Δ, the two throughputs, throughput ratio, quality speedup, combined
  speedup.
- **Tokens:** 0.92B at d512 and 3.0B at d768.
- **Sites:** the four Inkling sites, K, V, attention output and MLP output.

**Marin #7585, d1024 / 11 layers, 16,079 steps on H100** (comment
https://github.com/marin-community/marin/issues/7585#issuecomment-5077672435).
- **Base:** 3 NoPE global layers (every 4th) and sliding-window-512 local layers, no convs.

> | 2 | Inkling SConv | K,V,attn,mlp | 4 | all | **3.0378** | −0.023 | **1.186×** (+18.6%) |
> | 6 | mlp_out only | mlp_out | 4 | all | 3.0506 | −0.010 | 1.079× (+7.9%) |
> | 10 | K on long layers | K | 4 | global | 3.0531 | −0.008 | 1.060× (+6.0%) |
> | 3 | K only | K | 4 | all | 3.0542 | −0.007 | 1.051× (+5.1%) |
> | 5 | attn_out only | attn_out | 4 | all | 3.0571 | −0.004 | 1.029× (+2.9%) |
> | 4 | V only | V | 4 | all | 3.0576 | −0.003 | 1.026× (+2.6%) |

> "e.g. full Inkling ≈ 1.186 × ~0.935 ≈ **~1.11× net** at the measured 4-site throughput hit"

The final comment (2026-08-17) reads: "Including convolutions on attn, mlp, k. dropping on v which showed the smallest gain."

**Marin #9451, "Marin Belay" ladder: the case that matches ours.**
- **Architecture:** KDA local layers whose q/k/v already pass through ShortConvs, MLA global layers (every 4th and
  the last), Block AttnRes, LatentMoE, GatedNorm, MuonH.
- **Shapes:** d512 is 6 layers (4 KDA / 2 MLA); d768 is 8 layers (6 / 2).

Batch 18, d512, 2,817 steps (https://github.com/marin-community/marin/issues/9451#issuecomment-5843750617):

> | no ShortConv on attention outputs | … | 2817 | 749 | 3.3698 | 3.0859 | +0.0005 |
> | no ShortConv on MoE outputs | … | 2817 | 760 (+1%) | 3.3756 | 3.0884 | +0.0030 |
> | no ShortConv on either branch output | … | 2817 | 759 (+1%) | 3.3757 | 3.0880 | +0.0026 |

> "The MoE-output ShortConv earns its keep; the attention-output one does not."

Batch 19, d768, 7,325 steps (#issuecomment-5843937025):

> | d768: no branch-output ShortConvs | … | 7325 | 306.5 (+1.3%) | 3.0731 | 2.8095 | **+0.0049** vs 2.8046 |

> "**The output ShortConvs still pay for themselves at d768, even with KDA,** so they stay."

Batch 44 (#issuecomment-5853872303): the partial key offset on the two MLA layers. It is a fixed
previous-token shift of half the key channels, i.e. the zero-parameter case of a K conv:

> "**Result: the key offset replicates.** It gives −0.0061 on seed 0 and −0.0116 on seed 1 (mean −0.009) at equal
> steps, with ex/s within node noise (779 / 795)."

> "**d768 key offset: 2.7885, −0.0039** vs 2.7924 at 6928 steps, with no ex/s cost (321 vs 318)."

Batch 47 (#issuecomment-5853982326), Canon-C (a conv on the normed MoE input) on top of the existing convs:

> | Canon-C (conv on MoE input) | … | 2817 | 776 | 3.3367 | 3.0599 | +0.0008 vs 3.0591 |
> | Canon-C, seed 1 | … | 2817 | 772 | 3.3467 | 3.0645 | −0.0030 vs 3.0675 |

> "Canon-C adds little on top of the existing q/k/v and branch-output convs, which matches the Canon author's note
> that gains shrink where a conv already exists."

**Allen-Zhu, Physics of LMs Part 4.1 (arXiv 2512.17351 v2, 2026-07-28; Meta FAIR):**
- §1, Results 6–9: "GDN benefits least, as its gating and delta updates capture part of Canon-like behavior."
- §6.3: "Canon-AbCD slightly improves GDN+conv1d across benchmarks." Result 8.1: "Replacing it with full
  Canon-AbCD layers still yields improvements, albeit marginal."
- Result 5 (§5.5): "Canon-ABC substantially improves MoE knowledge acquisition and bit-per-param capacity." This is
  synthetic Capo, 32 experts top-1. The section also notes that Canon-D "conflict[s] with MoE's independent
  token-wise expert dispatching".
- §5.4: "Residual connections in Canon design are essential for stable, efficient training"; "adding activation
  functions such as SiLU after the Canon layers does not yield noticeable benefits."
- Overhead, §4 footnote: "runtime overhead on an H100 GPU with naive implementation … is 12.4%, 14.1%, and 20.8% for
  forward, backward, and generation respectively. For Canon-AC, overheads reduce to 5.8%, 5.8%, and 7.0%."

**Part 4.2 real-data release**
([PhysicsLM4/canon_linear_results](https://github.com/facebookresearch/PhysicsLM4/tree/main/canon_linear_results)):
- **Setup:** Nemotron-CC, 1T tokens, AdamW, cosine, best of 2–3 learning rates. GDN2 is Allen-Zhu's GDN with
  low-rank gates. The "conv" arm has `canon_set: "bb"` (GDN's own conv); the Canon arm has `"AbbCD"` (recipe JSONs).
- README: "Noticeable gains are also seen on GDN, though smaller on Mamba2."
- `linear_model_best-0.pdf`. Columns: lm_eval average of 13 tasks, …, MMLU, Wiki ppl, LMB ppl.

> 8B | 1.0T(4096) | GDN2 - conv - lr(0.002,0.003) 68.0% … 63.1% 9.38 4.23
> 8B | 1.0T(4096) | GDN2 - Canon-AbCD - lr(0.002,0.003) 68.2% … 64.0% 9.20 4.25
> 3B | 1.0T(12288) | GDN2 - conv - lr(0.002,0.003,0.005) 63.7% … 56.5% 11.35 5.08
> 3B | 1.0T(12288) | GDN2 - Canon-AbCD - lr(0.002,0.003,0.005) 64.2% … 58.2% 11.16 4.84
> 1.3B | 1.0T(16384) | GDN2 - conv - lr(0.002,0.003,0.005) 58.0% … 47.2% 13.76 7.25
> 1.3B | 1.0T(16384) | GDN2 - Canon-AbCD - lr(0.002,0.003,0.005) 59.4% … 50.2% 13.47 6.72
> 8B | 1.0T(4096) | Llama - original 66.9% … 60.6% 9.60 4.60 / Llama - Canon-ABCD 67.7% … 62.4% 9.19 4.20

- **Final training loss**, from `training-loss-interactive-linear.html`, mean of the last 2.5% of points, best
  learning rate: 1.7247→1.7113 at 1.3B, 1.6197→1.6109 at 3.1B, 1.8503→1.8391 at 8B. At equal learning rates the
  deltas match: −0.0134 at all three 1.3B rates.
- **Token-matching on the same curves:** Canon reaches a given loss in 1.20–1.25× fewer tokens early on, at 8B
  (12–25 tokens per parameter) and at 3B (32 tokens per parameter). This number shrinks later in the cosine run.

**Adoption by other labs (no ablation numbers published):**
- Thinking Machines, Inkling (975B / 41B active, 2026-07-15, https://thinkingmachines.ai/news/introducing-inkling/):
  "We also apply short convolutions at two points — after the key and value projections in each attention layer,
  and on the attention and MLP residual branch outputs before they rejoin the main residual stream."
- Marin's 535B-A23B hero run on 18T tokens (#8435): "**ShortConv (SConv)**: depthwise causal 1-D conv (kernel 4),
  identity-init, packed-document segment-masked, at three sites — after K, on the attention-branch output, on the
  MoE-branch output."
- Kimi Linear (2510.26692, Table 1, 3:1 hybrid at equal FLOPs) gives the value of the conv inside the linear mixer,
  which Chrysalis already has: "w/o convolution layer 9.29 5.70" against 9.23 / 5.65 (training / validation ppl).
- modded-nanogpt PR #169, record 49, partial key offset at 124M:
  > "New WR 128.8s: Partial Key Offset (-2.4s, -50 steps)"

  > "the cost:speed ratio seems best when only applying to the long windows, which are the ones primarily
  > responsible for induction."

### What was held equal

| Source | Held equal | Base | Metric | Scale |
|---|---|---|---|---|
| Marin #8377 | Everything but the convs, including seed and tokens | No convs anywhere | Paloma macro loss | d512 / d768, 0.9B / 3.0B tokens |
| Marin #7585 | Tokens and steps | No convs | Paloma macro loss | d1024 |
| Marin #9451 | Steps | KDA+MLA hybrid with q/k/v convs | Paloma macro loss | d512 (2 seeds for the key offset and Canon-C; 1 seed for the output-conv removal), d768 (1 seed) |
| PhysicsLM4 | Tokens, data and learning-rate grid; parameters within 0.01% | GDN with its own conv | lm-eval, JRT and training loss | 1.3B / 3B / 8B at 1T tokens |

### Multiplier for the target

Chrysalis matches Marin's KMA case: linear layers with q/k/v convs, plus softmax layers and MoE with no convs.
The no-conv numbers (1.13–1.24×) over-state what is left to gain here, which is why the locked 1.08× is too high.

- **MoE-output convs:** 0.0049 / 0.17 = 0.029, so 1.029× at d768. Removing both output convs cost the same as
  removing only the MoE one, so the attention-output part is ≈0.
- **Key conv on the 3 attention layers,** using the key-offset measurement as a proxy: 0.0039 / 0.17 → 1.023× at d768.
- **Per step:** ≈1.053×. With our own 0.20 slope instead, ≈1.044×.
- **Speed:** 12 sites of 768 channels plus 3 of 256 channels. A depthwise conv is memory-bound: forward plus
  backward is about 125 MB of traffic per 768-wide site per 16k-token micro-batch, or ≈1 ms per micro-batch for all
  sites (~0.8% of a 2.23 s step). Inductor can fuse it into the neighbouring residual add, so cost is about 1%.
  Marin measured 1.3% for 10 sites at d768.
- **Net: ≈1.04×** (1.033–1.043 depending on the slope).
- **Where it could be higher:** Allen-Zhu's pure-GDN gain of ~1.2×. In Marin's hybrid the extra Canon sites (C on
  the MoE input, the decay input, the attention output) added nothing, so I don't count that upside.

### Mechanism and first principles

- **K conv on attention.**
  - One softmax layer can then match "the token after X" (a one-layer induction head). Without it the model needs a
    previous-token head in one layer and an induction head in a later one.
  - Chrysalis has only 3 softmax layers, and they are the only layers that can do exact retrieval, so saving a layer
    of composition counts.
  - Marin and modded-nanogpt both found the effect concentrated in long-range layers. All 3 of ours are global.
- **MoE-output conv.**
  - The routed experts are token-wise. A conv on their output writes a local mix of neighbouring tokens' expert
    features into the stream.
  - Allen-Zhu (§5.2) attributes Canon's gains to learning dynamics, faster hierarchical feature learning, rather than
    capacity. That fits our short, compute-optimal run.
  - His Result 5 says Canon speeds MoE knowledge acquisition specifically.
- **Compute and memory at 768 wide.**
  - Parameters: 12 × 4 × 768 + 3 × 4 × 256 ≈ 40k.
  - FLOPs: ~0.07 MFLOPs per token, against ~715 MFLOPs per token for the model.
  - Activation memory: ≈0.3 GB per micro-batch for the saved conv inputs, against a 21 GB peak on a 31.4 GB card.
- **Interactions.**
  - **AttnRes:** the convs sit inside the branches, so its sources are unchanged.
  - **Token superposition:** during bags the convs mix adjacent bag means, as GDN's convs already do.
  - **Depth growth:** identity-init convs keep the inserted layers function-preserving.
  - **MoME:** the key conv and MoME both feed the attention layers. MoME is token-indexed memory and the conv
    supplies context, so they complement each other.
  - **Overlap with n-gram tables (05-memory):** in Marin's stack the key offset kept −0.009 alongside a bigram table,
    so the overlap is partial.
- **Engineering cost.**
  - A pad-and-shift conv with a document mask, written as K shifted multiply-adds as `_recurrent` already does,
    with a PyTorch reference and a numerics test.
  - Decoding state: the last 3 inputs per conv site go into `Cache` and `Seq.prefix`, as GDN's conv window does.
  - Metal: the MPS decode and scoring paths need these windows too, plus any Metal kernel that fuses the MoE output.

### Replications and failed replications

- **Independent groups:**
  - Meta FAIR / Allen-Zhu at 1.3B, 3B and 8B, with benchmarks.
  - Marin at d512 / d768 / d1024 (GQA base) and d512 / d768 (hybrid).
  - Moonshot's no-conv ablation, for the conv inside the mixer.
  - Thinking Machines adopted it at frontier scale.
- **Not independent:** Marin's SConv and key-offset studies and modded-nanogpt's key offset were driven by the same
  contributor, ClassicLarry.
- **Failed or partial replications, all in the hybrid:**
  - Attention-output conv: +0.0005, removable.
  - Canon-C on top: −0.001 mean.
  - Conv on the KDA decay input: −0.002 mean, within noise, 1.6% slower (#9451 batch 19).
  - The key offset alone looked muted on a newer data mix (#7585): "PKO benefit seems muted on new datamix … Convolution
    approach seems more robust to scale". That is why a learned K conv is preferred over the fixed offset.

### What keeps it below high

The direction is high-confidence: 3+ scales, 2+ independent groups, benchmarks moved, and a sound mechanism. The
size of the residual gain in a hybrid that already has convs is the weak part:
- it rests on one group's runs at d512 and d768;
- the d768 numbers are single seeds;
- Marin reports Paloma loss only, no benchmarks.

A second group's hybrid ablation of MoE-output and K convs with benchmarks, or a third rung, would make it high.

---

## Row 2: Gated DeltaNet-2 in the linear layers (new; counts only if built at ≤5% step-time cost)

### What it is

- **The update:** S_t = (I − k_t (b_t ⊙ k_t)ᵀ) Diag(exp g_t) S_{t−1} + k_t (w_t ⊙ v_t)ᵀ.
  - **Decay:** per-channel, as in KDA.
  - **Erase gate b:** channel-wise over d_k.
  - **Write gate w:** channel-wise over d_v.
- **It reduces to KDA** when b = w = β, and to Gated DeltaNet when the decay is scalar too. From FLA's
  `fla/ops/gdn2/chunk.py` at tag v0.5.2: "Setting ``b_t = w_t = beta`` (scalar) recovers KDA; further collapsing
  ``g_t`` to a scalar recovers Gated DeltaNet v1."
- **Already in our stack:** the kernel ships in our pinned FLA 0.5.2 under MIT, and Chrysalis already has a KDA flag
  (`linear="kda"`).

### Verbatim evidence

**2605.22791** (NVIDIA, GDN-2).
- **Setup:** "each model has 1.3B parameters and is trained on 100B tokens from FineWeb-Edu … AdamW … The training
  length is 4K tokens, and hybrid models use a 2K sliding-window attention size."
- **Abstract:** "Gated DeltaNet-2 achieves the strongest overall results among Mamba-2, Gated DeltaNet, KDA, and
  Mamba-3 variants across language modeling, commonsense reasoning, and retrieval."
- **Table 2, hybrid rows.** Columns: Wiki ppl, LMB ppl, …, average.

> Gated DeltaNet 16.00 10.82 … 52.25
> KDA 16.01 10.66 … 52.68
> Mamba-3 (SISO) 15.54 10.65 … 52.69
> Mamba-3 (MIMO) 15.81 10.92 … 52.72
> Gated DeltaNet-2 15.62 10.43 … 53.97

  Recurrent-only rows: GDN 16.40 / 52.07, KDA 16.81 / 52.28, GDN-2 15.90 / 53.11.
- **Table 5 text:** "Keeping channel structure only in b_t recovers most of the full model on language modeling and
  retrieval … expanding the erase range from [0,1] to [0,2] gives no consistent gain at this scale."
- **§4, throughput:** "dropping only mildly from 38.0 to 36.1 Kt/s."
  - Decoding Figure 2's SVG (1.3B hybrids, one H100) reproduces that 38.0 → 36.1.
  - It gives GDN 41.8 → 39.5 and KDA 39.8 → 38.5 Kt/s from 2K×8 to 16K×1.
  - So on H100 with the authors' kernels, GDN-2 is ~9% slower end to end than GDN, and KDA ~3–5% slower.
- **Appendix C.1:** the erase and write gates are full projections, "d_model → H d_k" and "d_model → H_v d_v".

**2510.26692** (Moonshot, Kimi Linear).
- **Setup (§5.4):** "We evaluate our Kimi Linear model against a full-attention MLA baseline and a hybrid Gated
  DeltaNet (GDN-H) baseline, all of which share the same architecture, parameter count, and training setup … 48
  billion total parameters and 3 billion active parameters … a shared total of 1.4 trillion tokens."
- **Table 3 (GDN-H → Kimi Linear):** HellaSwag 82.2→82.9; ARC-c 66.5→67.3; BBH 70.6→72.9; MMLU 72.2→73.8;
  MMLU-Pro 47.9→51.0; TriviaQA 70.1→71.7; GSM8K 81.7→83.9; CRUXEval-O 58.1→62.0. One loss: EvalPlus 63.1→60.2.
- **Training time (Fig. 7a):** "Kimi Linear introduces negligible latency overhead compared to GDN-H during
  prefilling." This is long-context prefill, not training.

**Marin #9451** (KDA+MLA hybrid, d512, equal steps).
- **Batch 18** (#issuecomment-5843750617):
  > | KDA with per-head (GDN-style) decay | … | 2817 | 753 | 3.3852 | 3.0983 | **+0.0129** |

  > "**GDN-style per-head decay is clearly worse: +0.0129.** KDA's per-channel forget gate matters at no extra speed
  > cost." (one seed)
- **Batch 88** (#issuecomment-5863282772):
  > | erase + write gates (full GDN-2 update) | 3.0057 | 3.0077 | **−0.0024** | 178.5 ms (+1%) |

  > "The erase gate is used decisively: its binary entropy falls from ln 2 = 0.69 at init to 0.13–0.15 in every KDA
  > layer". Adopted into candidate 8.

**2604.21100** (Preconditioned DeltaNet), Table 1, KDA vs GDN, pure recurrent, a fourth group:
- **340M / 15B:** Wiki ppl 27.08 → 26.18 for KDA; average 48.86 → 49.12.
- **1B / 50B:** Wiki ppl 18.05 → 17.95; LMB 13.46 → 14.52; average 55.44 → 55.43.
- Mixed, slightly favouring KDA.

**Our 5090 cost.**
- `results/2026-10-01_1538_NVIDIA_GeForce_RTX_5090/fla_gradcheck.txt`, at B=4, T=4096, H=12:
  - "gdn … fwd+bwd 2.2 ms"
  - "kda … fwd+bwd 4.7 ms"
  - "kda-kimi … 6.3 ms" (gate computed outside the kernel in full precision)
- `kernels/gdn.py`, at Chrysalis 4's shape (16,384 packed tokens, 6 heads of 128), one GDN layer forward plus
  backward: "1.158 -> 1.023 ms".

### What was held equal

| Source | Held equal | Metric | Scale |
|---|---|---|---|
| 2605.22791 | Parameters (1.3B), tokens and recipe | Perplexity and accuracy | One scale |
| 2510.26692 | Architecture, parameters, tokens and recipe | Benchmarks | One scale (3B active) |
| Marin #9451 | Steps; same speed in their Pallas kernel | Paloma loss | d512 |
| 2604.21100 | Parameters and tokens | Perplexity and accuracy | 340M, 1B |

### Multiplier for the target

- **Per step:**
  - Marin: (0.0129 + 0.0024) / 0.17 → **1.094×**.
  - NVIDIA's hybrid: GDN→GDN-2 is −0.024 nats of WikiText word ppl and −0.037 of LAMBADA ppl. That is ≈−0.018 to
    −0.028 nats per token, or 1.09–1.14× at our 0.20 slope.
  - Moonshot's benchmark gains point the same way.
  - Central estimate: **≈1.10× per step.**
- **Step-time cost, as built today:**
  - The 9 GDN layers take 9 × 1.023 ms × 16 micro-batches ≈ 147 ms of a ≈2.23 s step (6.6%).
  - At FLA 0.5.2's 2.1× that is +7.3%.
  - Full-rank b and w gates add 2 × 768² per layer, +64 MFLOPs per token forward plus backward, ≈+2.5% as FP8 GEMMs.
  - Total ≈+10%, so the net is **≈1.0×**.
- **Built at ≤5%:**
  - Needs a KDA-class kernel at ≤1.3× GDN's time on sm_120 (FLA on H100 implies ~1.3–1.5×; ours is not yet
    autotuned for the 5090, unlike `kernels/gdn.py`), plus the full-rank gates.
  - Then the net is 1.10 / 1.045 ≈ **1.05×**. That is the Expected value, conditional on the build.

### Mechanism

- **Why it matters here:** each GDN layer holds a 4K-token context in 6 heads of 128×128 state, so interference
  between stored associations is the limit.
- **What each piece adds:**
  - Per-channel decay gives each key coordinate its own timescale, multi-timescale memory inside a head.
  - The erase gate removes only the stale key coordinates instead of a scalar-β erase along the whole key.
  - The write gate commits only the value channels that should persist.
- **Where the gains are largest:** retrieval and long context (2605.22791 Tables 3–4). For CORE, the reading and
  retrieval tasks should move most.
- **Interactions.**
  - Our attention keeps RoPE. Kimi pairs KDA with NoPE MLA. Our design never uses NoPE (RECIPE.md), so KDA's
    "positional" role is redundant here but harmless.
  - Canon (row 1) is unaffected: GDN-2 keeps the q/k/v convs.
  - New gate matrices go on Muon; the decay vectors (`A_log`, `dt_bias`) on AdamW.
- **Numerics:** our gradcheck found FLA's fast KDA gate path costs gate-gradient precision (RECIPE.md: "dt_bias 7%,
  A_log 1.5–2% off"). The GDN-2 kernel needs the same fp32-reference check before use.

### Overlaps

- The kernel speed is shared with 13-kernels, which has claimed "Faster Gated DeltaNet kernels on sm_120".
- This row's value depends on that lane building a KDA-class kernel, not only GDN's.

### What keeps it below high

- **Conflicting magnitudes:**
  - NVIDIA finds KDA ≈ GDN on WikiText in hybrids.
  - Marin's +0.0129 is one seed.
  - Moonshot is grading its own design.
- **The erase/write gates themselves** rest on one paper at one scale, plus Marin's small −0.0024.
- **The result depends on an unmeasured sm_120 kernel cost.** As measured today it nets ≈1.0×.

---

## Checked in this lane: not a lever for Chrysalis 6 at its geometry

- **Narrower keys and wider values in the linear state** (4×(64×256) at equal state; more, narrower heads).
  - Marin #9451, 2026-10-05 (#issuecomment-5990285128): −0.0067 at d512 (2 seeds) and −0.0064 at d768, equal steps.
    "Value width is what pays."
  - Marin pays no step time because MoE dominates its step. For our GDN at 768 wide the v, gate and o projections
    double: +1.18M parameters per layer, +11% active parameters, ≈+9% FLOPs per token. At fixed wall-clock that is
    ≈1.0× or worse.
  - Open corollary, not tested: Marin's 128×256 at 2× the state gained only −0.0070 against −0.0067 for 64×256.
    So key width past 64 buys little, and d_k = 64 at d_v = 128 might cut FLOPs without loss.
- **Hybrid ratio and placement.**
  - Kimi Linear Table 1, equal FLOPs, training / validation ppl: 3:1 9.23 / 5.65; 7:1 9.23 / 5.70; 1:1 9.29 / 5.66;
    15:1 9.34 / 5.82; 0:1 9.45 / 5.77. We already run 3:1.
  - 2510.04800: "To ensure quality, aim for a high 1:1 ratio, but to balance with efficiency, use about 1:5 ratio"
    and "Never place Transformer blocks at the front". Ours starts with GDN and ends with attention.
  - Marin: "Layer 0 as MLA is neutral (−0.0006)".
  - At 4K, attention is ~4% of our step, so the ratio holds no speed lever.
- **Parallel-head (intra-layer) hybrids:** 2510.04800, Mamba-2 based up to 3B / 32K. The Pareto gain is mostly
  efficiency at long context; no GDN or 4K evidence.
- **Mamba-3** (2603.15569 Table 3, pure recurrent, 100B tokens). 1.5B FineWeb-Edu ppl: GDN 10.45, SISO 10.35, MIMO
  10.24. In 2605.22791's hybrid table GDN-2 beats both on average (53.97 vs 52.69 / 52.72). Marin's Mamba-3-style
  data-dependent rotation in KDA was "+0.0005 / −0.0002 … (+3%)". GDN-2 dominates it.
- **Preconditioned DeltaNet** (2604.21100): 1B, GDN→PGDN Wiki 18.05→18.01, LMB 13.46→13.09, average +0.9;
  "roughly 10% overhead" on the recurrence; pure recurrent only. Small.
- **DeltaProduct** (2502.10297): ≥2× the recurrence; its abstract gives no numbers; no 4K hybrid evidence.
- **Negative eigenvalues (β ∈ [0, 2]):** Marin "diverges … NaN loss early"; 2605.22791 Table 5: "no consistent gain".
- **Marin's KMA hybrid at d512, every one neutral or worse:**
  - Comba output correction: "the model drives the output-correction scalar to zero".
  - Writer-chosen ("push") decay buckets: "+0.012 to +0.023", 19–38% slower.
  - Paired-head shared state: +0.005 to +0.011.
  - Short sliding-window softmax branch inside the global layers: "within ±0.0013 at +1–2% step time".
  - Rank-16 β MLP: neutral.
  - Content-conditioned output gate on the linear layer: −0.0031 at +1%, "nets about −0.001 at fixed time".
  - Conv on the decay input: −0.002 mean, 1.6% slower.
  - modded-nanogpt's embedding "smear": −0.0012, one seed (14-speedruns' territory).
- **Efficient-mixer choice at short context** (2606.15378): "efficient-attention design primarily affects how fast
  long-context capability emerges". This supports not churning mixer families for a 4K pretrain.

## Sources

- https://arxiv.org/abs/2512.17351 (v2, Physics of LMs 4.1, Canon layers)
- https://github.com/facebookresearch/PhysicsLM4 (`canon_linear_results/`, `canon_linear_recipes/`, `canon_llama_results/`)
- https://github.com/marin-community/marin/issues/8377 (SConv matched controls, d512 / d768)
- https://github.com/marin-community/marin/issues/7585 (Inkling-style SConv placement ablation, d1024)
- https://github.com/marin-community/marin/issues/9451 (Marin Belay KMA ladder: batches 11, 18, 19, 22, 44, 47, 62,
  88, 90, 132, 156, 159; the 2026-10-05 KDA state-shape comment)
- https://github.com/marin-community/marin/issues/8435 (535B hero run config)
- https://thinkingmachines.ai/news/introducing-inkling/
- https://github.com/KellerJordan/modded-nanogpt/pull/169 (partial key offset)
- https://arxiv.org/abs/2605.22791 (Gated DeltaNet-2); https://github.com/fla-org/flash-linear-attention (`fla/ops/gdn2`, v0.5.2)
- https://arxiv.org/abs/2510.26692 (Kimi Linear)
- https://arxiv.org/abs/2604.21100 (Preconditioned DeltaNet)
- https://arxiv.org/abs/2603.15569 (Mamba-3)
- https://arxiv.org/abs/2510.04800 (hybrid architecture analysis)
- https://arxiv.org/abs/2502.10297 (DeltaProduct)
- https://arxiv.org/abs/2606.15378 (efficient attention in hybrids)
- Repository: `results/2026-10-01_1538_NVIDIA_GeForce_RTX_5090/fla_gradcheck.txt`, `kernels/gdn.py`,
  `results/2026-10-02_chrysalis-4-rerun/log.jsonl`, `research/12-lossless-speedups.md`

Lane cost: one agent, about 0.5M tokens.
