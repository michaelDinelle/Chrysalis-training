# 09-objectives: training objectives, auxiliary losses, token weighting (2026-10-05)

| Lever | Expected | Confidence | Evidence |
|---|---|---|---|
| NITP loss | 1.05× | medium | 2605.24956 v1–v3 (Tables 1–2, 3, 6–7; v1/v2 Table 4 token budgets; App. D val loss; Fig. 1 trajectories); 7 scales, one group, no code released; our 2026-10-01 screens (384×6: 1.23×, CORE +0.028*; 512×8: 1.03×, CORE −0.007) |
| Entropy-weighted cross-entropy (MiLe: CE × (1 + H(p))^γ, γ = 1, token phase only) | 1.1× | low-medium | MiLe 2310.19531 (Tables 4, 6–8; 468M / 1.2B / 6.7B on 100B Pile tokens, 6.7B also on 200B); one group, unreplicated |

Changes against locked.md: NITP re-rated and **kept** at 1.05×, medium. **Added** entropy-weighted cross-entropy.
Nothing raised or lowered. Every other claimed lever checked out below 1× on our wall-clock or not applicable (§3).

Target numbers used below (from the repo):
- FLOPs per position: 714.6M at 8 layers and 920.9M at 12 (runs/chrysalis-4-rerun/log.jsonl, `flops_per_token`).
  The growth is at 50%, so the run averages 817.8M.
- The LM head alone is 6 × 65,536 × 768 = 302.0M per position, **36.9% of the run's FLOPs**. Any objective that needs
  another full-vocabulary pass adds about that much.
- 7,238 steps of 262,144 positions, warmup 100 steps, bags of 8 for steps 0–1,446.
- Throughput 162.0k positions/s at 8 layers and 117.7k at 12 (research/12).

---

## 1. NITP loss (locked row): re-rated, kept at 1.05×, medium

**Source.** Zhang, Zhang, Zhang, Qin, Cheng, Yan, "NITP: Next Implicit Token Prediction for LLM Pre-training", ICML 2026,
arXiv 2605.24956. There are three versions: v1 (2026-05-24), v2 (07-02) and v3 (07-12). The acknowledgements credit
support from Xiaohongshu Inc. The repo README (checked 2026-10-05) still says: "Coming soon: We will release the NITP
implementation code."

**Method (verbatim).**
- §3: "trains the last hidden state h_t to predict an implicit token—the shallow-layer representation of the (t+1)-th
  token with stop-gradient—using a cosine similarity loss jointly optimized with the NTP objective".
- App. F.2: "We employ a SwiGLU projection head with an intermediate dimension of 4d … resulting in 12d² parameters".
- Table 4:
  - target layer "3/16 4/17 5/24" (MoE) and "5/24 6/28 6/28" (dense);
  - loss weight "1.0 1.0 0.8 1.0 1.0 0.8";
  - AdamW (0.9, 0.95), weight decay 0.1, WSD with "2,000" warmup steps and decay ratio "0.2", context 8192, Qwen2
    tokenizer.

**Results (verbatim, with location).**
- MoE, Table 1, average of 13 benchmarks. §4.2: "NITP yields average score improvements of 0.8, 2.1, and 2.7 points for
  the 1.9B, 3B, and 9B models, respectively". The averages are 26.65→27.46, 31.37→33.49 and 40.27→42.94.
- Abstract: "On a 9B MoE model, NITP achieves a 5.7% absolute improvement on MMLU-Pro, along with gains of 6.4% on C3 and
  4.3% on CommonsenseQA, with approximately 2% additional training FLOPs".
- Dense, Table 2, average of 7 benchmarks: 24.42→25.44 (0.5B), 31.91→33.70 (2B), 37.18→38.53 (3B).
- 45B-A5.5B, v1 App. C, Table 5: "increasing the average score from 52.36 to 54.02". The model was "trained for 240B
  tokens", and "λ=0.6 works best". This appendix was removed in v2 and v3, with no reason given.
- Validation loss, v3 App. D: "NITP achieves nearly identical validation cross-entropy loss to NTP across model
  configurations: 3B MoE obtains 2.006 vs. 2.006 (PPL 7.43 vs. 7.43), 9B MoE obtains 1.841 vs. 1.840 (PPL 6.30 vs.
  6.30), and 3B Dense obtains 1.884 vs. 1.882 (PPL 6.58 vs. 6.57)".
- Trajectory, Fig. 1(c–d). These plot the average of MMLU, C3, C-Eval and ARC-C for the 9B MoE and the 2B dense model
  (App. B), at 1024 × 8192 tokens per step. Read from the figure:
  - before about 13k steps the two curves sit within about 1–2 points, and the dense curves show no consistent gap;
  - at 40k steps the labelled gaps are "+3.32" (MoE) and "+3.38" (dense).
  - The effective rank of the two runs separates only after its peak at about 2.5k steps (Fig. 1a).
- Ablations, all on the 3B MoE (Table 3; v3 Tables 6–7). The metric is the average of MMLU, MMLU-Pro, CSQA, BBH and
  LCBench: baseline 21.10, NITP 23.58.

  | Variant | Score |
  |---|---|
  | MSE loss | 19.38 |
  | Current-step target (t→t) | 18.75 |
  | "Generic Cosine Reg." | 20.79 |
  | Embedding target | 20.72 |
  | Target layer 2/17 | 22.01 |
  | Target layer 6/17 | 22.12 |
  | Target layer 8/17 | 21.22 |
  | Stop-gradient "Disabled" | 18.23 |
  | No projector | 20.64 |
  | NITP started at step 1000 / 2000 / 3000 | 21.22 / 21.40 / 20.17 |

  On the start step, v1 App. I says "applying NITP from step 0 yields the best overall results".
- Cost, App. F.4: "The NTP baseline takes 16h 1m, while NITP takes 16h 18m … approximately 1.8% wall-clock overhead"
  (9B MoE, 5k steps).
- Limitations (§5): "further validation on more models is required to fully confirm this robustness".

**What was held equal.**
- §4.1: "within each comparison NTP and NITP share an identical token budget". Optimizer, schedule, batch and context are
  the same (Table 4).
- One run per arm; no seeds or error bars are reported.
- Token budgets appear in v1/v2 Table 4 ("#tokens(B)") and were dropped in v3:
  - 105B, 200B and 330B for the MoEs (0.3B, 0.5B and 1B active);
  - 200B, 330B and 330B for the dense 0.5B, 2B and 3B.
- That is 350–1,000 tokens per active parameter and 25k–50k steps.
- The metric is few-shot accuracy averages; loss is equal between the arms.

**Normalized to our metric.** I interpolated each family's own NTP average against 6·N_active·D between adjacent sizes.
- The end-of-run gains are worth:
  - MoE (0.3B / 0.5B / 1B active): 1.22× / 1.33× / 1.43×;
  - dense (0.5B / 2B / 3B): 1.29× / 1.15× / 1.11×.
- The median is 1.26× in benchmark-equivalent compute, and 1.00× in loss (App. D).
- Those are end-of-run values after 25k–50k steps and 105–330B tokens. The paper's own Fig. 1 shows the benchmark gap
  opening mostly after about 13k steps.
- Chrysalis 6 trains 7,238 steps on 1.9B positions.
- Our eval suite is partly loss-type (bits per byte on GSM8K, MATH and HumanEval), where the paper's evidence is 1.00×.
- Our screens agree:
  - at 204 steps, NITP's validation-loss gain was large;
  - by 492 steps it had shrunk to noise, matching the paper's equal end-of-run loss;
  - neither screen reached the steps where the benchmark gap opens.
- **Supported for the target: 1.05×**, with our small projector at 0.9% of FLOPs. That is the existing value; the new
  evidence pulls it neither up (benchmark gains accrue past our run length) nor down (no measured loss).

**Our screens** (results/2026-10-01_screens/report.txt).
- Setup:
  - `experiments/screen.sh`: `nitp) set=,nitp=1.0`;
  - 204 and 492 steps of 262,144 positions, paired with the baseline;
  - a d→d SiLU projector (chrysalis/model.py:1305) instead of the paper's SwiGLU-4d head;
  - no token superposition.
- 384×6: "multiplier 1.23x  final +0.1986*  core +0.0276*  answer +0.3642*"
- 512×8: "multiplier 1.03x  final +0.0309  core -0.0067  answer -0.0567"
- Noise floor: "final 0.1196, core 0.0268, answer 0.2124".

**Replications.**
- No independent replication exists. Semantic Scholar lists three citing papers (2609.38149, 2608.08888, 2607.17019);
  none runs NITP. The OpenReview reviews (forum oPQmCKS1tV) sit behind a challenge page and were not read.
- Nearest independent evidence, both from other groups:
  - **NextLat** (2511.05963) is a self-predictive latent loss. At 1.3B on 100B FineWeb-Edu tokens (Table 2) the average
    was "GPT … 58.82", "NextLat (d=1) … 58.79" and "NextLat (d=2) … 59.21". FineWeb-Edu perplexity went from 10.52 to
    10.83 and 10.88, and the authors say "these improvements are not consistent across tasks".
  - **SIGReg** (2607.17019) is an anti-collapse regularizer, tested at 110M on 10B tokens. It "reduces hidden-state
    pairwise-cosine anisotropy by 38% … Perplexity increases by less than 0.35% in every pair, with no consistent
    zero-shot loss".
- Like NITP's own "Generic Cosine Reg." control, SIGReg shows that geometry alone buys nothing.

**First principles at the target.**
- **Where the gain comes from.** NITP's own controls rule out its "null-space / anisotropy" story as sufficient: the
  generic regularizer scores 20.79 against the 21.10 baseline, and same-position alignment scores 18.75. What works is
  a temporally shifted, stop-gradient regression target: the next token's embedding in local context.
- **What it adds.** The model gets a dense, low-variance auxiliary signal on its final state. Without it, that state is
  supervised only through a softcapped 65,536-way softmax.
- **Compute.** Our d→d head is 12d² = 7.08M FLOPs per position, 0.87% of the run. The paper's SwiGLU-4d head is
  72d² = 42.5M, 5.2% of the run. The paper's "~2%" is measured at d = 1280 with a 152k vocabulary.
- **Memory.** One fp32 target of 16,384 × 768 = 50 MB per micro-batch.

**Interactions with the target's components.**
- **Token superposition.** The start-step ablation says NITP has to act from step 0. In Chrysalis 6, steps 0–1,446 are
  bags of 8, so the implicit target there is the next *bag's* shallow state. NITP with bags is untested anywhere.
- **Depth growth.** The target layer is round(0.2·layers) = 2 both before and after the growth: model.py:1304 runs again
  on the rebuilt model in train.py `grow()`. Layer 2 is in the kept first group, so the target is the same physical
  layer before and after. At 2/12 = 17% it sits inside the paper's beneficial band (Table 6: 2/17 → 22.01,
  4/17 → 23.58, 6/17 → 22.12, all above 21.10).
- **MoME** sits in the attention layers (3, 7, 11), after the target layer, so there is no conflict.
- **Block AttnRes.** The target is the summed residual stream (model.py:1403).
- **Muon.** The paper used AdamW; NITP under Muon is untested.
- **Row 2 (entropy-weighted CE)** scales the cross-entropy by (1+H)^γ, which shrinks NITP's effective weight unless the
  token weights are normalized.

**Cost.**
- Compute: about 1% of wall-clock with our head, or about 5% with the paper's head.
- Engineering: none; it is already built behind `nitp=`.

**Overlaps.**
- SimReg (16-unknowns) is also a final-state geometry loss; their gains may not add.
- Token superposition occupies NITP's critical early window.

**Below high because:**
- one group, single seeds, code unreleased;
- the 45B result and the token budgets were removed in later versions, unexplained;
- the paper's own trajectory shows little gap at our step count;
- our screens were short and used a smaller projector;
- NITP with bags is untested.

**To raise it:** an independent replication with benchmarks, or any run of at least 10k steps on a stack with
superposition.

**If pulled:**
- the paper's SwiGLU-4d projector, or keep d→d and accept the deviation;
- λ = 1.0, cosine loss, stop-gradient kept;
- target layer 2;
- on from step 0, through the bags.

---

## 2. Entropy-weighted cross-entropy (MiLe), new

**Source.** Su et al., "MiLe Loss: a New Loss for Mitigating the Bias of Learning Difficulties in Generative Language
Models", NAACL Findings 2024, arXiv 2310.19531 (v7).

**Method (verbatim).**
- §3.3, Eq. 6: "L_IL = −(1 − Σ_j p_j log(p_j))^γ log(p_{t_i})".
- On the scaling factor: "(1−Σ_j p_j log(p_j)) is bounded in [1, 1+log(N)]".
- §4.2: "γ is set as 1.0 for both Focal Loss and the proposed MiLe Loss, unless explicitly stated otherwise". Also "all
  models are pretrained with 100B tokens".
- The 468M and 1.2B models are "identical to those of the 410M-parameter and the 1.0B-parameter models outlined in
  Biderman et al. (2023)" (Pythia). The 6.7B is LLaMA-7B.
- Training is AdamW at 3e-4, cosine, 2k warmup.

**Results (verbatim, with location).** Table 4 reports the average of 8 tasks (BoolQ, HellaSwag, LAMBADA, OBQA, PIQA,
SIQA, StoryCloze, Winogrande) at 0 / 1 / 5 shots:

| Size | Cross-entropy | MiLe | Focal |
|---|---|---|---|
| 468M | 49.14 / 48.48 / 47.68 | 49.93 / 49.63 / 48.92 | 49.54 / 48.87 / 48.51 |
| 1.2B | 51.69 / 51.79 / 51.83 | 52.48 / 52.13 / 52.70 | 52.72 / 52.59 / 52.82 |
| 6.7B | 57.59 / 57.70 / 58.66 | 57.97 / 58.39 / 59.68 | 57.57 / 57.27 / 58.52 |

- LAMBADA at 0-shot: 39.10→41.34, 45.76→47.37 and 55.54→57.73.
- Table 8 (6.7B on 200B tokens): 60.27→61.23, 60.96→61.27 and 61.75→63.08.
- Table 7 (6.7B, Pile perplexity by γ): "γ 0 0.5 1 2 5 / PPL 5.473 5.467 5.492 5.608 6.317".
- §5.1: "when γ increases from 0 to 5 for the 468M-parameter model or increases from 0 to 2 for the 1.2B-parameter/6.7B
  -parameter models, the performances of MiLe Loss consistently surpass those of Cross-Entropy Loss".
- MMLU (Table 6, 6.7B, 5-shot): "+0.32%, 1.28%, and 0.91% for the field of STEM, Humanities, and Other". Social Sciences
  declined.

**What was held equal.**
- Same data (the Pile, 100B tokens), architecture, optimizer and schedule; only the loss changes.
- One run per arm; evaluated with lm-evaluation-harness.

**Normalized to our metric.** I interpolated cross-entropy's average against compute; the models share 100B tokens, so
compute scales with parameters. At 0 / 1 / 5 shots:

| Size | Multiplier |
|---|---|
| 468M | 1.34× / 1.39× / 1.33× |
| 1.2B | 1.26× / 1.10× / 1.25× |
| 6.7B (slope extrapolated from 1.2B→6.7B) | 1.12× / 1.22× / 1.29× |

- **Closest regime.** The 6.7B run on 100B tokens has 15 tokens per parameter; ours has about 20 per active parameter.
  It gives about 1.2× in accuracy-equivalent compute.
- **Loss.** At γ = 1, loss is 0.0035 nats worse (Table 7), roughly 0.96× in loss-equivalent compute. That hits the
  bits-per-byte half of our suite.
- **Supported for the target: about 1.1×**, CORE-weighted. γ = 0.5 is the loss-neutral fallback: perplexity 5.467
  against 5.473, and still above cross-entropy in Fig. 2. Its accuracy gain is not tabulated.

**Replications.**
- None found. Semantic Scholar lists 7 citing papers; none re-runs MiLe in from-scratch pretraining.
- 2503.09202 cites it and warns it "runs the risk of excessively favoring tokens that are simply hard to learn or
  ambiguous".
- TF-IDF-weighted cross-entropy (2609.11029) is the nearest relative. It is fine-tuning only and neutral on quality.

**First principles at the target.**
- **Mechanism.** It is focal-type reweighting by predictive entropy. It upweights positions where the model is uncertain
  (content words, entities, rare tokens; Fig. 3 shows lower perplexity on "medium" and "difficult" tokens) and
  downweights confident ones. The 15-tokens-per-parameter run covers our regime.
- **Compute.** H = logsumexp − Σ p·z is one more running sum per row in the fused head kernel's existing online-softmax
  pass. That is about 1 FMA per logit against 1,536 matmul FLOPs per logit, roughly 0.07% of the head.
- **Backward.** Each row's (p − y) is scaled by w, plus an entropy-gradient term if w isn't detached. Eq. 6 has no
  stop-gradient; which form the authors trained is unstated.
- **Memory.** One float per row.

**Interactions with the target's components.**
- **Token superposition.** The evidence is for single-label next-token prediction, so the bags keep plain multi-hot
  cross-entropy.
- **NITP.** Normalize w to mean 1 per batch so NITP's λ keeps its meaning.
- **Data mix.** Code positions have low entropy, so code is relatively downweighted. That touches the "more code and
  math" row and HumanEval bits per byte.
- **Softcap.** The entropy is that of the softcap-15 distribution.

**Cost.**
- Compute: about 0.
- Engineering: a Triton kernel edit, a PyTorch reference (extend `softcap_ce_reference`) and a numerics test.

**Overlaps.**
- 13-kernels' sampled-softmax head early in training: entropy needs the full softmax.
- 14-speedruns' asymmetric softcap: it changes the entropies.

**Below high because:**
- one group, unreplicated in two years, single seeds;
- per-task deltas are about 1–2 standard errors;
- Focal beat MiLe at 1.2B;
- loss worsens at γ = 1;
- the baseline is a 2023 recipe (AdamW, cosine), not ours (Muon, WSD).

---

## 3. Checked, no row (each verified at its primary source)

### Multi-token and future-prediction objectives

- **MTP variants (2505.22757, 2608.00434, 2505.10518):** the brief's ruling stands.
  - nanochat LOG 2026-01-12: "GPU Memory | 34 GB | 47 GB", "val/bpb (wall clock) | baseline | noticeably worse",
    "Negative result for nanochat".
  - AdaMTP only adapts "Llama-3.1-8B, Qwen-2.5-7B, Gemma-3-12B".
  - MuToR "interleaves learnable register tokens into the input sequence".
  - At our shape, each extra head is another LM-head pass, +36.9% of FLOPs.
- **TOP, token order prediction (2508.19228):**
  - At 340M on 52B tokens: Lambada perplexity 30.34→28.76, HellaSwag 42.53→43.57 (Table 2). That is worth about
    1.15–1.25×.
  - The extra cost is "simply 2DV" forward, i.e. one more LM head: +36.9% for us. Net below 1×.
- **FSP, future summary prediction (2510.14751):**
  - Tested only at 3B on 250B tokens and 8B on 1T.
  - FSP-BCE needs another full-vocabulary head.
  - FSP-RevLM needs a reverse LM, and the authors say "we do not perform iso-compute comparisons that include the
    teacher model's (ReverseLM) cost".
  - Net below 1× at our shape.
- **NextLat (2511.05963):** at 1.3B the average went 58.82→58.79 / 59.21 while perplexity got worse (§1). At most 1.0×.

### Input masking

- **MEAP (2502.07490):**
  - 1.1B on 200B tokens (Table 1): the average went 46.2→47.8, but BoolQ alone went 53.3→59.5.
  - HellaSwag went 44.1→43.4 and PIQA 73.6→72.3.
  - Its gain is long-context retrieval, not CORE-type tasks. 1.0×.
- **Masked-input regularization (2606.06888):** this applies to the "data-constrained, compute-rich regime where models
  train for multiple epochs", where it is worth "roughly 1.3 times as much unique training data". Chrysalis 6 reads no
  source twice, so it doesn't apply.

### Token weighting and selection

- **Token selection: Rho-1 (2404.07965), ESLM (2505.19893).**
  - ESLM Table 7 (124M, time to validation loss 2.60): ESLM "11.73" / "9.91" h against "CLM 5.33" and "Rho-1 17.91".
  - ESLM's authors: "these FLOPs savings do not currently translate into wall-clock speedups".
  - Rho-1 trained from scratch ≈ standard training (HellaSwag 0.2893 vs 0.2901, ESLM Table 1).
  - Below 1× in wall-clock.
- **TF-IDF-weighted cross-entropy (2609.11029):** fine-tuning only, "preserving perplexity and downstream task
  performance". 1.0×.

### Latent and concept objectives

- **CoCoMix (2502.08524):**
  - It needs a GPT-2 124M forward pass plus an SAE for every token.
  - Concepts are "interleav[ed] with token hidden representations", which lengthens the sequence.
  - "21.5% fewer training tokens" is token-matched, not compute-matched.
  - Below 1× in wall-clock.
- **ContextLM (2510.20280):** not reopened. It belongs to the next-concept-prediction family the brief rules out: a
  ContextLM author is on the Intern-NCP team behind NCP-ArchPreview (2609.10715), whose concept module plays the role
  of ContextLM's context predictor.
  - Its own Pythia gains (cosine schedule, decayed) shrink with scale. 0-shot averages rise +1.7 / +0.7 / +0.9 / +0.3 at
    160M / 410M / 1B / 1.4B (Table 3).
  - Closest-geometry evidence, in case the lead reopens the family for small models: GPT-2 Base (768 wide, 9B
    OpenWebText tokens) went from OWT perplexity 22.38 to 20.68, against a parameter-matched baseline at 21.61
    (Table 11). The paper's headline is "20% fewer FLOPs".
- **LLM-JEPA (2509.14252):** it needs paired views ("NL-RX, GSM8K, Spider, RottenTomatoes"), plus a forward pass per
  view. Not applicable to web pretraining.

### Reinforcement objectives

- **RLP (2510.01265), RPT (2506.08007):** both continue pretraining capable models ("Qwen3-1.7B-Base",
  "Nemotron-Nano-12B-v2") with chains of thought sampled per position. A model with 94M active parameters can't produce
  useful thoughts.

### Auxiliary losses and regularizers

- **Deep supervision and early-exit losses (LayerSkip, 2404.16710):** built for "early exit inference and
  self-speculative decoding". Each exit is another LM-head pass.
- **z-loss:** PaLM §5 says it "increases the stability of training". That is stability only, and our target already has
  a softcap.
- **Label smoothing:** PaLM trains "without label smoothing", and I found no pretraining evidence of a gain.
- **Anti-anisotropy regularizers** (SIGReg, NITP's generic cosine regularizer): no gain (§1).
- **SimReg** belongs to 16-unknowns and is not covered here.

## 4. Out-of-lane pointers (unclaimed when written)

- **Full-bandwidth transformer (2608.08888):** latent feedback of the top hidden state. At 1B on 400B tokens it "match[es]
  or approach[es] standard transformers trained with roughly 1.5x more tokens". It's an architecture/recurrence change,
  so it belongs to 02-mixers, 04-residual or 16-unknowns.
- **LIFT (2609.38149):** feeds back states from a teacher; belongs to 10-distill.

## Sources

- NITP: https://arxiv.org/abs/2605.24956 (HTML v1, v2, v3); https://github.com/aHapBean/NITP (README, Fig. 1 asset)
- MiLe: https://arxiv.org/abs/2310.19531
- NextLat: https://arxiv.org/abs/2511.05963
- SIGReg: https://arxiv.org/abs/2607.17019
- TOP: https://arxiv.org/abs/2508.19228
- FSP: https://arxiv.org/abs/2510.14751
- MEAP: https://arxiv.org/abs/2502.07490
- Masked-input regularization: https://arxiv.org/abs/2606.06888
- Rho-1: https://arxiv.org/abs/2404.07965
- ESLM: https://arxiv.org/abs/2505.19893
- TF-IDF-weighted cross-entropy: https://arxiv.org/abs/2609.11029
- Token weighting for long-range LM: https://arxiv.org/abs/2503.09202
- CoCoMix: https://arxiv.org/abs/2502.08524
- ContextLM: https://arxiv.org/abs/2510.20280
- NCP-ArchPreview: https://arxiv.org/abs/2609.10715
- LLM-JEPA: https://arxiv.org/abs/2509.14252
- RLP: https://arxiv.org/abs/2510.01265
- RPT: https://arxiv.org/abs/2506.08007
- LayerSkip: https://arxiv.org/abs/2404.16710
- PaLM: https://arxiv.org/abs/2204.02311
- MTP variants: https://arxiv.org/abs/2505.22757, https://arxiv.org/abs/2608.00434, https://arxiv.org/abs/2505.10518
- nanochat log: https://github.com/karpathy/nanochat/blob/master/dev/LOG.md
- Out-of-lane: https://arxiv.org/abs/2608.08888, https://arxiv.org/abs/2609.38149
- Repo: results/2026-10-01_screens/report.txt, experiments/screen.sh, chrysalis/model.py, train.py,
  runs/chrysalis-4-rerun/log.jsonl, research/12-lossless-speedups.md

The session's web-search budget ran out during the last check (citations of ContextLM); Semantic Scholar answered it
instead.
