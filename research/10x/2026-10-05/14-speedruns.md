# 14-speedruns: speedrun archaeology (2026-10-05)

Lane: every trick behind the current training-speed records, each with its measured gain, judged for Chrysalis 6
(Chrysalis 4's geometry and wall-clock on one RTX 5090). Sources: modded-nanogpt (tracks 1, 2 and 3, merged records
and open PRs to 2026-10-04), nanochat's time-to-GPT-2 leaderboard and dev/LOG.md, OpenAI Parameter Golf, the Marin
speedrun data, and NanoGPT Slowrun. Tricks already in Chrysalis, ruled out in the brief, or claimed by another lane are
listed at the end with their speedrun numbers only.

| Lever | Expected | Confidence | Evidence |
|---|---|---|---|
| Copy-pointer output mixture: one pointer head on the final hidden state over the document's earlier tokens, mixed into the softmax (from the end of the bag phase) | 1.10× | low-medium | modded-nanogpt PR #379 (CPLM): 1050 vs 1194 steps at equal val, 36.01 vs 40.58 s same node; PR #376, #378 (document-local copy); continuous cache on a 247M transformer, arXiv 1911.00172 Table 1 |
| EMA-Nesterov lookahead wrapper around Muon + AdamW | 1.04× | medium | arXiv 2605.25395 Table 2 (60M–1B, Muon base tuned without it); optimizer track #39 (3125 steps vs 3250 for tuned Muon), #40; GPT-2 Medium track PRs #128, #129, #137 (lookahead/smoothing wrappers, −1.8% steps) |
| First-order meta-gradient across the two halves of each step's micro-batches | 1.03× | low | NanoGPT Slowrun PR #98 (−0.018 to −0.022 val, 4 seeds), PR #99 (−0.009 to −0.014, recipe otherwise unchanged); random-direction and ascent controls |
| Dual-timescale Muon momentum (rails 0.85 and 0.98 blended to a ~30-step mean age, enabled at ~38% of training) | 1.02× | low-medium | optimizer track PR #339 (2690 → 2635 steps, n=8; second fleet 2645); ANVIL twin-rail velocity in track-1 record #92; AdEMAMix arXiv 2409.03137 (Adam analog) |
| Prefix-token auxiliary target (the longest byte-prefix token of each target as a second CE target) | 1.01× | low | modded-nanogpt record #88 / PR #337: −3.09 millinats at 1375 steps (n=10 vs 10); kept in the record-92 loss |
| Mimetic V–O initialization (W_V·W_Oᵀ ≈ −0.05·I per head instead of a zero output projection) | 1.01× | low | modded-nanogpt record #64 / PR #214: 1555 vs 1575 steps (n=7 vs 7); arXiv 2305.09828 (vision) |

Counts: 6 rows added, none raised or lowered (the lane started empty).

How the numbers are normalized: the speedruns fix a target loss and report wall-clock or steps. A wall-clock ratio at
equal loss is the METRIC's multiplier directly; a step ratio is converted with the measured per-step overhead. None of
the speedruns measure CORE (nanochat does, but its relevant runs here are qualitative), so every row's benchmark effect
is argued from mechanism and marked as missing evidence.

---

## 1. Copy-pointer output mixture (CPLM) — 1.10×, low-medium

**Source.** modded-nanogpt PR #379, "Track 1: CPLM on #360 (-4.57s, -11.25% same hardware)", opened 2026-10-02 by
Nathan Godey and Yoav Artzi ("Paper coming soon!"), open, not merged. Code: `track_1_short/cplm_copy.py`,
`perf/kernels/cplm_cross_entropy.py`.

**Verbatim (PR body, "Result" table):**
- "| **this PR (CPLM, 1050 steps)** | **8** | **36.009 ± 0.039 s** | **3.2769 ± 0.0016** |"
- "| record 92 (1194 steps), same node | 13 | 40.575 ± 0.024 s | 3.2765 ± 0.0016 |"
- "| **delta** | | **−4.566 s (−11.25 %)** | +0.33 millinats (Welch p = 0.66) |"

**Verbatim (PR body, "Change" section and its compute note):**
- "The next-token distribution is a mixture of the LM softmax and a pointer over the document's previous tokens:
  p(y) = p_lm(y) · (1 − α(1 − a_sink)) + α · p_copy(y)"
- "**Pointer:** one head (d = 128) on the final hidden state. It does document-masked attention over previous tokens
  (2048-token band in training), plus a learned sink whose mass `a_sink` returns to the LM."
- "+196,737 parameters (2×128×768 + 129). … Compute: ≤ ~0.8 % of training FLOPs. Measured +1.3 % per step on
  4×GH200, so it nets out to the 11.25 % from 12 % fewer steps."
- Code docstring (`cplm_copy.py`, `copy_sink_probs`): "Returns p_copy [N] = sum_j attn[i, j] * [input_seq[j] ==
  target_seq[i]] and a_sink [N]."
- Disclosure table: 1035 steps gave 3.2806 (n=3) and 1040 gave 3.2794 (n=4) on the same node, so the step count was
  chosen there; the shipped 1050 is the first that clears the gate.

**Held equal.** Same 8×H100 node, runs alternating with record 92, same data stream, same recipe (record 92 already
has a 65B-parameter hashed n-gram table, value embeddings, MUDD connections and XSA); only the output distribution and
the step count change. Metric: FineWeb validation cross-entropy. Scale: GPT-2-small-class trunk, ~0.3B tokens.

**Normalized.** Equal final loss (+0.33 millinats, p = 0.66) in 1.137× fewer steps at +1.3% per step: **1.127×
wall-clock**.

**Independent and related evidence.**
- Same idea at evaluation only, another author (cyrusghane): PR #376 mixes a document-local copy distribution into the trained
  record's softmax at the final validation; "On identical weights this is worth 0.0031 val loss".
- PR #378 (another author, josusanmartin): the document-local copy candidate as an input feature, "-1.174 s (-2.91%)" (stacked on
  #375).
- Continuous cache on a transformer (Khandelwal et al., arXiv 1911.00172, Table 1): "Base LM (Baevski & Auli, 2019)
  17.96 18.65 247M" and "+Continuous Cache (Grave et al., 2017c) 17.67 18.27 247M" (test perplexity −2.0%, ≈−0.021
  nats, evaluation-time only, no training). Section 4.1: "Gains from interpolating with the continuous cache are smaller
  than reported in the original setting that used LSTMs, perhaps because self-attentive language models can learn to
  perform such queries."
- No failed replication found. No benchmark numbers anywhere.

**Mechanism at the target.**
- Chrysalis 6 has full attention in 3 of 12 layers; the 9 Gated DeltaNet layers hold a fixed-size state, which recalls
  exact earlier tokens poorly. A pointer gives exact in-document copying a direct path to the output, with its own
  gate, so the trunk does not have to route a copied token through the residual stream. The kNN-LM note says
  attention captures part of this; a 3:1 hybrid captures less than an all-attention model.
- It targets the slices Chrysalis is weakest on. CORE's reading tasks (SQuAD, CoQA) score answer spans that appear in
  the passage; LAMBADA's target word usually appears earlier; bigbench_repeat_copy_logic is a copying task; few-shot
  formats repeat answer templates; the suite's passkey probe is pure copying. research/10 records that the model "can't
  answer questions about a passage it has just read".
- Expected: 1.127× measured at 124M on 0.3B tokens. The trunk learns more copying itself with scale and tokens (the
  kNN-LM observation), and a hybrid needs the help more than an all-attention model; 1.10× is the evidence's central
  value for Chrysalis 6.

**Compute, memory and engineering.**
- Compute: q and k projections 2×768×128 per token plus one 128-dim head over the document's earlier tokens (≤4096):
  ≤0.4% of Chrysalis 6's 920.9M FLOPs per token at 12 layers. Memory: negligible.
- Kernels: a document-masked one-head pointer kernel returning p_copy(target) and a_sink (the PR's is Triton,
  portable to sm_120), and the mixture inside our fused linear-CE kernel (one extra gathered column for the copy gate).
- Interactions: the bag phase has multi-hot targets, so the pointer starts at the end of the bags (step 20%); depth
  growth leaves it alone (it reads the final hidden state); the PR keeps the copy gate under the same softcap (its kernel can
  also exempt that column). Inference and scoring on the Mac need the mixture too: cached pointer keys per position and one head per
  decoding step in generate.py and eval/core.py.

**Below high because:** one group, one scale, an open PR with no paper yet, no benchmark numbers.

---

## 2. EMA-Nesterov lookahead wrapper — 1.04×, medium

**Source.** Yau, Li, Glentis, Boreiko, Wai, Hong, "EMA-Nesterov: Stabilizing Nesterov's Lookahead for Accelerated
Deep Learning Optimization", arXiv 2605.25395 (2026-05-25); its first author's modded-nanogpt optimizer-track results
#39 and #40.

**Verbatim (paper):**
- Algorithm 1: "xt+1 = At (xt + βt mt )" and "mt+1 = γmt + (1 − γ)(xt+1 − xt )".
- Section 1: "it improves the fine-tuned Muon optimizer on NanoGPT (162M) by achieving a 6% acceleration (for reaching
  the benchmark target of 3.28 validation loss)".
- Section 4: "Our algorithm is implemented as a lightweight wrapper and does not impose extra overhead on the
  per-iteration time … The base optimizers' hyperparameters are tuned without EMA-Nesterov and are unchanged when
  adding EMA-Nesterov externally."
- Table 2 (right), validation perplexity, Muon → EMA-Nesterov + Muon, Llama models on the C4 web-text dataset: 60M (2500 iters,
  0.5M-token batch) 28.11 → 27.62; 130M (2500, 1M) 21.59 → 21.26; 350M (2500, 3M) 16.12 → 15.86; 1B (5000, 4M)
  12.22 → 12.12.

**Verbatim (optimizer track README, results table):**
- "| 12 | 3325 | 3.2790 (n=20)✓ | Muon with aux Adam, lr=.035 wd=.025 …"
- "| 36 | 3250 | 3.2787 (n=10)✓ | Tuned baseline Muon + aux AdamW hyperparameters …"
- "| 39 | 3125 | 3.2786 (n=20)✓ | Setup from #12, wrapped in EMA-Nesterov with lookahead EMA γ=.99 and scheduled
  lookahead β=.6·lr/max_lr from steps 500 to 2400"
- "| 40 | 2890(!) | 3.2788 (n=16)✓ | Setup from #30, wrapped in EMA-Nesterov … β=.3·lr/max_lr from steps 300 to 1950"
  (against #30 at 2930).

**Related wrappers by other groups (GPT-2 Medium track, 350M, wall-clock target):** PR #128 (SNOO, Meta authors)
"improves the medium WR by 60 steps (~10s)"; PR #129 (EMA of the Muon update) "23.52 min / 23.72 min = 99.1% of
PR124's time"; PR #137 combines them: "the total iterations can be decreased to 5590 (from 5610 in #129 or 5640 in
#128)". SNOO's paper (arXiv 2510.15830) reports "compute factor gains of 1.5 – 2.5×" up to 1e23 FLOPs, but with AdamW
inside; with Muon inside, its only number is the medium track's 5,690 → 5,640 iterations.

**Held equal and normalized.**
- Optimizer track: fixed architecture, data and batch; steps to 3.28. EMA-Nesterov on #12's Muon: 3325/3125 = 1.064×
  against its own base and 3250/3125 = **1.040× against the best-tuned Muon (#36)**. On the full record stack:
  2930/2890 = 1.014×.
- Paper: equal iterations and tokens; gains of 0.0176 / 0.0154 / 0.0163 / 0.0082 nats at 60M / 130M / 350M / 1B. At
  a Chinchilla-form slope (my conversion: data exponent ≈0.28 on a reducible loss of ≈0.7–1.3 nats) these are
  1.04–1.06× in tokens; the nats gain halves from 350M to 1B.
- GPT-2 Medium track: 5690/5590 = 1.018× in steps for the lookahead plus smoothing pair.
- Expected for Chrysalis 6 (Muon with Nesterov 0.95 and AdamW, 7,238 steps): **1.04×**, the tuned-baseline step
  ratio, consistent with the paper's 1B point.

**Mechanism.** Each step's gradient is taken at a lookahead point along an EMA of recent parameter updates: a low-pass
filtered trajectory direction, unlike Nesterov's one-step difference that Muon already uses inside. It is
architecture-agnostic, so the GDN/MoE/AttnRes stack does not change the argument.

**Compute, memory and engineering.**
- One parameter-sized buffer m (x_t is recovered as the lookahead point minus β·m): 1.4 GB in bf16 for 0.72B
  parameters, or less if the MoME table and embeddings are excluded. Peak today is 25.2 GB of 31.4.
- Three or four elementwise passes per optimizer step: milliseconds against a ~2 s step.
- Loop changes: move to the lookahead point before the micro-batches, then refresh the FP8 weight copies (today they
  refresh once per step, after the optimizer); copy or reset m for the grown layers at depth growth; prefill after
  the bag phase (as #39 starts at step 500); scale β by lr/max_lr and switch it off before the decay, as #40 does.
- Overlap: rows 2 and 4 both lengthen the optimizer's memory of the trajectory; their gains may not multiply fully.

**Below high because:** the paper and the optimizer-track results come from one group; no benchmarks; the gain is
small and its nats shrink at 1B.

---

## 3. First-order meta-gradient across micro-batch halves — 1.03×, low

**Source.** NanoGPT Slowrun (qlabs-eng/slowrun), PR #99 (tiny track, record #15, 2026-09-05) and PR #98 (1-hour
track, record #21), by Xingyu Dang.

**Verbatim (PR #99):** "Each optimizer step splits its 32-sequence device batch in two halves of 16. The gradient of
the first half is taken at the current weights, a temporary step of fixed L2 norm is applied along it on the MLP
matrices, the gradient of the second half is taken at that adapted point, the temporary step is undone, and the
optimizer receives the mean of the two gradients". Per-seed val loss, baseline → this script: "3.3095 … | 3.2954",
"3.3046 … | 3.2958", "3.3070 … | 3.2939", "3.3101 … | 3.2984"; "The recipe's dropout, weight decay, and schedules are
unchanged from the baseline". "Timing: the episode adds 8-14 ms to a 270 ms step."

**Verbatim (PR #98):** "Gain on the same seed: 0.019 / 0.018 / 0.022 / 0.020; fixed-seed run-to-run noise is about
0.001." "The episode is a faster optimizer for most of training rather than a better end point: the per-pass validation
loss is 0.09 below the baseline after the first pass, 0.02-0.04 through the middle, and meets it in the last two
passes". "a random direction of the same norm gives the unchanged-script loss (3.1998), the ascent direction is worse
than it (3.2035)". "Only the every-step form does this (every 16, 8, or 4 steps gain 0.002-0.003, every 2 steps
0.005)". "Step norms 0.3-0.5 work and 1.0 hurts". In #98, dropout (0.1 → 0.05) and stochastic depth (0.05 → 0) moved
with it; #99 is the clean comparison.

**Held equal.** Same seeds, node and recipe; 100M FineWeb tokens read for many passes (the slowrun's data-limited
regime); tiny track a 300M transformer, 1-hour track 2.7B.

**Normalized.** In that regime twice the time buys 0.045 nats (two-hour record #4, 3.150, against the same-era 1-hour
record #20, 3.195), so 0.019 nats is worth ~1.34× compute there. Chrysalis 6 reads every token once at ~20 tokens
per active parameter, a different regime: the regularizing part of the gain will not carry over; the early-training acceleration (0.09 nats after the first pass)
is the part that can. Expected **1.03×**.

**Mechanism.** To first order the second half's gradient picks up −η·H_B·d_A, the gradient of the agreement between
the two halves' gradients: the Reptile/first-order-MAML term that favors directions which help other batches too. The
controls (random direction: no gain; ascent: worse) rule out noise injection and SAM-style sharpness effects.

**Compute, memory and engineering.** Chrysalis 6 already accumulates 16 micro-batches per step, so it fits the loop:
after micro-batch 8, apply θ −= η·g/‖g‖ on the Muon matrices (router and MoME table excluded), refresh FP8 weight
copies, run micro-batches 9–16, restore. Two extra passes over the Muon weights per step, one buffer for the direction.

**Below high because:** one group, a data-limited multi-epoch regime, no single-pass test, no benchmarks.

---

## 4. Dual-timescale Muon momentum — 1.02×, low-medium

**Source.** modded-nanogpt optimizer-track PR #339, "Bi-Maxwell dual-timescale momentum — 2635 steps (n=8)" (open;
record README `results/20260713_bimaxwell_2635/README.md`); ANVIL in track-1 record #92.

**Verbatim (record README):**
- "M_fast.lerp_(g, 1 - 0.85) … M_slow.lerp_(g, 1 - 0.98) … M_eff = 0.4385 * M_fast + 0.5615 * M_slow # kernel mean
  age ~30 steps"
- "Kernel shape: validated at mean-age parity with the baseline (age 19), where two different parameterizations
  (0.85/0.98 and 0.90/0.985) independently gave the same improvement — the gain comes from the kernel shape, not from
  changing the mean age."
- "Mean age 30: scanning the mixing weight over mean ages {15, 19, 25, 30, 36, 42} gives a clean single-peaked
  dose-response with the peak at 30; ages 15 and 42 both regress."
- "Enable at step 1000: enabling from step 0 regresses (+15 steps), 500 regresses, 1000 is the peak, 1150 regresses"
- PR body: "Independent same-recipe fleet on H100 (n=8): first formal pass at 2645"; "with the Tail-EMA readout
  **disabled**, the same n=8 passes the formal statistic at raw step 2690".

**ANVIL (record #92 README, part A):** "Twin-rail velocity: two EMA rails of the reduced gradient (fast rail on a
scheduled beta with plateau 0.93, slow rail on a constant long-horizon beta) held in one `[2, *chunk]` fp32 state and
blended into a Nesterov-lookahead velocity." Its ablation bundles the twin rails with the rest of the update rule:
"| ANVIL update rule vs 89-Muon | -0.47 | +4.9 | 2 | **+0.33** |".

**AdEMAMix (arXiv 2409.03137, abstract, Adam):** "a 1.3B parameter AdEMAMix LLM trained on 101B tokens performs
comparably to an AdamW model trained on 197B tokens (+95%)". That is with Adam; on Muon the measured gain is the
2% above.

**Normalized.** 2690/2635 = 1.021× in steps (1.017× on the second fleet), at 124M on the optimizer track's fixed
architecture, data and batch; per-step time unchanged ("two extra `lerp_`s per hidden matrix"). Expected **1.02×**.

**Mechanism.** At 262k tokens per step, gradients are noisy late in training; a fat-tailed memory averages more of
them without the lag of one slow EMA. Enabling from ~38% of training matches the finding that deep memory hurts while
the landscape moves fast (early, and for Chrysalis 6 through the bag phase).

**Bearing on the locked row "Muon momentum 0.98 + Muon-VS" (07-optimizer).** A single β = 0.98 has a mean age of 49
steps; in this family's scan, mean age 42 already regresses against 30 (124M, 2.6k steps). The two rows are
alternatives, not a stack; this is for the lead to weigh.

**Compute, memory and engineering.** One more momentum buffer per hidden matrix (+1.2 GB in bf16 for ~0.6B Muon
parameters) and one more lerp, which fits our fused Triton momentum kernel.

**Below high because:** one optimizer-track context at one scale (ANVIL's share isn't isolated); no benchmarks.

---

## 5. Prefix-token auxiliary target — 1.01×, low

**Source.** modded-nanogpt record #88 (2026-07-13), PR #337 by jvarho; record #92's loss keeps it ("sampled softmax +
prefix-CE + fused kernel").

**Verbatim (PR #337):** "instead of using a future token, it uses the "prefix token" which is defined here as the
token corresponding to the longest byte prefix of the current token. Seems to stack with MTP". Table (1×H100):
"|Baseline|1390|5|…|3.27894 +/- 0.00176|0.14782", "|Baseline-|1375|10|…|3.28091 +/- 0.00238|0.85960",
"|PTP|1375|10|…|3.27782 +/- 0.00126|0.00029". README: record #87 1.256 min → #88 1.243 min.

**Normalized.** At equal steps −3.09 millinats; at 15 fewer steps it beats the 1390-step baseline by 1.1 millinats:
≥1.011× steps at equal per-step time.

**Mechanism.** Under BPE, a token's longest prefix token shares its spelling and often its morphology; the extra target
spreads gradient across related output rows, which helps rare tokens most. With 65,536 tokens, most multi-character
tokens have a prefix token.

**Compute, memory and engineering.** One more gathered logit per position in the fused linear-CE kernel (the
log-sum-exp is shared), plus a prefix-token lookup table from the tokenizer. Skip it during the bag phase, whose
targets are multi-hot.

**Below high because:** one source, 124M, no benchmarks.

---

## 6. Mimetic V–O initialization — 1.01×, low

**Source.** modded-nanogpt record #64 (2026-01-30), PR #214, citing Trockman & Kolter, arXiv 2305.09828.

**Verbatim (PR #214):** "initialize attention V and O projection weights with negative identity structure"; "beta ≥
0.10 was too aggressive, destabilizes training"; "Mimetic initialization on Q-K showed no gain". Record 1555 steps:
losses mean 3.2783, time 96.553 s (n=7); baseline 1575 steps: mean 3.2777, 97.711 s (n=7); "Baseline at 1555 steps (no
mimetic init) - fails" (p = 0.1149, n=10). The paper's abstract reports its gains "particularly on vision tasks".

**Normalized.** 1575/1555 = 1.013× steps; 97.71/96.55 = 1.012× wall-clock.

**Mechanism at the target.** Chrysalis zero-initializes both mixers' output projections (attention and Gated DeltaNet,
`Proj(..., zero=True)`), so each mixer starts as a no-op; a −βI V–O product starts the residual-subtracting pattern that trained attention develops. With
GQA (two KV heads for six query heads), the identity is set per (value head, output head) pair; Gated DeltaNet's v and
o can take the same init. The sigmoid output gates and Attention Residuals sit between, so the transfer is thinner than
at 124M.

**Below high because:** one source at 124M, ~1%, no benchmarks; the paper's evidence is mostly vision.

---

## Speedrun tricks checked and not rows

| Trick | Speedrun evidence (verbatim numbers) | Verdict for Chrysalis 6 |
|---|---|---|
| SOAP-Muon, preconditioned every step (optimizer track) | #11 3225 → #14 3150 ("SOAP preconditioning before Muon orthogonalization … for the MLP weights"); #41 2875 → #44 2750 (SOAP-Muon on all hidden matrices, retuned β2s, other modules removed) | ~3% fewer steps at 124M. At our shapes ~800 matrices (33 experts × 2 × 11 MoE layers, plus mixers) need fp32 covariance updates and eigenbasis refreshes at 768–1024; even every 10 steps that is a large share of a ~2 s step. Net <1× on wall-clock |
| Norm-constrained Muon (MuonH/hyperball), u/w floor, radial brake, RowFloor | Optimizer track #37 MuonH 3250 = tuned Muon #36 3250; #20 3030 → #29 2990 (radial brake); #45 2720 → #46 2690 (RowFloor + CWD); nanochat LOG 2026-01-29: "MuonH for matrix params \| Worse than baseline"; Marin speedrun, MuonH (Kaiyue Wen, its proposer) vs Muon (Calvin Xu), same geometry: −0.0028 / −0.0022 / −0.0006 / −0.0083 bpb at 130M / 300M / 520M / 1.2B (≈1.05 / 1.05 / 1.02 / 1.28× by local slopes) | Mixed: positive in the proposer's runs, null in the tuned optimizer track, negative in nanochat. An alternative to the locked weight-decay row, not an addition. ≈1.0–1.05×. Lab-paper side: 07-optimizer |
| Muon momentum cooldown in the decay | Optimizer track #30, #44 (bundled); README: "The final Muon momentum cooldown is probably irrelevant to the accepted #46 step"; nanochat round 2 "Muon momentum warmdown 0.97→0.90" (bundled) | Never isolated. ≈1.0× |
| Muon variants | Optimizer track: NorMuon #10 3250 = tuned Muon 3250; Muown #23 3075; DynMuon #28 3175; Contra-Muon #11 3225 ("p-value vs. #9 is p=0.69"); Muon² #7 3325; Shampoo 4100; PSGD 3375. Track 1: Polar Express #38 2.483 → 2.476 min; NorMuon #41 2.358 → 2.345 min. nanochat 4e014d3: MuonEq and Muon+ "very slight improvements at both d12 and d24". Slowrun MuonEq-R: 3.214 → 3.211 (1 h), 3.197 → 3.188 (2 h) | ≈1.0–1.02×, matching research/11's verdict. Track 3's 1.208× (2690 vs 3250) comes from stacking ~10 such pieces, SOAP-Muon included |
| ReLU² instead of SwiGLU | nanochat LOG 2026-02-05 (d12, d24): SwiGLU "Worse on all measures — step efficiency, wall clock time, and FLOPs"; Marin nano ablation (150M, 1.53e17 FLOPs): ReLU² 1.31563 vs 1.31556 bpb; Slowrun: "Use swiglu activation" 3.349 → 3.335 (1 h) and 3.428 → 3.410 (tiny); Primer (arXiv 2109.08668, Fig. 5, 110M): "squared ReLU is better than these GLU variants"; LatentMoE (arXiv 2601.18089, Table 2) runs Squared-ReLU experts at 95B and 73B, SwiGLU at 16B, no head-to-head | Contested across four sources. ≈1.0×. PolyNorm and xIELU are 15-labs' |
| Tied embedding and head early, untied at 2/3 | Record #51 (PR #175): "55 fewer steps", 127.1 → 123.9 s, confounded with FP8 scale retuning ("Applying the scales in this Record to PR#172 without tying … mean=3.2755"); record #53 (PR #178): untie at 2/3 bundled with MTP. Rationale (PR #178): the sparse embedding gradient "benefits from tagging along with the lm_head gradient early … This sparsity was previously handled by scaling up the lr 75x" | An alternative fix for the same problem as the locked "Embedding LR 0.1, no decay" row; pick one, don't stack. ≈1.02× at 124M |
| QK gain (a learnable per-head gain after QK-norm) | Parameter Golf PR #1413: QK_GAIN_INIT 4.0 → 5.0 gives 1.08563 → 1.08486 bpb without TTT; the baseline's init is 1.5 (`train_gpt.py` line 60); nanochat rounds 1 and 2: "q,k *= 1.15", then 1.2 (bundled) | Those models use 64-dim heads (at unit gain the largest logit is √64 = 8); ours are 128-dim (√128 ≈ 11.3), so they were relieving a tighter constraint. ≈1.0–1.01×. One thing to check: our QK-norm gains are under weight decay, which pulls them toward 1 |
| Backout | Track 1 #40 (bundled with tuning); GPT-2 Medium #15: 23.08 → 23.03 min; nanochat LOG 2026-01-16: "Backout \| No improvement"; nanochat round 2 (bundled) | ≤1.01× |
| Asymmetric logit softcap 23·σ((z+5)/7.5) | Record #54: 1.988 → 1.940 min; nanochat LOG 2026-01-16: "Asymmetric softcap \| Slightly worse \| … May only help with FP8"; Parameter Golf AsymLogit bundled with AWQ-lite (#1945) | ≈1.0× |
| Parallel attention and MLP | Marin speedrun, parallel Llama vs the same-FLOPs hackable transformer: +0.0184 / +0.0089 / +0.0047 / +0.0082 bpb at 130M / 300M / 520M / 1.2B (worse at every size) | <1× |
| CaseOps lossless case-factored tokenizer | Parameter Golf PR #1729: 1.0678 vs PR #1626's 1.0719 bpb, together with a late weight-decay taper, at an 8,192-token vocabulary | At 65,536 tokens the case-split waste is smaller. ≈1.0–1.01×. A tokenizer change (06-tokenizer) |
| Exact-match retrieval hints from a training-corpus index | PR #367: 21.555 ± 0.026 s vs 40.001 ± 0.040 s for record 92, same machine (1.86×); PR #380: 9.65 s with exact n-gram count chains; maintainer (ClassicLarry, PR #367): "it has poor generalization and scaling appeal … a case study on how goodharting can expose the gap between IID perplexity and generalization"; kNN-LM limits (arXiv 2408.11815): good at "memory-intensive tasks", weak on "reasoning tasks that require integrating multiple pieces of information" | The gain exploits near-duplicate text shared by FineWeb train and validation. CORE is decontaminated against our training data, and the model would need the index at inference. ≈1.0× on the METRIC |
| Tail EMA and a raised LR floor | Record #92 ablation: "ships / anneal endgame (EMA+tavg+blend+decon) \| +0.52 \| +20.2"; optimizer track #45 2750 → 2720 | Measured against an LR floor of 0.2–0.3 or a cut-short cooldown, not a decay to zero. Consistent with the brief's ruling; no overturn |
| Batch-size schedule | Record #46: 2.248 → 2.203 min; nanochat LOG 2026-02-05: "small gains were observed … Not merged for now" | Brief's ruling stands |
| MTP | Record #53 (bundled); nanochat LOG 2026-01-12: "val/bpb (wall clock) \| baseline \| noticeably worse"; Slowrun #16: 3.227 → 3.222 (data-limited) | Brief's ruling stands; 09-objectives has the new MTP evidence |
| Layer dropout | PR #348: "saves 0.2178 s (0.2825%)" | Negligible |
| Evaluation-only tricks | Canonical masking (#91), copy mixture at the final validation (#376), score-first test-time training and sliding-window evaluation (Parameter Golf) | Change scoring, not training |
| RWKV-7 speedrun fork | BlinkDL/modded-nanogpt-rwkv, last push 2024-11-17 | Outside 2025–2026 |

## Evidence for other lanes (claimed there; speedrun numbers only)

- **13-kernels (sampled softmax, FP8 head, CUDA graphs).** Record #92 ablation: "CE stack (sampled softmax + prefix-CE
  + fused kernel) | +8.80 | -2.4 | 2 | **+8.40**" (22% of the 39.9 s record), "fp8 extension (MLP+lm_head cache) |
  +5.02 | -0.4 | 2 | **+4.96**", "fwd/bwd CUDA-graph runners | +2.99 | +0.0 | 2 | **+2.99**", "optimizer tail graphs
  (tgr) | +0.84 | +0.5 | 3 | **+0.92**". The sampled softmax's candidate sets: "`P = 10,240` from step 0, 14,336 from
  681, 24,576 from 961, off at 1101" of 50,304. Also PR #371 ("Sampled LM-head gradients and truncated attention
  backward (-0.76s, -1.88%)") and PR #372 (adaptive softmax, "-2.3s, +35 steps", closed). For Chrysalis 6 the LM head
  is 6·65,536·768 = 302M of 714.6M FLOPs per token at 8 layers (42%) and of 920.9M at 12 layers (33%)
  (results/2026-10-02_chrysalis-4-rerun/log.jsonl), and it runs in BF16 while the hidden GEMMs run in FP8
  (`to_fp8` excludes it), so its share of time is larger than its share of FLOPs.
- **05-memory (n-gram tables, value embeddings).** Record #92 table-size dose grid: 84,602,880 rows 3.2791; 21,150,720
  rows 3.2825 / 3.2863; 377,280 rows 3.3149 / 3.3152; removing the table loses 35.8 millinats. PR #375 (n-gram
  token normalization) −0.42 s; −6.2 ± 1.5 millinats in its abridged single-GPU runs. PR #366 (rows in host RAM): 74.03 → 67.87
  s. nanochat LOG 2026-01-28: bigram hash "At larger scale (d25), the improvement was tiny and disappeared entirely
  when measured by wall clock time"; 2026-01-17: "the models *love* Value Embeddings". Marin nano ablation: value
  embeddings −0.0105 bpb, gating them −0.0045 more.
- **07-optimizer (weight decay, momentum).** Higher Muon weight decay keeps winning in short runs: Parameter Golf
  records moved to "WD=0.090"; nanochat round 1 "weight decay 0.2 -> 0.28" and "linear -> cosine decay"; Slowrun two-hour
  #4 "Add weight decay schedule, adjust learning rate schedule" 3.188 → 3.150. Momentum: Parameter Golf "Muon 0.97"
  (#1514) and "Muon 0.99" records; row 4's mean-age scan bears on the locked momentum-0.98 row.
- **09-objectives (NITP).** PR #348's author: "I also tested AdaRoPE, BHyT, and NITP … only layer dropout produced a
  positive result in my testing" (124M, no numbers: an anecdote, not a failed replication).
- **11-data-web.** nanochat LOG 2026-03-04, ClimbMix: "bringing it down from **2 hours 46 minutes to 2 hours 1
  minute** — a 27% reduction"; FineWeb: "CORE 0.2602 → 0.2241"; the FinePDFs/DCLM/FineWeb-EDU mix: "CORE 0.2602 →
  0.2549" (d26) and "0.199 → 0.192" (d18).
- **03-attention.** Slowrun Interleaved Head Attention: 3.222 → 3.214 (1 h), 3.203 → 3.197 (2 h). nanochat on XSA:
  "Slightly better step quality but not wall clock".
- **04-residual.** nanochat x0 lambdas: −0.0103 / −0.0077 / −0.0057 / −0.0039 bpb at d8 / d12 / d16 / d20 (gain
  shrinks with depth); Marin: residual lambdas −0.0033, x0 skips −0.0011.
- **How far 124M tricks carry.** GPT-2 Medium PR #188 copied the track-1 trainer to 350M: "giving a 25% runtime
  decrease with a subset of features and zero tuning. For reference, the full feature suite with maximum tuning gave a
  33% runtime decrease on the short track."

## State of each speedrun on 2026-10-05

- **modded-nanogpt track 1** (124M to 3.28): record #92, ANVIL2, 39.9 s, merged 2026-09-28, 1.85× over #89 on the same
  machine. Open candidates under it: #379 CPLM 36.0 s, #382 38.2 s, and the retrieval PRs #367 (21.6 s) and #380
  (9.65 s), whose CPU use the rules don't settle yet.
- **GPT-2 Medium track** (350M to 2.92): 17.35 min, record #18, 2025-12-31.
- **Optimizer track**: record #46, 2690 steps (2026-06-19), "a 20.8% speedup compared to a well-tuned baseline" (3250);
  open: #339 2635, #341 2600, #377 2580.
- **nanochat time-to-GPT-2**: run 6, 1.65 h (2026-03-14), from 3.04 h on 2026-01-29; last commit 2026-07-03.
- **Parameter Golf**: closed 2026-04-30; best 1.0565 bpb.
- **Marin speedrun**: dormant; a maintainer on 2026-09-16: "We're not really doing speedrun right now."
- **NanoGPT Slowrun**: active; 1-hour 3.183 and tiny 3.295 (2026-09-05), two-hour 3.139.

## Sources

- https://github.com/KellerJordan/modded-nanogpt (README; records/track_1_short/2026-08-30_ANVIL2/README.md;
  records/track_3_optimization/README.md)
- modded-nanogpt PRs: #128, #129, #137, #175, #178, #188, #191, #214, #337, #339 (record README at
  orange4664/modded-nanogpt@cb14c699), #341, #348, #366, #367, #371, #372, #375, #376, #377, #378, #379, #380, #381, #382
- https://github.com/karpathy/nanochat (README leaderboard; dev/LEADERBOARD.md; dev/LOG.md; commits 6ed7d1d, a825e63,
  4e014d3)
- https://github.com/openai/parameter-golf (README; records/track_10min_16mb/2026-04-06_SP8192_QK5_LegalTTT_1.0828;
  PR #1729; train_gpt.py)
- https://github.com/marin-community/speedrun (data/runs.json); marin-community/marin PR #9097 comments
- https://github.com/qlabs-eng/slowrun (README; PRs #98, #99)
- https://arxiv.org/abs/2605.25395 (EMA-Nesterov)
- https://arxiv.org/abs/2510.15830 (SNOO)
- https://arxiv.org/abs/2409.03137 (AdEMAMix)
- https://arxiv.org/abs/1911.00172 (kNN-LM, continuous cache on a transformer)
- https://arxiv.org/abs/2408.11815 (limits of kNN-LMs)
- https://arxiv.org/abs/2305.09828 (mimetic initialization)
- https://arxiv.org/abs/2109.08668 (Primer)
- https://arxiv.org/abs/2601.18089 (LatentMoE)
