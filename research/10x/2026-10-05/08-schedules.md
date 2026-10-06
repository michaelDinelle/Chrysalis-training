# 08-schedules: schedules, batch size, growth, superposition, curricula (2026-10-05)

| Lever | Expected | Confidence | Evidence |
|---|---|---|---|
| Hidden-width growth inside the depth growth (d 384 → 768 at the growth, heads fixed, SPARKLING initialization) | 1.1× | low-medium | SPARKLING 2602.02472 (Tables 1–2, Fig. 15); contra G_stack 2405.15319 §3; partial support 2605.13405 |
| Short-to-long context ramp (8 → 4,096 positions, linear over the first ~60% of steps, as windows in cu_seqlens) | 1.05× | medium | SkyLadder 2503.15450 (Tables 1, 4–6, 8, 24); Dataset Decomposition 2405.13226 (Tables 2, 5); modded-nanogpt record #13 |
| Expert-width growth inside the depth growth | 1.04× | low-medium | SPARKLING 2602.02472 (Tables 1–3, 8; App. H, M, P) |
| Longer decay with the growth kept at peak LR (growth at ~40%, 1−√ decay over the last ~45%) | 1.04× | low-medium | D2Z 2502.15938 (Table 1, Fig. 8); 2609.19107 (Table 5, App. A.4.3); nanochat warmdown 0.65; contra: our 50%-decay screen, 2511.04981 §5.2 |
| Easy-to-hard data ordering for the first ~20–30% of steps, then random | 1.02× | low | 2506.11300 §4.4; contra 2511.18903 Fig. 1, 2601.21698 |

Changes against locked.md: **raised** the context ramp (1.02× → 1.05×, low-medium → medium); **lowered** expert-width
growth (1.1× → 1.04×, confidence unchanged); **added** hidden-width growth, the longer decay, and easy-to-hard ordering.

Target numbers used below (from the repo): rung B, d 768, 6 heads × 128, 32 routed experts of width 512 (d_ff 2048 /
(top-3 + 1 shared)), first layer dense; matmul FLOPs per position ≈ 699M with 8 layers and ≈ 897M with 12 (LM head
768 × 65,536 alone is 302M of it). Throughput (research/12): bags 155.9k, 8 layers 162.0k, 12 layers 117.7k positions/s,
so the pre-growth half of the steps is **42% of the wall-clock**. FFN (dense + experts) is 32% of pre-growth FLOPs.

---

## 1. Hidden-width growth inside the depth growth (new)

Train the first half at d = 384 (same 6 heads × 128, so attention/GDN inner widths are unchanged; SPARKLING's
"Hidden 2×" decouples d from heads), then at the depth growth double d with SPARKLING's recipe: RMS-preserving copy
initialization, optimizer state kept for the old slices and zeroed for the new ones, and the new slices' LR re-warmed to
1.3× the current LR over ≤250 steps.

**Primary source, SPARKLING (ByteDance Seed + PKU, ICML 2026, arXiv 2602.02472v2):**
- Setup (§3.3, App. D, Tables 3–4): OLMoE, 24 layers, "Hidden Size 1024", "Expert Intermediate Size 512", "MoE Number of
  Experts 64", "Top-k 8"; "200 B" tokens, AdamW, "cosine learning rate schedule with a linear warmup over 3%", batch 768
  × 4096; "We perform a mid-stage width expansion at 100 B tokens". Hidden 2×: "doubles the model hidden size from 1024
  to 2048 ... leaving the head dimension and the numbers of QKV heads unchanged".
- Table 1 (Hidden 2×): Baseline (expand, from scratch) loss **2.2795**, avg **60.46**; Naive FP scaled 2.3082 / 59.25;
  **SPARKLING 2.2933 / 61.13** (12 tasks: ARC-C/E, Arithmetic, BoolQ, CSQA, HellaSwag, MMLU, OBQA, PIQA, SciQ, SIQA,
  WinoGrande). Baseline (small, d 1024 throughout) 2.3673 / 57.26.
- Table 2 (Hidden 2×): from scratch **10.80e20 FLOPs, 96 h**; SPARKLING **8.10e20, 75 h**, "25%" FLOPs saved,
  "1.29×" wall-clock. Baseline small 5.40e20.
- App. P, Fig. 15 labels (iso-compute): "compute : 75% loss gain : −0.0193". Caveat: the from-scratch point there is read
  off its own 200B-token cosine run before that run finished decaying, which flatters SPARKLING.
- §6: "a unified principle of simultaneous width and depth expansion has yet to be established."
- App. M (Muon, expert-inner only): "both RMS-preserving scaling and re-warmup remain effective under Muon". That is loss
  curves only. There are no Muon benchmarks.

**Held equal:** tokens (200B), data, recipe. Baseline: the target-width model trained from scratch. Metric: final loss
plus a 12-task average. Scale: one model, 0.9B active / 5.1B total after growth.

**Normalization to a multiplier.** Interpolating SPARKLING's own from-scratch points (small 5.40e20 → 2.3673;
Hidden 2× 10.80e20 → 2.2795; slope 0.127 nats per e-fold), the from-scratch model needs 9.7e20 FLOPs to reach
SPARKLING's 2.2933, against its 8.10e20: **1.20× realized** against **1.33× ideal** (the FLOPs saved). So about 62% of the
log-saving survives the quality cost. Benchmarks are better than from scratch (+0.67), so on the METRIC this is
conservative.
Target: with heads fixed, about 80–85% of a layer's time scales with d (projections, experts, norms, AttnRes, LM head).
The GDN chunk kernel (~1.2 ms per 16k-token micro-batch at 6 heads) and attention core (~2 ms) do not shrink with d.
So the 8-layer phase runs at about 0.6× its time, saving ≈ 0.42 × 0.4 = 17% of the wall-clock (ideal 1.2×). With the 62%
survival, that gives **≈1.12× → 1.1×**.

**Replications:**
- No independent mid-stage (iso-total-compute) replication of hidden-width growth.
- Partial support from warm-start studies, where the base model's compute isn't charged: 2605.13405 (Freiburg/ELLIS,
  dense up to 1.2B): "a 2× growth factor is the most reliable in yielding convergence speedups, with gains most
  pronounced under 20 tokens/parameter budgets". Our run is ~20 TPP.
- Contra: G_stack (2405.15319 §3, 400M → 1.1B at 10B tokens, g = 4): "G^→ [widthwise] does not offer any notable
  advantages". SPARKLING's own "Naive FP scaled" row reproduces that failure (59.25 < 60.46), and its fixes are what
  close the gap.
- 2604.04281 (single author, TinyStories): symmetric exact copies win short-horizon probes. Toy scale.

**Mechanism for the target:** the narrow half of training is mostly wasted width (the same argument as depth growth,
2609.19107 §6). The cost of a narrow start is a quality gap that SPARKLING's RMS preservation and symmetry breaking
mostly remove.

**Cost:**
- Engineering is high: every d-indexed tensor needs an expansion map. That covers the embedding (fan-out), LM head
  (fan-in), every q/k/v/gate/router/MoME-gate/GatedNorm-W1 input (fan-in), every o/down/GatedNorm-W2 output (fan-out),
  RMSNorm weights, and AttnRes pseudo-queries.
- Each map needs a numerics test that activation RMS is unchanged at the growth. FP8 casts below the 512×1024 threshold
  fall back to bf16 at d 384.
- Memory goes down before the growth and is unchanged after.

**Overlaps:**
- Composes with expert-width growth (SPARKLING "joint": 35% FLOPs saved, 1.31× realized by the same interpolation).
- Shares the growth step with depth growth and NITP's target layer (09).
- The bag phase runs at d 384.

**Below high because:**
- One group and one scale.
- The only negative replication of width growth is explained but not re-tested.
- Never combined with depth growth, GDN, AttnRes or MoME.
- Muon has no benchmark evidence.

## 2. Short-to-long context ramp (locked row; raised)

**Primary source, SkyLadder (Sea AI Lab / NUS, NeurIPS 2025, arXiv 2503.15450):**
- Method (§4.1): local causal windows "w(t)=min(w_e, w_s+⌊αt⌋)", combinable with the intra-document mask. Defaults:
  w_s 32 (App. Table 23: 8 is best), ~60% of tokens in the ramp.
- Table 1 (1B, 100B CC tokens, 8K): Random 46.3 → **50.0 (+3.7)**; **IntraDoc 47.4 → 49.3 (+1.9)**, McNemar-significant
  on 6 of 9 tasks.
- Table 4 (1B, FineWeb-Pro, 8K): **IntraDoc 54.3 → 54.8 (+0.5)**. Table 6 (32K): IntraDoc 54.0 → 54.9 (+0.9).
- Table 5 (Random masking): 120M +1.1, 360M +2.4, 3B +3.5.
- Table 8: 8K wall-clock "86.9% (−13.1%)".
- Table 24 (120M, Random): SkyLadder at 25B tokens 2.617 ≈ baseline at 50B tokens 2.616 (L_e 8192).
- Mechanism (§3.3 finding 4): "We attribute the advantage to the context window size distribution of IntraDoc, which
  implicitly increases the prevalence of shorter contexts." Also lower attention entropy, a later attention sink and
  smaller max logits (§4.6, Table 9).
- Held equal: tokens, LR schedule (cosine), batch (1M tokens), AdamW, TinyLlama/Llama architectures. CC runs repeat a
  30B pool ~3.3×.

**Independent replications:**
- **Dataset Decomposition (Apple, NeurIPS 2024, 2405.13226).** Table 2 (OpenLM-1B, 96B tokens, document-only
  sequences): Uniform **53.8**; Grow-P2 1 cycle **54.0**, 8 cycles **54.4**; Grow-P100 8 cycles **54.9**; Shrink-P100
  (long→short) **50.3**. Table 5: Baseline-8k + document masking **52.4**, best-fit packing 52.7, DD 54.4.
- **modded-nanogpt record #13** (124M, document mask + sliding window; logs read). #12: fixed window 1024, "1875"
  steps, "161.84ms" per step, val 3.2783. #13: window `64*((step/N*(1792-64)+64)//64)`, "1750" steps, "160.89ms", val
  3.2759. That is 6.7% fewer steps at the same step time (confounded with a larger final window). Track 2 (350M) #8,
  "Cubic sliding window size schedule": 25.29 → 24.84 min.
- **Partial or failed:** GrowLength (2310.00576) wins only time-matched. SkyLadder App. A.8: "their method leads to
  worse performance under the same token budget". SLW (2108.06084) mostly buys stability for larger batch and LR.

**Normalization:**
- The relevant arm is IntraDoc, since we already mask documents: +0.5 (FineWeb-Pro, closest to our curated mix) to +1.9
  (CC) points at 1B and 8K. DD's curriculum adds +0.2 to +1.1.
- Converted with the papers' own size scaling (DD 160M → 1B: ~9.4 points per e-fold of compute; SkyLadder 120M →
  360M: ~6.5), +0.25–0.5 points is ≈1.03–1.08×.
- Our 4K context is half their 8K, and our model is small. SkyLadder's gain grows with size, and modded-nanogpt's
  doc-masked 124M point is ~1.07×. So take ≈1.04× from quality.
- Speed adds ~1%: full attention is 6% of post-growth FLOPs, and it is the only part that shrinks. Total **1.05×**.

**Mechanism for the target:**
- Implementation is a cap on segment length inside each document when the loader builds cu_seqlens. FLA's GDN and the
  short convs reset state there, and varlen flash attention masks there. So it is SkyLadder's "local causal" variant on
  all 12 layers.
- In the bag phase, windows count bag positions (8 tokens each).
- Evaluation always uses the full context.

**Cost:** compute none (slightly faster). Memory none. Engineering is small: a w(step) schedule in the loader and an
extension of the existing zero-cross-document-gradient test to windows.

**Overlaps:** token superposition (the first 20% of the ramp is in bags); best-fit packing (11) only changes where
documents start; SkyLadder is masking only. The passkey eval should be checked.

**Below high because:**
- In the setting that matters (document masking), the gains are small and significance-tested only on CC.
- Never tested with linear-attention layers, superposition bags or a 4K final window.

## 3. Expert-width growth inside the depth growth (locked row; lowered)

Experts (routed, shared, and the dense first layer's FFN) at width 256 before the growth, doubled to 512 at the depth
growth with SPARKLING's recipe.

**Primary source, SPARKLING:**
- Table 1 (Inner 2×, expert intermediate 512 → 1024 at 100B of 200B tokens): from scratch **2.3096 / 59.64**;
  **SPARKLING 2.3153 / 60.30** (12 tasks).
- Table 2: from scratch **9.01e20, 84 h**; SPARKLING **7.21e20, 66 h**, "20%" FLOPs saved, "1.27×" wall-clock.
- Table 8 (dense, inner 2×): from scratch 2.4613 / 53.39; SPARKLING **2.4801 / 53.78**.
- App. P: iso-compute "compute : 80% loss gain : −0.0163" (MoE); dense "baseline loss: 2.5107 SPARKLING loss: 2.4801".
- App. H: "ρ≈1.25–1.3, τ_w≈0–250 [steps], yields the lowest final loss". App. O and P: 2-stage growth
  (256 → 512 → 1024) gives "a 0.0175 lower loss" at iso-compute against 0.0163 for 1-stage.
- Held equal: tokens, recipe, AdamW, OLMoE at 0.45B active / 2.6B total (~440 tokens per active parameter).

**Normalization:**
- Interpolating SPARKLING's from-scratch points (5.40e20 → 2.3673; 9.01e20 → 2.3096) gives **1.19× realized** against
  **1.25× ideal**, so ~77% of the log-saving survives.
- Their expert FFN is ~75% of block FLOPs; ours is 32% of pre-growth FLOPs.
- From research/12 and results/2026-09-30_moe_fp8: an MoE layer is ~26–30% of layer time, and its routed + shared GEMMs
  are 77% of that (routing and balancing don't shrink). Halving the width saves ≈ 0.5 × 0.77 × 0.28 × 0.85 ≈ 9% of the
  8-layer phase, ≈ 3.9% of the run (ideal 1.04×).
- With 77% survival that is **≈1.035× → 1.04×**. The locked 1.1× did not scale SPARKLING's saving down to our much
  smaller FFN share.

**Replications:** none independent for expert-width growth. Expert Upcycling (2604.19835, Amazon) grows the expert
*count* at fixed top-k: active FLOPs are unchanged, so on one GPU it saves memory, not time. Not applicable.

**Mechanism:** sound for the FLOPs saved. Symmetry breaking matters for width copies: SPARKLING §4.2 shows symmetric
optimizer-state handling "underperform[s] substantially".

**Cost:**
- Engineering is moderate, all inside `grow()`: fan-out copies of gate/up, fan-in copies of down with SPARKLING's
  both-sides-copied scale, Muon momentum zeroed for the new slices, a per-slice LR multiplier for ≤250 steps.
- Grouped GEMM at width 256 needs a benchmark first. If 01's finer experts land (128 × 256), this lever means 128-wide
  experts before growth, and the wall-clock saving may vanish in kernel inefficiency.

**Below high because:**
- One group and one scale.
- Muon has loss curves only.
- Never combined with depth growth.
- Our FFN share is small, so the effect sits near the noise.

## 4. Longer decay with the growth kept at peak LR (new)

The brief rules out a 50% decay that *starts at* the growth (research/11: "+0.125 against the baseline ... the new
layers never train at peak LR"). This row keeps ~1,000 peak-LR steps after the growth and lengthens the decay:
`--grow-at 0.4 --decay-frac 0.45`, giving 1,086 steps at peak after the growth.

**Evidence that longer decays win (fixed-depth models):**
- **D2Z (Cerebras, 2502.15938).** Table 1 (610M, 20 TPP, best LR each): Linear-D2Z **2.571** vs Linear-10× **2.591**.
  §4.2: "Linear-D2Z remains best here, around 0.84% better than the optimal WSD" (610M, 80 TPP, WSD cooled over the last
  22.5%).
- **2609.19107 (Q Labs; the source of our depth growth).** Table 5 base-tuned warmdown ratio (WDR): Vanilla **0.6**,
  Deep Vanilla **0.8**, Operator-1 0.8, Untied-2 **1**. Table 9: "All other hyperparameters keep their base-tuned
  values". So Deep Vanilla Grow (copied blocks, no boundary operator, the closest to ours; ρ = 0.5) grows at ~50%
  *inside* a decay that began at 20%, and growth still shifts the scaling law (§4.2).
- **nanochat** (Muon): `--warmdown-ratio` default **0.65** (scripts/base_train.py); commit 3c3a3d7 (2026-01-31): "warmdown
  of 0.5 is slightly better".
- **modded-nanogpt:** track 2 #5 "Increased learning rate cooldown phase duration" (350M), 27.7 → 27.2 min; track 1 #26
  "increase cooldown frac to .45" (bundled change).
- Fantastic Optimizers (2509.02046): the tuned Muon "Decay(WSD)" fraction is 0.8–1 at 130M–1.2B (App. tables 82–87,
  136–141, 172–175).

**Against:**
- Our own short screen (a decay starting exactly at the growth).
- 2511.04981 §5.2 (Meta, single author): "for GPT, the small model can catch up until τ≈0.8T under WSD schedule, but it
  fails around τ≥0.5T under cosine schedule". So growth should land at peak LR. This row keeps it there.

**Normalization:**
- From 25% 1−√ to ~45% 1−√, the literature suggests ~0.4–0.6% lower loss (≈0.008–0.012 nats at 2.03). By our own
  stable-phase conversion (Chrysalis 4 vs 2: 0.02 nats ≈ 1.07–1.17×), that is ≈1.04–1.07×.
- Growing at 40% instead of 50% costs +3.2% wall-clock (10% more steps at 12 layers, 0.7265 step-time ratio). Much of
  that comes back as extra deep-model training: 2609.19107 App. A.4.3 finds "similarly shallow minima near half of
  training" for growth timing.
- Net **≈1.04×**.

**Mechanism:** longer annealing lowers gradient noise for longer (D2Z §3's EMA view). The added layers still get peak-LR
steps after the growth.

**Cost:** two flags; +3.2% wall-clock before the payback above. More decay-mix tokens: the data lanes must size the
decay pools so no source is read twice.

**Overlaps:**
- Weight decay matched to run length (07): per-step decay ∝ λη_t²/η_max.
- Muon momentum cooldown (14): tied to the decay window.
- WSM (15) and terminal shrinkage averaging (16) are alternatives to the decay.

**Below high because:**
- Our own screen contradicts a neighbouring configuration, and Bu's growth-in-decay failure is plausible here.
- The long-vs-short WSD evidence is loss-only (D2Z's benchmarks are against 10× decay, not WSD).

## 5. Easy-to-hard data ordering for the first ~20–30% of steps (new)

**Primary source (2506.11300, École Polytechnique / MBZUAI / Cerebras):**
- Abstract: "When applied as a warmup strategy before standard random sampling, curriculum learning yields sustained
  improvements up to 3.5%". MTLD, compression ratio and Flesch are "the most effective difficulty signals".
- §4.4: 3.5% starting from the best checkpoint, 2.6% from the last. §G: at 100B tokens, "approximately 3.1%".
  Scales 0.5B (10–20B tokens), 1B (20B), 3B (40B).
- Held equal: tokens. But the LR is "a fixed learning rate of 2×10⁻⁴". There is no decay at all.

**Against:**
- 2511.18903 (1.5B, 30B tokens), Fig. 1: ascending-quality ordering beats uniform under constant LR, "but its advantage
  diminishes under standard LR decay schedules". The fix needs moderate decay plus checkpoint averaging, which the
  brief rules out.
- 2601.21698 (14M–1B, 300B tokens): "At larger scales, these stability differences are smaller."

**Normalization:** a warmup-only curriculum avoids 2511.18903's mechanism (the best data at low LR), since the order is
random from ~30% on. But no evidence exists under a decay to zero, and our first 20% is already a coarse-to-fine
curriculum (bags). Taken at ≈1.02×.

**Cost:** compute none. Data prep on the box: score each document (zlib compression ratio is one line; MTLD is cheap),
then sort within each source's pool for the first window. The loader reads the sorted prefix, then shuffled.

**Below high because:** benchmarks were measured only under constant LR; one group; the scale trend runs against it;
the interaction with bags is untested.

---

## Checked, no row

- **Token superposition settings.** The current bags of 8 for 20% sit at the TST paper's optimum. Table 6 (600M, 42B
  tokens): s = 8, r = 0.2 → 2.9434, against 2.9439–2.9458 for s = 6–9 at r = 0.2–0.3. The power-law output weighting
  (Table 7) is 2.9435 at s = 8, r = 0.2: no gain below s ≈ 12. The conclusion's robust range is "s ∈ [[4, 8]] and step
  ratio r ∈ [0.2, 0.4]". Nothing to change.
- **Depth-growth refinements: no change.**
  - Multi-stage growth doesn't help: 2511.04981 §6, "multi-stage progressive training does not show improved
    efficiency"; 2609.19107 App. A.2.3, growing to 4 passes beat 6 or 8.
  - Timing: 2609.19107's Deep Vanilla Grow optimum is ρ ≈ 0.52–0.56 post-growth fraction, i.e. our 50%.
  - Optimizer state of copies: 2511.04981 App. C.2, "all methods seem to work ... although copying OS is less stable".
  - Zero/one-layer starts: they need ~16B tokens to "mix" (2511.04981 §5.2, App. C.4, "mixing needs data"). Our whole
    run is 1.9B positions.
  - An independent large-scale confirmation that depth-copy growth beats fixed models on benchmarks at equal FLOPs:
    KITE (StepFun, 2609.27294, 33.8B → 67B MoE), MMLU 60.54 vs 59.39 and GSM8K 58.38 vs 55.04 against a 63B
    classic. That supports the depth growth already in the recipe.
- **Expert-count growth** (2604.19835): no FLOP saving on one GPU.
- **Ascending-quality ordering across the run:** needs moderate decay plus averaging (2511.18903), both against the
  recipe.
- **Batch-size schedules:** ruled out in the brief, and there is no new single-GPU evidence. On one card a batch ramp
  only changes optimizer steps (Muon is ~5% of step time).
- **Claimed by other lanes, not read:** WSM (15), Muon momentum cooldown (14), schedule-free (07), terminal shrinkage
  averaging (16), procedural pre-pretraining (12).
