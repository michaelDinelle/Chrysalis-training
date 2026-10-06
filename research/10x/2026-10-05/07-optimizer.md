# 07-optimizer: optimizers and weight decay (2026-10-05)

| Lever | Expected | Confidence | Evidence |
|---|---|---|---|
| Weight decay matched to run length (0.1 → ~0.35) | 1.17× | medium-high | 2609.04577 (Muon c = 8√f, regret 12.5 mpt per 2× off at 1×); 2510.25000 (tuned Muon/Adam c ≈ 8–10, 162M, our batch); nanochat d8–d20 sweeps + code (cautious Muon, 0.28 at 768 wide); 2505.13738 (τ law, 111M–3.3B); 2602.11137 (λ 0.5–1.0 optimal at 20 TPP, 0.5B–4B, downstream after fine-tuning); 2512.05620 |
| Embedding LR 0.1, no decay | 1.06× | medium-high | 2605.21486 (Θ(1) embedding LR is µP's whole edge; 0.1–0.2 nats left when slowed); 2506.15025 (√d rule = 0.11 here; 1B, 1.75T tokens, Wikitext PPL); OLMo 2 §3.4.2 (no decay on embeddings); nanochat code (0.3, wd 0.001) |
| Muon momentum 0.98 + Muon-VS | 1.08× | medium | 2601.14603 (7 settings 125M–1.2B on RTX 5090s: −0.007 to −0.017 nats, 8 seeds, zero-shot +1.30/+0.34); 2609.04577 Fig. 16 and Wen et al.'s tuned β (0.98 from ~250M / ~10k steps) |

Re-rated: all three rows up in confidence; the third row's Expected goes 1.05× → 1.08× on the Muon-VS tables. No new
row survived (see "Checked, no row" at the end).

## Our optimizer as it runs (the numbers every row below uses)

From chrysalis/optim.py, kernels/reference.py and train.py:
- Muon: η_max 0.004, update scaled 0.18·√max(m,n), Nesterov 0.95, bf16 momentum, 10 DeepSeek-V4 Newton–Schulz steps.
- Its decay is cautious and ∝ η²: `p.add_(o + decay * p * ((o * p) > 0), alpha=-lr)` with `decay = wd * lr / lr_max`,
  so each step removes λ·η_max·s_t² of a weight, and only where the update already shrinks it.
- S = 7,238 steps of 262,144 tokens; warmup 100; WSD with a 25% 1−√ decay.
- AdamW (0.9, 0.95), eps 1e-10, decoupled decay λ·η_t, covers the head (zero-init), router, output gates, GatedNorm
  low-rank pair, MoME gate/mix and norm gains. Chrysalis 4 ran without `--embed-lr`, so the N(0,1) embedding sits in
  this decay group at 0.004.
- MoME tables: Adam at 0.2, no decay, at the three full-attention layers (4, 8, 12).

Decay budget, defined as Everett & Qiu do (per-step decay fraction at peak × S, "c"):
- Chrysalis 4: c = 0.1 × 0.004 × 7,238 = 2.9.
- Summed over the schedule, Σ λη_max s_t² ≈ 2.3 nominal.
- The cautious mask applies decay to roughly half the entries (sign agreement is ~50/50; an assumption, not
  measured), so the effective c is ≈1.5.

---

## 1. Weight decay matched to run length (0.1 → ~0.35): 1.17×, medium-high (was medium)

**What changes.** Muon λ 0.1 → 0.35 at η 0.004, keeping the cautious mask and the ∝η² per-step form. That gives
c = 10.1 nominal (≈5 effective) and a summed decay of ≈7.9 nominal (≈4 effective).

Two conditions come with it:
- The embedding must leave the decay group (row 2). At 0.35 a never-seen row would shrink by e^−8.4.
- Split Muon's λ from AdamW's. The AdamW decay group (head, gates, norm gains) stays near 0.1–0.17. The evidence
  there ranges from c ≈ 8 including the readout (Everett & Qiu) to wd 0.01 on the head (nanochat). This is a one-line
  change in `build()`: pass Muon its own `weight_decay`.

**Primary sources, verbatim.**
- Everett & Qiu, *Optimizer Memory Schedules for Outscaling the Overtraining Axis* (MIT/NYU, arXiv 2609.04577):
  - §3.2: "On the 51M model, we jointly sweep the base learning rate and weight decay coefficient for each optimizer,
    OT factor, and weight decay schedule. Consistent with the square-root scaling predicted for uniform AdamW by
    Bergsma et al. (2025a), the preferred coefficient scales approximately as √f for both uniform and log-time weight
    decay. For most experiments, we therefore use c_uniform(f) = 8√f or c_log(f) = 2√f."
  - App. C.1, Eq. 14: "λ_{t,i} = m_i^WD c/S … In the absence of a data update, a decayed parameter is therefore
    multiplied at update t by 1 − s_t c/S."
  - App. E: "We apply weight decay to all learned parameters except learned normalization scales, including both the
    token embedding and readout matrices."
  - Fig. 14 caption: "The regret of coefficient c is 10³[L(c) − min_c′ L(c′)], where L(c) is the best final validation
    loss over the base learning rate sweep at coefficient c."
  - Fig. 14, Muon panel at 1× OT (read off the plot): c = 4 → ≈12.5 mpt, c = 8 → 0, c = 16 → ≈12.5 mpt.
  - Setup: f = T/(20P); 51M/124M/253M (124M is 768 wide, S₁× = 4,713, Table 3); 256 × 2,048-token batches; FineWeb;
    LR re-swept at every point.
- Frans, Abbeel & Levine, *What Really Matters in Matrix-Whitening Optimizers?* (Berkeley, arXiv 2510.25000):
  - Table 2 (via page fetcher), each method's own tuned point: Adam LR 0.001 / WD 1.0 → 2.982; Muon 0.00770 / 0.1 →
    2.964; AdaMuon 0.000312 / 3.162 → 2.950.
  - Setup: "162M total parameters", "10,000 gradient steps on a batch of 1024 sequences of length 256" (our 262k-token
    batch), "roughly a 1x Chinchilla ratio".
  - Sweep: "learning rate, weight decay, momentum coefficient β1, and variance coefficient β2 – and do so
    independently for each method".
- nanochat (Karpathy):
  - dev/LOG.md 2026-01-10 sweep: optimal Muon WD "~0.40" at d8, "~0.22" at d12 (768 wide), "~0.10" at d16, "~0.08" at
    d20, with cautious decay ("update * weight >= 0").
  - scripts/base_train.py today: `--weight-decay … default=0.28`, and
    `weight_decay_scaled = args.weight_decay * math.sqrt(total_batch_size / B_REF) * (D_REF / target_tokens)`. It
    adopts the "T_epoch framework from https://arxiv.org/abs/2405.13698".
  - nanochat/optim.py: `stacked_params.sub_(lr * g + lr * wd * stacked_params * mask)`. Code as returned by the page
    fetcher.
- Bergsma et al., *Power Lines* (Cerebras, arXiv 2505.13738):
  - Fig. 1: "τ = 1.084(TPP)^−0.527", where τ = B/(ηλD) is computed at peak LR (§2.2 and footnote 1).
  - Fig. 2 (610M, 20 TPP): "τopt is stable around 0.21".
  - Table 1 (610M, 20 TPP), default λ = 0.1 against tuned λ: 2.595 vs 2.579 at B = 63; 2.599 vs 2.592 at 1008; 2.649
    vs 2.637 at 2016; 2.755 vs 2.733 at 4032.
- Han, Bordt, Zhang & Kakade, *Weight Decay Improves Language Model Plasticity* (arXiv 2602.11137, via page fetcher):
  - "the optimal weight decay is 0.5 for Llama-2-0.5B-20x and Llama-2-1B-20x... 0.6 for OLMo-2-1B-20x, and 1.0 for
    Llama-2-4B-20x". AdamW, LR 1.5e-4 to 4e-4, cosine.
  - "The weight decay value that optimizes model performance after fine-tuning is higher... or equivalent to the
    value that optimizes pretraining validation loss."
  - At 140 TPP, 0.1 beats 0.3 and 1.0, as √f predicts for per-step λ.
- Qiu et al. (NYU, arXiv 2512.05620, via page fetcher): "Scaling independent weight decay as 1/width is nearly optimal
  across optimizers". Without it, the Muon speedup falls "to below 1.1× for the 1.4B model", against ≈1.4× with
  proper scaling.

**Normalized to one quantity (tuned c at ≈1× Chinchilla).**

| Source | Setting | Tuned c |
|---|---|---|
| Everett & Qiu | Muon/AdamW/SOAP, independent decay, cosine to zero, 51M (rule used to 253M) | 8 (summed ≈4) |
| Frans et al. | 162M, 10k steps × 262k tokens | Muon 7.7, Adam 10, AdaMuon 9.9 (assuming decay = lr·wd per step) |
| nanochat | cautious Muon, 768 wide, 12 TPP, 524k batch | per-step 5.6e-3 at peak = 14× ours; summed ≈6.4 nominal, my estimate with S ≈ 2.5k; √f-scaled to 20 TPP ≈ 8.3 |
| Power Lines | AdamW, 610M, 20 TPP | 1/τ_opt ≈ 4.6 |
| **Chrysalis 4** | cautious Muon, ∝η² | **2.9 nominal, ≈1.5 effective** |
| Chrysalis 6 at 0.35 | | 10.1 nominal, ≈5 effective; summed 7.9 nominal, ≈4 effective |

- Every independent tuned optimum sits 1.6× (Power Lines against our nominal c) to ~7× (Frans et al.'s Adam against
  our effective c) above us.
- λ = 0.35 lands on Everett & Qiu's summed optimum (≈4 effective) and on nanochat's √f-scaled nominal sum (≈8).
- The defensible band is 0.3–0.45.

**Multiplier for the target.**
- Muon's regret at 1× is ≈12.5 mpt per factor-2 error in c (Everett & Qiu, Fig. 14).
- We sit 1.5 (nominal) to 2.4 (effective) doublings low, which is ≈18–30 mpt if the regret stays linear in log c.
- Near 1×, Muon's loss falls by ≈0.11, 0.08 and 0.07 nats per doubling of tokens at 51M, 124M and 253M (Fig. 1, read
  off the plot).
- So ≈0.02 nats is worth 1.13–1.22× tokens at fixed size, the same as compute. Our own stable-phase conversion
  (−0.020 nats ≈ 1.07–1.17× for Chrysalis 4 vs 2) agrees. **1.17×, unchanged.**

**Mechanism.**
- With RMS-normalized Muon updates and decoupled decay, a weight's norm settles where growth from updates balances
  decay. The per-step rotation is then √(2ηλ) (Hyperball §4.2 derives the same angular-rate control).
- How fast weights move in function space, and how many past updates the final weights average (the 1/(ηλ) EMA view,
  Wang & Aitchison 2405.13698), are set by ηλ·S = c.
- At c = 2.9 with half the entries masked, Chrysalis averages over roughly the last 70% of the run. The tuned
  optimizers average over the last ~12%.
- Hyperball's authors argue the same point from the other side: decay sets the "angular learning rate".

**Cost.** None in compute or memory; one argument in code.

**Interactions.**
- The embedding must move out of the decay group (row 2).
- The equilibrium hidden-weight norm drops by √3.5 ≈ 1.9×. OLMo 2 links smaller norms to larger gradients. Muon and
  Adam are scale-invariant, but watch how often the 0.5 global clip fires after the change.
- MoME tables and the embedding are untouched (no decay).
- Depth growth copies weights and state, and nothing else changes.
- Superposition: bag-phase-only directions decay with a time constant of ≈720 steps instead of ≈2,500. Both are far
  shorter than the 5,790 steps after the switch, so this changes nothing material.
- The ∝η² per-step form (Apte, 2607.23777) stays.

**Contrary or failed evidence.**
- Kalra & Barkeshli (2605.21486 §6): "In the fixed-step setting, weight decay consistently hurts asymptotic
  performance", but "this performance penalty disappears in the compute optimal scaling regime" (≈20 TPP, ours).
- Power Lines' AdamW regret is shallower: 2× off in τ costs ≈0.003 and 4× costs ≈0.007, from Table 1. Muon is the
  sensitive one: Fig. 14 at 1× shows ≈12.5 mpt for Muon against ≈3 for AdamW at half the optimal c.
- No failed replication found.

**Below high because:**
- The benchmark evidence is post-fine-tuning only (Han et al.). No source reports CORE-style base-model few-shot
  deltas for decay alone.
- The size of the gain at our scale is extrapolated from the 51M regret slope.
- The ≈½ cautious-mask fraction is assumed.
- MoE experts and the hybrid are untested at these values.

---

## 2. Embedding LR 0.1, no decay: 1.06×, medium-high (was medium)

**What changes.** `--embed-lr 0.1`, which already exists and puts the embedding in its own group with no decay. Hayou &
Liu's rule gives 0.004 × √768 = 0.11. nanochat runs 0.3 at the same width with β (0.8, 0.995), wd 0.001 and N(0, 0.8)
init; that β2 can ride along.

**Primary sources, verbatim.**
- Kalra & Barkeshli, *Quantifying Hyperparameter Transfer and the Importance of Embedding Layer Learning Rate*
  (UMD / Meta Superintelligence Labs, arXiv 2605.21486):
  - Abstract: "the overwhelming benefit of µP relative to SP when training with AdamW arises simply from maximizing
    the learning rate of the embedding layer. In SP, the embedding layer learning rate acts as a bottleneck that
    induces training instabilities; increasing it by a factor of width to match µP dramatically smooths out training".
  - §5: "switching to Θ(1/n) embedding learning rate early in training drastically slows down training. While further
    training eventually closes much of this gap, a residual loss difference of ∼ 0.1-0.2 persists at the end of
    training, with a larger gap for earlier switches." The width isn't given in the Fig. 4a caption.
  - Setup (§4): widths 128–2048, T = 10,000 WSD steps at ≈1M tokens per step, plus a 20-TPP set. AdamW, FineWeb-Edu.
- Hayou & Liu, *Optimal Embedding Learning Rate in LLMs: The Effect of Vocabulary Size* (Berkeley/MSR, arXiv
  2506.15025):
  - §4.2: a 1B dense model, "24 layers model with width d = 2048", "trained our model on 1.75T tokens".
  - The arms: "the conventional LLM training configuration, which applies the same learning rate to both the
    embedding layer and the remaining parameters" against one that "sets the embedding layer learning rate to be √d
    times larger".
  - Result: "our proposed √d scaling rule leads to near-optimal performance, while further increasing the learning
    rate yields only marginal benefits", and on Wikitext "our proposed model consistently outperforms the
    conventional baseline".
  - Fig. 4, read off the plot:
    - At 65B tokens, training PPL is ≈6.15 at ratios 0.5–1 against ≈6.0 at √d and 80, i.e. ≈0.025 nats.
    - At 1.75T it is ≈4.84 against ≈4.80, i.e. ≈0.008 nats.
- OLMo 2 (arXiv 2501.00656, §3.4.2, via page fetcher):
  - "Weight decay applied to token embeddings leads to a gradual decrease in the embedding norm and a corresponding
    increase in the gradient norm… producing more spikes than a comparable run without (spike scores of 0.16 and 0.092
    respectively)".
  - The fix: "we simply turn off weight decay for embeddings".
- nanochat code: `--embedding-lr … default=0.3` against Muon `matrix-lr 0.02`.

**Held equal and normalized.**
- Hayou & Liu: same model, data and hidden LR; only η_E/η_W changes.
- Kalra & Barkeshli: LR and λ swept per width and parameterization; the switch runs hold everything else.
- Our 0.004 is exactly their SP case: the embedding gets the hidden layers' LR.
  - With Adam on N(0,1) rows, that is ≤0.4% relative change per step, against ≈2% for Muon matrices at init.
  - A token seen in 1% of steps moves its row ≤0.3 over the whole run.
  - Under λ 0.1 a never-seen row ends at e^−2.4 ≈ 0.09 of its init.

**Multiplier for the target.**
- Without MoME the evidence points to ≈0.02 nats at ~20 TPP (Hayou & Liu's gap is larger earlier in training), about
  1.1×.
- MoME already gives each token a row at LR 0.2, but only at layers 4, 8 and 12. The first three GDN layers and the
  residual stream still read the slow embedding. MoME is value-embedding-like, and nanochat and modded-nanogpt keep a
  fast input embedding beside their value embeddings.
- 1.06× (unchanged) is that overlap judged from first principles, not a confidence discount.

**Mechanism.** The embedding is the only route from token identity to layers 1–3, and a lookup has no width sum, so its
natural LR is Θ(1) (Kalra & Barkeshli; Hayou & Liu put it at Θ(√d) in the large-vocabulary regime). Superposition's bag
phase averages 8 rows per position, so a faster embedding learns the bag-phase input faster.

**Cost.** None in compute; one optimizer group; already a flag.

**Overlaps and alternatives.** 14-speedruns lists "tied embedding and head early, untied at 2/3" as another fix for
the same problem (≈1.02× at 124M). Pick one. This row has the multi-scale evidence.

**Contrary or failed evidence.**
- Our Chrysalis 4 arm (0.04) crashed and was 0.02 worse at step 100. That is too early and too short to count.
- nanochat's 0.3 → 0.4 refinement didn't transfer from d12 to d20. That is about fine-tuning near the optimum, not a
  failure of a high embedding LR.

**Below high because:**
- The only benchmark is Wikitext PPL (Hayou & Liu); there are no task benchmarks.
- MoME's overlap is reasoned, not measured.

---

## 3. Muon momentum 0.98 + Muon-VS: 1.08×, medium (was 1.05×, low)

**What changes.**
- Muon-VS (Algorithm 1 of 2601.14603) keeps an element-wise variance
  Γ_t = βΓ_{t−1} + β(1−β)(M_{t−1} − G_t)², sharing β with the momentum.
- It divides our Nesterov proxy (`x = g + mom/(1−mom)·m`, the same form as their line 7) by √Γ̂ + ε before
  Newton–Schulz.
- Momentum 0.975–0.98, warmed up from 0.85 over the first ~400 steps, as nanochat does (0.85 → 0.97).

**Primary sources, verbatim** (Li, Fan & Li, Nankai, arXiv 2601.14603v2, EMNLP camera-ready).
- Abstract: "On Llama-1.2B, Muon-VS achieves a 1.33× step-to-target speedup over a well-tuned Muon baseline, with
  Muon's final validation loss as the target."
- §5.1: "Muon-NSR and Muon-VS inherit the corresponding protocol and Muon-tuned hyperparameters, with only one
  additional coarse coefficient γ for Muon-NSR and no optimizer-specific hyperparameter beyond Muon for Muon-VS."
- Table 5 (Suite A, Wen et al.'s tuned protocol, 1× Chinchilla, DCLM), final validation loss, Muon → Muon-VS:

| Size | Muon | Muon-VS | NorMuon, for scale |
|---|---|---|---|
| 130M | 3.2199 | 3.2066 | 3.2115 |
| 300M | 3.0177 | 3.0011 | 3.0107 |
| 1.2B | 2.7458 | 2.7323 | 2.7367 |

- Table 6 (Suite B, 3.4–4× Chinchilla): 210M 3.0424 → 3.0338; 720M 2.7999 → 2.7929.
- Table 7 (GPT-2): 2.9666 → 2.9543 (125M); 2.7558 → 2.7418 (355M).
- Table 8, step speedups at Muon's 40/60/80% losses, the stable-phase measure. The 100% figures (1.16–1.33) overstate,
  because they use the baseline's endpoint inside one schedule.

| Size | 40% | 60% | 80% |
|---|---|---|---|
| 130M | 1.07 | 1.06 | 1.06 |
| 300M | 1.08 | 1.09 | 1.11 |
| 1.2B | 1.07 | 1.10 | 1.15 |
| 210M | 1.10 | 1.04 | 1.03 |
| 720M | 1.08 | 1.04 | 1.04 |

- Table 11 (8 seeds, 130M, 5K steps): Muon 3.2182 ± 0.0028; Muon-VS 3.2037 ± 0.0032; NorMuon 3.2095 ± 0.0035.
- Table 13 (zero-shot, 10 tasks): macro-average 39.35 → 40.65 at 130M and 41.94 → 42.28 at 300M. Task-level results
  are mixed.
- Table 12, measured on "8× NVIDIA RTX 5090":
  - 1.2B: 99.5k → 99.7k tokens/s; optimizer state 2.62 → 4.87 GiB.
  - 130M: 458.3k → 450.4k tokens/s.
- Table 2, Wen et al.'s tuned Muon: β_muon 0.95 at 130M (5k steps), 0.98 at 300M and 1.2B.

Momentum (Everett & Qiu, 2609.04577):
- §3.2: "At 1× OT on the 253M model, we tune AdamW's β2, Muon's matrix momentum β, and SOAP's β2; each selects 0.98."
- §4.2: "at moderate horizons, our M = 50 setting is already near-optimal… Thus, β = 0.98 is a strong choice at
  moderate OT factors but does not transfer uniformly across the full overtraining range."
- §4.1: "the optimal base learning rate decreases as memory grows".
- Fig. 16, Muon regret after LR tuning (mpt) at OT 1×/2×/4×/8×:
  - M = 20 (β 0.95): 0 / 0.7 / 2.7 / 4.5.
  - M = 40 (0.975): 2.3 / 0 / 0 / 1.1.
  - M = 50 (0.98): 7.9 / 1.3 / 0.8 / 0.5.

**Normalized.**
- The best memory tracks the step count:
  - Everett & Qiu at 51M: M = 20 best at 1.9k steps, M = 40 at 3.9k–7.8k.
  - Everett & Qiu at 253M: 0.98 at 9.6k steps.
  - Wen et al.: 0.95 at 5k steps, 0.98 at 11k and 23k.
- So our 7,238 steps call for M ≈ 40–50.
- Going from β 0.95 to 0.975–0.98 is worth 1.9–2.7 mpt at the matching horizon, with LR re-tuned. That is ≈1.01–1.02×,
  and ≈1.0× if η stays fixed, given the memory–LR coupling.
- Muon-VS alone is ≈1.07× (median stable-phase speedup at 1×). Its final-loss deltas (0.013–0.017 at 1×) convert
  to 1.1–1.15× with Fig. 1's per-doubling slopes.
- Combined: **1.08×.**

**Mechanism.**
- Muon equalizes singular values but weighs every gradient entry by its momentum. VS damps entries whose recent
  variance is high relative to their mean (Adam's noise-to-signal reading), before the polar map. Its Appendix C.2 shows
  that ordering keeps the update's singular values equal.
- Our MoE experts each see ≈9% of a 262k-token batch, so their gradients are the noisiest in the model; that is where
  noise damping should pay most.
- Longer memory averages more of those noisy gradients over a 7.2k-step horizon.

**Cost.**
- Compute: one bf16 buffer for ≈0.47B Muon parameters (mostly experts) adds ≈0.9 GB, so peak goes 21.1 → ~22 GB.
- Memory traffic: one more read and write in `kernels/muon.py`'s fused `muon_pre`, ≈1 ms of a ≈2 s step.
- Engineering: a PyTorch reference plus a numerics test for the new kernel path. Copy Γ at depth growth as the
  momentum is copied.
- bf16 momentum at 0.98 is safe: the per-step increment is ≫ bf16's 2⁻⁸ relative rounding for noisy gradients.

**Overlaps and alternatives.**
- 14-speedruns' dual-timescale momentum (1.02×, mean age ~30 at 2.6k steps) is an alternative to the momentum half.
  Its age-30 peak at 2.6k steps agrees with Everett & Qiu's M ≈ 20–40 at 2–4k steps; at our 7.2k steps both point
  longer.
- NorMuon (post-orthogonalization) and VS are not shown to stack.

**Contrary or failed evidence.**
- No independent replication of Muon-VS exists.
- The same family replicates weaker elsewhere:
  - NorMuon ties tuned Muon in modded-nanogpt's optimizer track (3,250 = 3,250 steps; Hyperball paper: 3.2789 in
    3,250 steps against 3.2790 in 3,325).
  - research/11's verdict on NorMuon and AdaMuon: ≤1.02×.
  - Frans et al.'s post-orthogonalization AdaMuon: 2.964 → 2.950 at 162M, ≈1.08×.
- Everett & Qiu's 51M at 1× prefers 0.95 over 0.98 by 7.9 mpt: long memory hurts short runs.

**Below high because:**
- No second group has run Muon-VS.
- Benchmarks are small-model zero-shot only.
- Untested on MoE or hybrid models.
- The momentum half depends on the horizon and is coupled to η.

---

## Checked, no row

- **Hyperball / HyperP (norm-constrained Muon).**
  - It replaces weight decay, so it is an alternative to row 1, not an addition.
  - Wen et al. (arXiv 2606.16899, §3.2) at 1.2B: "MuonW alone yields ≈ 10% token equivalent speedup over the AdamW
    scaling law. MuonH instead sustains 20–30% speedup". At 1×, Fig. 2 reads MuonH ≈1.15 against MuonW ≈1.1, which is
    ≈1.05×.
  - Wen et al., Marin speedrun: "AdamH and MuonH match WD baselines that are ≈ 10% larger".
  - Optimizer track: "3.2790 in 3325 steps for MuonW (tuned)… MuonH reaches average validation loss 3.2782 in 3325
    steps", a tie.
  - nanochat LOG 2026-01-29: "Could not outperform the baseline".
  - HyperP (Microsoft, arXiv 2603.28743): "1.58× compute efficiency over a strong Muon baseline at 6×10²¹ FLOPs"; the
    gain "rises from near parity at d=8" (208M; via page fetcher).
  - We are at 1.55e18 FLOPs and ~20 TPP, the near-parity regime.
  - It would also need nonzero init for our zero-init o, down and w_down: R = ‖W₀‖_F = 0 otherwise.
  - ≈1.0–1.05×. 14-speedruns reaches the same verdict from the speedrun side.
- **Per-module hyperparameter transfer** (Apple, arXiv 2512.22382, via page fetcher).
  - 1.32× at ~600× compute and 27% at 1.3B / 26B tokens, AdamW only.
  - The search "took 6730 GPU-hours on NVIDIA A100s" over "5000 trials" at 50M / 1.6B tokens.
  - The found multipliers aren't published, so there is nothing to transfer, and a search that size contradicts
    no-screens.
- **Peak LR re-set by law** (0.004 → ~0.003).
  - For a lower η:
    - Our 2026-10-01 screens: 0.004 against 0.008 scored 0.91×, 1.05× and 1.10× at 384, 512 and 640 wide (5 TPP), so
      the optimum falls with width.
    - HyperP: the LR follows "the same data-scaling power law with the 'magic exponent' 0.32"; 5 → 20 TPP gives ×0.64.
    - Everett & Qiu: the best LR falls as memory grows.
    - Wen et al.'s tuned 300M at 768 wide runs ≈2.9e-4 per entry against our 7.2e-4.
  - Against: nanochat at 768 wide runs our 7.2e-4 per entry.
  - Once row 1 fixes c, the steady rotation √(2ηλ) is set by the product, and η alone moves norms and transients.
  - No measured multiplier, so no row.
  - For the lead: rows 1 and 3 change ηλ and memory, which Everett & Qiu couple to the best η.
- **AdamW β2 for the AdamW-routed groups.**
  - Everett & Qiu Fig. 16, AdamW panel (a fully AdamW model): β2 0.95 is best at 1× and within 1.7 mpt at 4×.
  - Our AdamW subset is small: ≪1.01×.
  - nanochat's (0.8, 0.995) for embeddings can ride with row 2.
- **Cautious update masking** (arXiv 2411.16085). Fantastic Optimizers: "all variance-reduced Adam variants (NAdamW,
  Mars, Cautious) consistently surpass vanilla AdamW" (via page fetcher). That covers AdamW only; nothing for Muon.
- **ScheduleFree+** (arXiv 2605.19095, via page fetcher). At 20 TPP: "Schedule-Free takes longer to hit steady state
  and this contributes to the lower performance for these very short runs". AdamW-based; its gains are at 100–1000 TPP.
- **SOAP, ADANA, log-time decay** (Everett & Qiu).
  - Muon is strongest at short horizons.
  - ADANA: "at 2× OT, its token multiplier is 0.59×–0.63× relative to Muon".
  - Log-time decay is ≈5 mpt worse than uniform for Muon at 1× (Fig. 13).
- **Already in the recipe:** decay ∝ η/η_max (Apte, arXiv 2607.23777, as our ∝η² per step), per-head Muon, cautious
  decay.

## Sources

- https://arxiv.org/abs/2609.04577 (Everett & Qiu; PDF read pp. 1–40)
- https://arxiv.org/abs/2510.25000 (Frans, Abbeel, Levine)
- https://github.com/karpathy/nanochat: dev/LOG.md, scripts/base_train.py, nanochat/optim.py, nanochat/gpt.py
- https://arxiv.org/abs/2505.13738 (Power Lines; PDF read pp. 1–6)
- https://arxiv.org/abs/2602.11137 (Han et al.)
- https://arxiv.org/abs/2512.05620 (Qiu et al.)
- https://arxiv.org/abs/2405.13698 (Wang & Aitchison; cited via nanochat and Power Lines)
- https://arxiv.org/abs/2605.21486 (Kalra & Barkeshli; PDF read pp. 1–14)
- https://arxiv.org/abs/2506.15025 (Hayou & Liu; PDF read pp. 1–3, 8–12)
- https://arxiv.org/abs/2501.00656 (OLMo 2, §3.4.2)
- https://arxiv.org/abs/2601.14603 (Muon-VS v2; PDF read pp. 1–9, 12–22)
- https://arxiv.org/abs/2606.16899 (Hyperball; PDF read pp. 1–8)
- https://arxiv.org/abs/2603.28743 (HyperP)
- https://arxiv.org/abs/2512.22382 (per-module transfer)
- https://arxiv.org/abs/2605.19095 (ScheduleFree+)
- https://arxiv.org/abs/2509.02046 (Fantastic Optimizers)
- https://arxiv.org/abs/2607.23777 (Apte)
- https://arxiv.org/abs/2409.19913 (Bjorck et al., LR across horizons)
- Our data: results/2026-10-01_screens/report.txt; research/11-chrysalis-4.md; research/12-lossless-speedups.md
