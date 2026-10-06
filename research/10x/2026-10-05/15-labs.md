# 15-labs: lab-report sweep, October 2025 – October 2026

Lane: every pretraining ablation in the last 12 months of frontier-lab reports, with its measured gain. Locked rows
given to this lane: none. Every row below was read at its primary source (arXiv HTML or the lab's PDF); quotes are
verbatim with their location.

## Rows

| Lever | Expected | Confidence | Evidence |
|---|---|---|---|
| Learnable per-row and per-column multipliers on every hidden matrix (AdamW, no weight decay on the multipliers; none on the LM head's rows), on top of Muon | 1.15× | medium-high | TII 2601.04890 Tab. 2 (0.5B, 200 GT); Falcon-H1-Tiny report (TII, 90M, 200 GT); EPFL 2606.25971 Fig. 6, Fig. 11, Tab. 3 (181M–1.29B dense, 270M–810M-active MoE); speedrun Muown 3250 → 3075 steps (see 14-speedruns) |
| Expert-specific PolyNorm in place of clamped SwiGLU (experts and dense MLP, hidden widened 1.5× to match parameters) | 1.08× | medium | ByteDance 2411.03884 Tab. 1–3, App. G (110M–1.3B dense, 1B-active/7B MoE); adopted without numbers by Motif 2.6B, 12.7B and Motif 3 (2508.09148, 2511.07464, 2608.09119) |
| Task-seeded synthetic multiple-choice and open QA (Nemotron-Pretraining-Multiple-Choice / -Generative, MMLU-aux SDG) in the decay mix | 1.05× | low-medium | Nemotron 3 Ultra 2606.15007 §2.3.2; Nemotron 3 Super 2604.12374 §2.3.6 |
| Learned initial state per Gated DeltaNet layer (the linear-attention half of "meta tokens") | 1.02× | low-medium | NVIDIA Nemotron-Flash 2511.18890 Tab. 5 (3 models, 0.83–1B) |

## Checked and screened out (lab evidence says ≤1× on this METRIC, or no number was published)

| Lever | Expected | Confidence | Evidence |
|---|---|---|---|
| WSM: constant LR to the end, checkpoint merging instead of the decay | 1.0× | medium | Ant 2507.17634 Tab. 1, 3 (+1.28 avg, but at 1.4B-active after 10.2T tokens); EPFL 2405.18392 §4.1, Fig. 12 (averaging falls short of a cooldown at 33M–360M) |
| MTP head (re-check of the ruled-out row with 2026 lab numbers) | 1.0× | medium-high | MiniMax 2605.26494 Tab. 1; JetBrains Mellum 2 2605.31268 Tab. 1 and §2.1.5; the target's head is ~a third of its per-token FLOPs |
| xIELU activation instead of SwiGLU | 1.0× | medium | 2411.13010 Tab. 2–4; Apertus 2509.14233 Tab. 3 |
| Souping several parallel decays (different seeds or mixes) | 1.0× | medium | Olmo 3 2512.13961 §3.5.4 (32B gains, 7B none); Instella-MoE 2609.00791 Tab. 5 (3× the decay compute) |
| Prune-and-distill initialization from a larger open model | n/a | — | Mistral 2601.08584 (Cascade Distillation); Qwen 2605.08738 (SlimQwen); breaks the from-scratch premise and the locked architecture and tokenizer |
| MLP router with depth averaging (ZAYA1 router) | 1.0× (no number published) | low | Zyphra 2605.05365 §II-A2, 2511.17127 §IV-A2: qualitative only |
| SMEBU expert-bias balancing | 1.0× (no ablation) | low | Arcee 2602.17004 §2.3, §6: "we did not have time to run controlled ablations" |
| Random Sequential Document Buffer | 1.0× (not applicable) | — | Arcee 2602.17004 §3.2; the target's loader already samples i.i.d. random windows (chrysalis/data.py) |
| Sinkhorn-balanced momentum for embedding, LM head and memory tables instead of Adam | 1.0× (no number published) | low | DeepSeek V4.1 2609.19969 §2.5: "empirically outperforming Adam", no figure; SinkGD 2502.06742 tested linear layers only |

**Loss-to-compute conversion used below.** Where a source reports a loss gap rather than a compute ratio, I convert at
the target's scale with the local slope of a Chinchilla-form law fitted to a GDN 3:1 hybrid: Olmo Hybrid's fixed-exponent
fit (2604.03444 §4.1, Fig. 9: α = β = 0.22, A = 70.1, B = 83.7). At N = 94M active and
D = 1.9B tokens, A/N^α ≈ 1.23 and B/D^β ≈ 0.76, so along the compute-optimal path dL/dlnC ≈ −0.11 × 1.99 ≈ −0.22 nats
per e-fold of compute: −0.01 ≈ 1.05×, −0.02 ≈ 1.10×, −0.04 ≈ 1.20×. This matches the project's own calibration
(Chrysalis 4 vs 2 without code: −0.020 final, 1.07–1.17× over the stable phase).

---

## 1. Learnable per-row and per-column multipliers on top of Muon — 1.15×, medium-high

**What it is.** Each hidden matrix W is used as diag(r)·W·diag(c), with r (one per output row) and c (one per input
column) learned by AdamW without weight decay. W itself keeps Muon and its weight decay. The thesis: weight decay and
gradient noise pin ‖W‖ (and each row and column norm) at an equilibrium set by LR and WD, not by the data; the
multipliers free that scale. EPFL's sibling method puts W on a fixed-norm sphere (no weight decay, no warmup) and learns
the same row and column gains.

**Primary evidence, verbatim.**
- TII, *Learnable Multipliers* (arXiv 2601.04890):
  - Abstract: "we validate learnable multipliers with both Adam and Muon optimizers, where it shows improvement in
    downstream evaluations matching the improvement of the switching from Adam to Muon."
  - §5.2: "a longer, 200GT duration run for configuration with all tuned multipliers, identical to that of
    Falcon-H1-0.5B ... This duration roughly corresponds to ×20 of Chinchilla compute-optimal duration".
  - Table 2 (average of 7 benchmarks): Adam 30.80, Adam+LRM 32.01 (+1.21); Muon 31.88, Muon+LRM 32.98 (+1.10). Per
    task for Muon+LRM: BBH +3.39, GSM8K +2.61, MATH lvl5 +0.80, MMLU-Pro +0.36, ARC-C +0.35, HellaSwag +0.25, MMLU −0.02.
  - §5.1, Fig. 7: "Learnable multipliers develop a loss gap that continues to slowly grow throughout the constant LR
    stage while slightly shrinking during LR decay."
  - §4.4 (a caution): adding row multipliers to the LM head "resulted in performance degradation".
  - §4.1 (a caution): "When we first added learnable multipliers, we have a drift along symmetry directions, leading to
    large activations, and, eventually, divergence or NaN"; their fix is a placement that removes multipliers on
    symmetric pairs (their App. C).
- TII, Falcon-H1-Tiny report (2026-01-15, section "Learnable Multipliers"): "we compare two training runs: a Muon
  baseline and Muon with LRMs, trained for 200 GT, including 50 GT of exponential decay ... tasks such as MMLU ..., BBH
  ..., and GSM8K ... exhibiting up to a 20% relative gain from random values." (90M parameters; the table is an image.)
- EPFL, *Magnitude–Direction Decoupling* (arXiv 2606.25971), an independent group:
  - Fig. 6 caption: "Adding learnable magnitude gains on top of spherical training helps noticeably; a combined
    per-row-and-column gain works best."
  - Fig. 11 caption: "on large MoEs, MuonMD beats well-tuned Muon and AdamW and reaches AdamW's loss with roughly 2×
    less compute. DeepSeekMoE-style models (270M–810M active parameters)."
  - §4.2: "1.2B–6.7B total and 270M–810M active parameters, at a fixed 6% non-embedding sparsity with 64 experts (1
    shared) and top-2 routing"; "varying dataset size D from 7.5B–44B tokens".
  - App. C, Table 3 (6.7B total / 810M active, 44B tokens; MMLU at chance): average AdamW 45.2, Muon 47.6, MuonMD 48.7.
  - App. G, Table 4: "MuonMD overhead remains minimal (≲2% for all model sizes)".
- Speedrun side (from 14-speedruns' report, not re-read): Muown, Muon with a learned per-row magnitude, 3250 → 3075 steps
  on the optimizer track (≈1.06× at 124M, very short horizon).

**What was held equal.** TII: same Falcon-H1-0.5B architecture, data and 200 GT, tuned µP multipliers in both arms.
EPFL: matched parameters and tokens; the matrix LR swept per method on a shared base, then transferred; MoE scaling at
fixed sparsity over 7.5–44B tokens. Both baselines already had pre-norm RMSNorm gains.

**Multiplier for the target.** TII's gain over Muon (+1.10 average) equals its Adam→Muon gain (+1.08) at 0.5B; Muon's
own advantage over tuned AdamW at ~0.5B is ≈1.2× (Fantastic Optimizers, research/04: 1.4× at 130M, 1.1× at 1.2B). EPFL:
MuonMD reaches AdamW's loss at ~2× less compute while Muon captures about 2/3 of the downstream gap (2.4 of 3.5
points), which puts MuonMD over Muon at roughly 1.2–1.3×, at 28–55 tokens per active parameter, close to the target's
20. The target already has extra scale freedom the baselines lacked (GatedNorm, sigmoid output gates, AttnRes
queries), so I take 1.15×.

**Replications.** Two independent groups (TII, EPFL), five-plus scales (90M; 181M–1.29B dense; 270M–810M-active MoE;
0.5B), downstream benchmarks moved in both. Related: norm-constrained Muon without learnable gains (MuonH) is mixed in
speedruns (14-speedruns); EPFL find the sphere alone improves the optimal loss and the gains add "a further boost"
(Fig. 1, left), with row-and-column gains beating a scalar or a single axis (Fig. 6). No failed replication of learnable
row and column gains found.

**First-principles case for the target.**
- The target trains every hidden matrix with Muon and cautious weight decay ∝ lr², exactly the regime where the
  equilibrium norm is set by LR and WD. The locked "weight decay 0.1 → ~0.35" row would shrink that norm further;
  multipliers make the model's scales independent of that choice.
- Compute: r and c fold into the weight once per optimizer step (the target already rebuilds its FP8 weight copies once
  per step), so the forward and backward GEMMs are unchanged. Their gradients are row and column reductions of the
  accumulated weight gradient, once per step. Parameters: 2·(m+n) per matrix, negligible. Memory: negligible.
- Interactions: experts (per-expert r, c fit the grouped GEMM's per-expert weights), depth growth (copied with their
  layers), FP8 (folded before quantization). Leave the LM head's rows out (TII §4.4). Handle the multiplicative
  symmetries next to GatedNorm, the output gates and AttnRes, or training can diverge (TII §4.1).
- Choice: TII's form keeps Muon and weight decay (smallest change). EPFL's form drops weight decay and warmup; it would
  replace the locked weight-decay row rather than stack with it.

**Cost.** Engineering: moderate (parameterization, symmetry handling, a numerics test that folding equals the
reference). Compute ≲2% (EPFL Table 4).

**Overlaps.** 07-optimizer's hyperball row and the locked weight-decay row work the same equilibrium; the combined
multiplier is below the product. 14-speedruns' Muown row is the per-row-only version.

**Below high because** TII's exact form (Muon plus weight decay plus gains) has one group, and EPFL's
independent replication uses the sphere variant; neither ran a GDN/AttnRes hybrid.

## 2. Expert-specific PolyNorm instead of clamped SwiGLU — 1.08×, medium

**What it is.** PolyNorm(x) = Σ_{n=1..3} a_n · xⁿ/RMS(xⁿ) + b in a non-gated MLP whose hidden width is 1.5× SwiGLU's
(equal parameters and FLOPs). Motif 3 learns a separate (a, b) per expert, with a = σ(ã) and b clipped to ±0.5.

**Primary evidence, verbatim.**
- ByteDance, *Polynomial Composition Activations* (arXiv 2411.03884, ICLR 2025):
  - Table 1 (1B dense, "after processing 250 billion training tokens"): SwiGLU loss 2.19, PPL 3.22, six-task average
    57.47; PolyNorm 2.17, 3.17, 58.68. Text: "PolyNorm outperforms SwiGLU by an average margin of 1.21%".
  - Table 2 (OLMoE-style 1B-active / 7B MoE, 200B tokens): average validation loss over 11 sets 2.41 → 2.39, lower on
    every set. Table 3: nine-task average 62.78 → 63.37.
  - App. G: "both PolyReLU and PolyNorm consistently outperform SwiGLU across model sizes ranging from 110M to 1.3B
    parameters."
- Motif Technologies: Motif-2.6B (2508.09148 §2.1) "systematically evaluated each architectural variant ... using
  diverse model sizes (0.6B, 1.8B, and 4.6B parameters) ... under a strictly controlled computational budget of 3×10^20
  FLOPs" and kept PolyNorm, with no numbers published; Motif 2 12.7B kept it; Motif 3 (2608.09119 §2.4) "replaces the
  SiLU gate activation with Expert-Specific PolyNorm", evidenced only by a higher effective rank of the expert gate
  weights (Fig. 6a).

**What was held equal.** Parameters and FLOPs (hidden 8256 vs SwiGLU's 5504 at 1B; 1536 vs 1024 per expert in the MoE),
data, tokens, optimizer (AdamW, cosine).

**Multiplier for the target.** −0.02 loss at 1B dense and in the MoE. If the loss gap transfers, −0.02 ≈ 1.10× at the
target's slope; if the compute ratio transfers, it is ~1.25× (the slope at 1B/250B tokens is ~0.09 nats per e-fold).
Both runs are long horizons (≥190 tokens per parameter) and activation swaps often wash out (below), so 1.08×.

**Replications and counter-evidence.** Quantitative evidence comes from one group; Motif's production adoption at three
scales has no published numbers. Activation swaps are contested near the target's scale: ReLU² vs SwiGLU ≈1.0× across
four sources (14-speedruns); Ant's PowLU (2605.25704, Table 4) is at parity with SwiGLU at 47M active ("1.910" vs
"1.912"); xIELU's 3B downstream is flat (row in the screened table).

**First-principles case.** PolyNorm keeps SwiGLU's quadratic-ish growth but normalizes each power, which bounds
outliers (useful next to the target's FP8 and its ±10 clamp) and gives each expert its own nonlinearity. Compute: three
extra reductions per token over each expert's hidden vector, memory-bound, fusable into the grouped GEMM's epilogue;
GEMM shapes change (one up-projection of width 1.5f instead of the fused gate+up of 2f).

**Cost.** Engineering: Triton grouped-GEMM epilogue for experts plus the dense MLP; a numerics test. Compute ≈0.3–0.6% of
FFN FLOPs (paper App. F).

**Overlaps.** 14-speedruns' ReLU² row (one activation choice; pick one).

**Below high because** every number comes from one group (Motif's adoption is unquantified), and all runs are long
horizons; nothing measures it near 20 tokens per parameter.

## 3. Task-seeded synthetic multiple-choice and open QA in the decay — 1.05×, low-medium

**What it is.** NVIDIA's released Nemotron-Pretraining-Multiple-Choice and Nemotron-Pretraining-Generative: synthetic
questions seeded from the *training* splits of many public datasets, with answers that include knowledge or
reasoning; plus Super's MMLU-auxiliary-train-seeded MCQs with explanations.

**Primary evidence, verbatim.**
- Nemotron 3 Ultra (arXiv 2606.15007 §2.3.2): "The source benchmark training examples were used as seeds ... Held-out
  test splits were not used for data generation." And: "we conducted a 100B-token phase-3 continued-pretraining ablation
  on a Nemotron-family base checkpoint. Adding the benchmark-oriented synthetic data improved MMLU-Pro from 64.8 to 66.6,
  average code from 73.2 to 75.1, commonsense understanding from 72.9 to 74.5, and GPQA from 30.8 to 41.9, while average
  math remained stable (87.6 to 87.9)."
- Nemotron 3 Super (arXiv 2604.12374 §2.3.6): "continued training the Nemotron-Nano-V3 24.9T-token checkpoint with an
  additional 100B tokens, out of which 1B tokens are from the generated MMLU-aux-train-SDG data. The results show
  consistent gains on most of the benchmarks: MMLU improves from 77.22 to 77.51, "MATH Level 5" from 78.55 to 79.05,
  AIME-2024 improved from 53.3 to 56.7, and MBPP from from 74.8 to 75.2."

**What was held equal.** Same checkpoint, same 100B-token window; only the synthetic slice was added (Super: 1% of the
window).

**Multiplier for the target.** The gains were measured on 3B-active and larger models deep into training, so there is
no direct conversion to a compute ratio at 94M active. CORE has several tasks the target sits near chance on (BoolQ,
ARC-Challenge, OpenBookQA, Winogrande in research/10's breakdown), which task-format and reasoning-in-answer data addresses; but CORE
and the suite's MMLU score cloze-style continuations, not letter choices, which caps the format part. 1.05×.

**Replications.** One lab, two reports. None at small scale.

**First-principles case.** The decay is 25% of steps (~0.47B tokens); a few percent of it as task-seeded QA with
explanations costs nothing in compute and needs only the existing 13-gram decontamination against CORE's test sets
(seeding from training splits is allowed by the decontamination rule). Risk: format gains that don't reflect general
capability; the GPQA +11.1 is the kind of jump that warrants suspicion.

**Cost.** Data preparation only.

**Overlaps.** 11-data-web (synthetic formats) and 12-data-reason (SFT-style data in the decay); the target's decay
already has Nemotron QA (fact-seeking). Merge with whichever QA row those lanes report.

**Below high because** one group, no small-scale ablation, and a measurement-format mismatch with CORE.

## 4. Learned initial state per Gated DeltaNet layer — 1.02×, low-medium

**What it is.** Each GDN head starts every document from a learned state S₀ instead of zero. This is the
linear-attention half of Hymba/Nemotron-Flash "meta tokens" (learnable tokens prepended to the input), which for linear
attention "serve as learned cache initialization" (2511.18890 §3.4).

**Primary evidence, verbatim.** NVIDIA Nemotron-Flash (arXiv 2511.18890), Table 5 (Wikitext PPL / CR accuracy %,
without → with 256 meta tokens): Mamba2-48L-1B 19.04 → 18.98 / 51.71 → 52.33; DeltaNet-48L-1B 19.60 → 19.47 / 52.12 →
52.46; Searched-24L-830M 20.61 → 20.49 / 50.74 → 51.13. §3.4: "prepending 256 meta tokens can consistently improve
both language modeling and reasoning accuracy (+0.45% on average) with negligible overhead."

**What was held equal.** Same models and training; only the prepended tokens differ.

**Multiplier for the target.** PPL −0.3% to −0.7% ≈ −0.003 to −0.007 nats ≈ 1.02–1.03× at the target's slope. 1.02×,
since the learned-initial-state form drops the meta tokens' effect on the attention layers (the target's full attention
already has a learned sink).

**First-principles case.** The target masks attention per document, and a 4096-token row holds many short documents, so
every GDN layer restarts from zero state many times per row. A learned S₀ gives each document a prior memory at zero
FLOPs. FLA's chunked GDN takes a per-sequence initial state in varlen mode and returns its gradient; a learned [H, K, V]
parameter broadcast over the documents in a pack is all that's needed. Memory: H·K·V per layer, 6 heads × 128 × 128 ≈
0.1M parameters per GDN layer at 768 wide. Bags of tokens (superposition) are unaffected.

**Cost.** Engineering: small (pass the broadcast state; check the FLA backward for dh0 against the recurrent reference
on sm_120). Compute ≈0.

**Overlaps.** 02-mixers (GDN variants), 03-attention (sinks).

**Below high because** one group, ~1B models only, and the learned-state form is my reduction of the meta-token result,
not the tested configuration.

---

## Screened-out rows: why

**WSM (constant LR, merge instead of decaying).** Ant's WSM paper (2507.17634): Ling-mini "16.3 billion parameters and
1.4 billion active", branched from "a checkpoint pretrained on 10.2 trillion tokens" for "an additional 400B tokens";
Table 1 overall average WSD 62.67 → WSM 63.95. Ling 2.0 (2510.22115 §3.2.3) reports "+1 to +2 points" from the same
experiment. But §4.3.1 of the same paper: away from the data switch "the performance gains over WSD are not as
significant ... the performance of models generated via WSM merging consistently and closely mirrors the results of a
true LR anneal." At the target's scale the independent evidence goes the other way: Hägele et al. (2405.18392 §4.1,
210M) "we find a significant performance boost for SWA on top of a constant LR. Yet, it does not reach the loss values
of explicit cooldowns", and Fig. 12 (33M–360M) "the averaging does not fully close the gap to a LR cooldown". The
target also screened a 50% decay as worse because new layers from depth growth need peak LR; WSM keeps peak LR to the
end but loses the decay's gain. 1.0×. (16-unknowns' terminal shrinkage averaging excludes it.)

**MTP head, re-checked.** MiniMax-M2 series (2605.26494, Table 1; 2B active / 17.8B total, 500B tokens): baseline →
with MTP: MATH 19.6 → 21.3, MMLU 39.8 → 39.7, ARC-C 27.4 → 27.5, KorBench 14.1 → 15.0, HumanEval 29.7 → 30.1. Mellum 2
(2605.31268 §2.1.5, Table 1; 14B MoE, 105B tokens): HumanEval +10.37, MMLU (MC format) +3.57, GSM8K +2.96, but MMLU
(cont.) −0.41, ARC-Challenge −1.20, Winogrande −1.50; "The validation loss curves of runs with and without MTP head were
nearly identical", "at a cost of only 7% additional training time". The gains are in generated answers; CORE and the
suite's bits-per-byte metrics are likelihood-scored, where both labs show parity. At 768 wide with a 65,536 vocabulary
the LM head is a third or more of training FLOPs per token (6·768·65,536 ≈ 0.30 of the logged 0.71 training GFLOPs per
token at 8 layers, ~42%; about a third at 12), and it runs in bf16, so an MTP layer with its own head pass costs
~30–45%, not 7%. The brief's ruling stands; if
generative pass@1 ever joins the METRIC, revisit.

**xIELU.** xIELU paper (2411.13010) Table 2: 1.1B, 125B tokens, final loss SwiGLU 2.353, ReLU² 2.337, xIELU 2.323; 3B
2.273 → 2.258; but Table 3 (3B downstream) aggregate "39.6" vs "39.7", and §4.1: xIELU "initially underperform[s] ...
they match SwiGLU after training on 20B tokens" (≈18 tokens per parameter). Table 4 (1.1B, 4B tokens): PPL 17.52 vs
SwiGLU 17.58. Apertus (2509.14233, Table 3; 1.5B, 100B tokens): 2.037 → 1.997, a single run. The target ends near 20
tokens per active parameter, about where xIELU only catches up. 1.0×.

**Souping parallel decays.** Olmo 3 (2512.13961 §3.5.4): merging two 32B midtraining runs gave "nearly a full point of
improvement in the MC_STEM task cluster", but "Initial experimentation for the 7B model did not show similar gains from
model merging". Instella-MoE (2609.00791 Table 5): three 100B-token mid-training variants 79.23 / 79.11 / 79.73, equal
soup 80.90, at three times the decay compute. At fixed wall-clock that compute comes out of the stable phase. 1.0×.

**Prune-and-distill initialization.** Ministral 3 (2601.08584): "Cascade Distillation, an iterative pruning and
continued training with distillation technique" from Mistral Small 3.1; SlimQwen (2605.08738): "pruning a pretrained MoE
consistently outperforms training the target architecture from scratch under the same training budget". No open model
shares Chrysalis's GDN + MoE + AttnRes + MoME architecture or its 65k tokenizer, and the recipe is from-scratch; the
teacher's pretraining compute is not counted. Not applicable.

**ZAYA1 MLP router.** Both Zyphra reports state "parameter-matched ablations show that the router is a strong target for
marginal parameters" and show only a router-entropy curve (2605.05365 Fig. 4); no loss or benchmark number. Dropped
after three tries for a quantified source.

**SMEBU.** Introduced together with five other fixes mid-run; Arcee §6: "we did not have time to run controlled
ablations to attribute stabilization to any individual change."

**RSDB.** Arcee §3.2: "enabling RSDB reduced BatchHet by 46% and improved loss over a sequential packing baseline". The
gain comes from undoing sequential packing's batch correlation; chrysalis/data.py already draws each row from a random
offset in a random shard of a weighted-random source.

**Sinkhorn-balanced momentum (DeepSeek V4.1 §2.5).** "Like Muon, this approach requires only a momentum buffer while
empirically outperforming Adam", with no number; the SinkGD paper (2502.06742) applies it to linear layers against
Adam, not to embeddings or tables. Its sure benefit is optimizer memory (one state instead of two) on the MoME table.

---

## Lab evidence for other lanes' rows (numbers only; those lanes own the rows)

**01-moe — the locked "finer, sparser experts" row (128 × 256, top-6 + 2 shared).** It doubles granularity g (4 → 8,
expert width 512 → 256) and doubles expansion E (total/active FFN, 8.25 → 16.25) at once. Lab ablations near the
target's scale separate the two:
- MobileMoE (Meta, 2605.27358 §3.3; 0.3–0.9B active, 100–500B tokens): "Finding 2: Fine-grained experts (g>1) achieve
  substantially lower loss at fixed compute ... but exhibit diminishing returns beyond g=8"; "g=16 incurs much higher
  per-step overhead (~50% more wall-clock time) than g=8 with negligible loss reduction (<0.01)". On expansion: "increasing E reduces loss with
  diminishing returns beyond E=8", and at 0.3B active "E=8 and E=16 converge to similar final loss, but E=32 shows
  performance regression". "Finding 3: With a shared expert, the on-device MoE model achieves lower loss".
- MiniMax-M2 (2605.26494 Table 1; 2B active / 17.8B total, 500B tokens): 32 experts top-2 → 128 experts top-8 (4×
  granularity, same E): MATH 19.6 → 24.1, MMLU 39.8 → 40.2, ARC-C 27.4 → 27.8, KorBench 14.1 → 14.8, HumanEval 29.7 →
  32.5.
- Mellum 2 (2605.31268 §2.1.2): "consistent with prior work suggesting that high sparsity can be detrimental at smaller
  scales ..., our benchmark evaluations confirmed that models with lower sparsity (more active experts) produced better
  quality" (8 of 64 over 2 of 64).
- Hunyuan-A13B (2609.27284 §2.2): "increasing the number of shared experts beyond one yields
  diminishing returns, with only marginal improvements (or even fluctuations) in model effectiveness".
- Mellum 2 §3.4.5: "per-sequence balancing producing slightly better loss on short runs" than global-batch balancing
  (consistent with the brief's ruling on global balancing).
- Read together: the granularity half of the locked row has lab support at sub-billion active; the doubled expansion
  does not, even at MobileMoE's 100–500B tokens, and the target's 1.9B tokens give each expert far fewer tokens still.
  64 experts × 256 with top-6 + 2 shared keeps E ≈ 8 and takes g = 8.

**04-residual — AttnRes granularity (04 claimed "Full AttnRes").** The target runs per-layer blocks (`attnres_blocks=8`
gives one layer per block at 8 and 12 layers, i.e. S = 2 sublayers). AttnRes paper (2603.15031, Table 4 and Fig. 6,
16-layer model): Full AttnRes 1.737; "S=2, 4, 8 all landing near 1.746"; "w/ input-dependent query 1.731"; Table 2:
Block (N=8) vs Full at 194M–528M active: 1.909/1.899, 1.875/1.874, 1.809/1.804, 1.746/1.737, 1.693/1.692. Qwen3.8-Next
(2608.30320 Table 6, 28 layers): pre-norm 1.789 (1.787 with GatedNorm), Block S=4 1.773 (1.768), Block S=2 1.770
(1.766), Full 1.762 (1.758), Gated Residual 1.762; "GN lowers the loss at every setting, by 0.004–0.005 on AttnRes".
Two labs agree on ≈ −0.008 to −0.009 from S = 2 to Full (≈1.04× at the target's slope). The target's final norm before
the head is a plain RMSNorm; Qwen reports that fusing the final read into a gated read "further reduces the gradient
norm".

**02-mixers.** Olmo Hybrid (2604.03444, Fig. 1): GDN 3:1 hybrid vs Olmo 3 at 7B: "the same Common Crawl loss in 35%
fewer tokens and the same MMLU accuracy using 49% fewer tokens"; fixed-exponent scaling law, data coefficient "83.7 vs.
94.9" with non-overlapping CIs (60M–760M). Independent support for the held "Chrysalis over a tuned plain transformer"
row. Ling 2.6 (2606.15079 Table 2, equal FLOPs): 7:1 linear:full "Best scaling trend", 15:1 "Notable loss
degradation". MiniMax-M2 (§2.2.2) kept full attention: hybrids "showed degraded performance on retrieval, multi-hop
reasoning, and in-context learning tasks". MiMo-V2-Flash (2601.02780 Tables 2–4) and Step 3.5 Flash (2602.10604 Tables
1–2, 10) are SWA hybrids: a sink bias "consistently recovers or improves performance relative to the all-GA baseline";
head-wise gates beat sink tokens (62.46 → 64.43, 100B-A10B);
more SWA query heads close the gap to full attention. These bear on SWA, not GDN.

**06-tokenizer.** Arcee Trinity (2602.17004 §2.1.2): SuperBPE "achieved substantially better compression ... (~29% fewer
tokens) ... we were unable to reproduce a corresponding improvement in downstream model performance at our experimental
scale." A lab-scale failed replication for 06's SuperBPE row.

**07-optimizer.** K2-V2 (LLM360, 2512.06201 §3.2, "Hyperparameter Selection") sets weight decay from the AdamW timescale τ_epoch = B/(ηλD), "scaling
the optimal timescale proportionally to 1/√TPP", at 70B: lab adoption of the rule behind the locked weight-decay row.
EPFL 2606.25971 App. D, Fig. 16 (181M, LR swept per convention): for plain Muon "the unit-RMS-norm factor ... and the
shape-scaling factor max(1, √(d_out/d_in)) are essentially tied for best, while the RMS-matching factor is noticeably
worse" — the target uses the RMS-matching 0.18·√max(m, n). Qwen3.8-Next §3.1: Polar Express with 8 Newton–Schulz steps
"reduces both the magnitude and frequency of gradient-norm spikes"; splitting gate/up "the loss is essentially unchanged
while benchmarks improve slightly" (the target splits experts' gate/up already); output gates on AdamW "on par with or
slightly better than Muon" (already so). Step 3.5 Flash §4.1.1: bf16 Polar Express "can rarely yield extreme
intermediate outliers", fixed by running the iteration in fp16. NVIDIA Nemotron-Flash (Table 4, AdamW, no weight decay):
unit-norm weight projection lowers Wikitext PPL 18.67 → 18.03 and raises CR 53.81 → 54.85 at 1B / 100B tokens (similar
for DeltaNet and Mamba2); with Muon this is the hyperball family.

**08-schedules.** Kimi K3 (2607.24653 §3.2): with a separate scaling-law search per schedule, "cosine decay consistently
achieves a lower final loss than WSD" (no numbers). Laguna (2605.27605 §3.1.1): "naively tuned WSD runs sometimes
underperform tuned cosine at matched compute". K2-V2 pilot (257M, 41.5B tokens): cosine to zero 2.815, cosine to 10%
2.845, linear to zero 2.817. Index-1.9B (2607.09885 §6.5): WSD with curated data in the decay is best (38.10). MSRA
orthogonal growth (2510.08008): layer copying of converged MoEs, "adding a small amount of noise to newly copied experts
is crucial" (relevant to the locked expert-width-growth row).

**09-objectives.** MTP numbers above. Arcee added z-loss mid-run at 1e-6 ("larger values destabilized the network"),
no ablation.

**11-data-web and 12-data-reason.** Nemotron 3 Ultra legal data: LegalBench 64.6 → 74.7; fact-seeking QA in the final
100B tokens: SimpleQA (MC) 40.24 → 50.16. Nemotron 3 Nano: an extra LLM quality-filter pass removing 10.6% of tokens
"slightly improved accuracies". Olmo 3: the midtraining mix with instruction and thinking data "performs better on every
base eval measure" (§3.5.4); quality-aware upsampling vs naive filtering in a data-constrained 1B/100B simulation
(Table "Quality-aware upsampling outperforms naive data filtering"). Falcon-H1-Tiny (TII, 90M): a "memorization window"
estimated at ~5 GT for a 100M model; they cite "≳100 repetitions of SFT sources like 'Tulu3' during 800 GT" as implicit
confirmation that repetition spaced beyond the window does not overfit; SFT data from step 0 (25% of the mix) beat SFT
after pretraining on IFEval (66.08 vs 53.47 after DPO). daVinci-LLM (2603.27164): masking the question in QA pretraining
data +0.37 overall. K2-V2 and Mellum 2 both use best-fit packing; K2-V2: "this feature improves loss given the same
model and data" (supports 11's locked packing row, no number). Marin 32B retrospective: a Feistel shuffle "removes the
cooldown phase shift versus the prior linear permutation". DeepSeek V4.1 drops "text generated by weaker models" as
"implicit duplication" at 45T tokens (a large-scale choice, not evidence against synthetic data at 1.9B).

---

## Reports swept, with what they hold for Chrysalis 6

| Report | Pretraining ablations with numbers | For Chrysalis 6 |
|---|---|---|
| Qwen3.8-Next (2608.30320) | GDN vs SWA vs full (Tab. 1), residual (Tab. 5–6), n-gram (Tab. 7–9), batch, LR, stress test | All in the target or claimed (04, 05) |
| Kimi K3 (2607.24653) | None per component ("2.5×" lumped); cosine > WSD | Cross-ref 08 |
| AttnRes (2603.15031) | Full vs Block, block size, query type | Cross-ref 04 |
| DeepSeek V4 (2606.19348), V4.1 (2609.19969) | None quantified | Screened (Sinkhorn optimizer) |
| GLM-5 (2602.15763) | GQA-8 vs MLA + Muon Split; DSA | Not applicable at 4K with GQA-2 |
| Gemma 4 (2607.02770) | None (K=V global, p-RoPE, PLE described only) | — |
| MiMo-V2-Flash (2601.02780) | SWA window, sink | SWA only; cross-ref 02 |
| MiniMax-M2 series (2605.26494) | Fine-grained experts, MTP, SWA hybrids | Cross-ref 01; MTP screened |
| Step 3.5 Flash (2602.10604) | Hybrid layouts, gate vs sink | Cross-ref 02 |
| Nemotron 3 Nano/Super/Ultra (2512.20848, 2604.12374, 2606.15007) | Data ablations, NVFP4 | Row 3; cross-ref 11/12 |
| Nemotron-Flash (2511.18890) | Weight norm, meta tokens | Row 4; cross-ref 07 |
| Olmo 3 (2512.13961), Olmo Hybrid (2604.03444) | Midtraining, souping; hybrid scaling laws | Souping screened; cross-ref 02, 12 |
| Ling 2.0 (2510.22115), WSM (2507.17634), Ling 2.6 (2606.15079), Ant hyperparameter laws (2609.08690), PowLU (2605.25704) | WSM, MTP (qualitative), hybrid ratio, LR/batch vs sparsity, activation parity | WSM screened |
| Arcee Trinity (2602.17004) | SuperBPE null, RSDB | Cross-ref 06; RSDB n/a |
| ZAYA1 (2511.17127, 2605.05365) | Router (qualitative) | Screened |
| Motif 2.6B / 2 / 3 (2508.09148, 2511.07464, 2608.09119) | None quantified | Row 2 (adoption) |
| Apertus (2509.14233) | xIELU, AdEMAMix, Goldfish (1.5B single runs) | xIELU screened; AdEMAMix is 07's |
| Falcon-H1-Tiny (TII, 2026-01), LRM (2601.04890) | Learnable multipliers, data repetition | Row 1; cross-ref 12 |
| MD Decoupling (EPFL, 2606.25971) | Row/column gains, sphere, Muon scale factor | Row 1; cross-ref 07 |
| MobileMoE (Meta, 2605.27358) | E, g, shared-expert sweeps at 0.3–0.9B active | Cross-ref 01 |
| Mellum 2 (2605.31268) | MTP, sparsity, balancing | MTP screened; cross-ref 01 |
| K2-V2 (2512.06201), Laguna (2605.27605), Index-1.9B (2607.09885), Hunyuan-A13B (2609.27284) | Schedules, WD rule, packing, shared experts | Cross-ref 01, 07, 08, 11 |
| Instella-MoE (2609.00791) | Gated MLA +0.47, FarSkip, souping | Souping screened |
| Ministral 3 (2601.08584), SlimQwen (2605.08738) | Pruning + distillation | Not applicable |
| Marin 32B retrospective | Shuffle; QK-norm fixed spikes | Cross-ref 11 |
| daVinci-LLM (2603.27164) | 200+ data ablations at 3B | Cross-ref 11/12 |
| Solar Open 2 (2607.20062), ERNIE 5.0 (2602.04705), Self-Improving Pretraining (2601.21343), Youtu-LLM (2512.24618) | Weight transfer, elastic training, RL-in-pretraining, curricula | Not read in depth; nothing at the target's scale in their abstracts |

## Sources

- https://arxiv.org/abs/2601.04890 · https://tiiuae-tiny-h1-blogpost.hf.space/ (Falcon-H1-Tiny PDF) ·
  https://arxiv.org/abs/2606.25971
- https://arxiv.org/abs/2411.03884 · https://arxiv.org/abs/2508.09148 · https://arxiv.org/abs/2511.07464 ·
  https://arxiv.org/abs/2608.09119 · https://arxiv.org/abs/2605.25704
- https://arxiv.org/abs/2606.15007 · https://arxiv.org/abs/2604.12374 · https://arxiv.org/abs/2512.20848
- https://arxiv.org/abs/2511.18890
- https://arxiv.org/abs/2507.17634 · https://arxiv.org/abs/2510.22115 · https://arxiv.org/abs/2405.18392
- https://arxiv.org/abs/2605.26494 · https://arxiv.org/abs/2605.31268
- https://arxiv.org/abs/2411.13010 · https://arxiv.org/abs/2509.14233
- https://arxiv.org/abs/2512.13961 · https://arxiv.org/abs/2609.00791
- https://arxiv.org/abs/2601.08584 · https://arxiv.org/abs/2605.08738
- https://arxiv.org/abs/2605.05365 · https://arxiv.org/abs/2511.17127 · https://arxiv.org/abs/2602.17004
- https://arxiv.org/abs/2609.19969 · https://arxiv.org/abs/2502.06742
- https://arxiv.org/abs/2605.27358 · https://arxiv.org/abs/2609.27284 · https://arxiv.org/abs/2603.15031 ·
  https://arxiv.org/abs/2608.30320 · https://arxiv.org/abs/2604.03444 · https://arxiv.org/abs/2606.15079 ·
  https://arxiv.org/abs/2601.02780 · https://arxiv.org/abs/2602.10604 · https://arxiv.org/abs/2512.06201 ·
  https://arxiv.org/abs/2605.27605 · https://arxiv.org/abs/2607.24653 · https://arxiv.org/abs/2607.09885 ·
  https://arxiv.org/abs/2510.08008 · https://arxiv.org/abs/2603.27164 · https://arxiv.org/abs/2607.02770 ·
  https://arxiv.org/abs/2602.15763 · https://arxiv.org/abs/2606.19348 · https://arxiv.org/abs/2609.08690 ·
  https://marin.readthedocs.io/en/latest/reports/marin-32b-retro/
