# 03-attention: attention at short context (the full-attention layers at 4K)

Lane 03, /10x run of 2026-10-05. Locked rows given: none. Rows added: 3. Rows raised or lowered: 0.

| Lever | Expected | Confidence | Evidence |
|---|---|---|---|
| Dynamic head composition (DCMHA: query-wise post-softmax composition, rank 2) in the 3 full-attention layers, as a Triton second pass beside cuDNN flash | 1.02× | medium | DCFormer 2405.08553 §4.1, Tables 4, 6, 9, 10 (405M–6.9B: 1.67–1.87× compute; +1.4/+1.6 avg at 2.8B/6.9B); modded-nanogpt record #85 (DC alone ≈ 0.0046 nats from one layer, on top of attention gates); MTA 2504.00927 Table 2 (static talking heads −0.019 nats at 880M, independent group) |
| MHA in the full-attention layers (KV heads 2 → 6) | 1.01× | medium | Marin #9288 (MQA → MHA at d768: −0.0254, Sc 0.83 / Sw 0.87; d512: −0.0176, 0.90 / 0.94); Marin #6522 (MLA vs MQA −0.024 at d768); KHA 2510.23052 Table 1 (2 → 32 KV heads −0.009 at A0.8B) |
| Knocking-heads value MLP (one shared, diagonal-initialized MLP on every head's values) in the full-attention layers | 1.01× | medium | KHA 2510.23052 Tables 1, 2, 4, 5 (6 scales: MoE 0.44–1.6B active −0.015 to −0.025; dense 0.61–3.94B −0.004 to −0.020; 1T tokens +1.26 avg) |

**This lane holds no big multiplier for this target.** The full-attention layers are 3 of 12 mixers (2 of 8 before
the growth). At B=4×T=4096 and 8 heads, cuDNN/flash forward plus backward takes 2.75–2.84 ms
(results/2026-10-01_1538_NVIDIA_GeForce_RTX_5090/attn_bench.txt), so about 2.1 ms per layer at our 6 heads. That
puts all three layers at ≤6.3 ms of the 116.9 ms forward plus backward per 16k micro-batch (research/12). That is ≤5%
of the step, less with document masking. Every published attention gain was measured with attention in all layers.
In our hybrid it applies to 3 layers, and the 9 Gated DeltaNet layers already provide recency, position, and
data-dependent state. Rows 1 and 2 conflict on cost (row 1, Overlaps), so take one of them: the lane stacks to
about 1.03×. The rest of this lane's value is the drop list at the end: XSA, DIFF V2, PaTH/FoX/Inkling, extra query
heads, 2-simplicial attention and MTA. Each has a cited reason it doesn't pay at this geometry.

**Loss-to-multiplier conversion used throughout.** It comes from Marin's d768 MoE ablation table (#9288, 3.63B
tokens), the closest published scale to ours: Δ0.0254 ↔ 1.20×, Δ0.0142 ↔ 1.11×, Δ0.0130 ↔ 1.10×, Δ0.0072 ↔ 1.05×,
Δ0.0025 ↔ 1.02×. That works out to about 0.1 nats per doubling, so the multiplier is about 1 + 7Δ for small Δ. Gains
in all-attention models are scaled per layer to our 3 softmax layers, which is the main judgment call in every row.

---

## Row 1. Dynamic head composition (DCMHA), query-wise post-composition, in the full-attention layers: 1.02×, medium

**Source:** Xiao et al., "Improving Transformers with Dynamically Composable Multi-Head Attention", ICML 2024 oral
(arXiv 2405.08553, PDF read).

Verbatim:
- §4.1 (Pile, 2048 context, roughly Chinchilla tokens: 405M/7B, 834M/15B, 1.4B/26B; 24 layers): "DCFormer-834M matches
  the loss of Transformer with 1.87× compute, while DCFormer++-834M matches the loss of Transformer++ with 1.67×
  compute." Figure 3 (bottom) shows the gain over Transformer++ falling with scale, from about 0.08 at 405M to about
  0.05 at 1.4B.
- Table 9 (405M, Pile validation ppl): "TFM++ 11.68 · +static proj. 11.17 · +dyn. proj. 10.95 · +dyn. gate 11.31 ·
  +all 10.79 · DCFM++ 10.83 · +query-wise 10.89 · +key-wise 10.91 · +pre comp. 11.54 · +post comp. 11.05 · R=1 10.87,
  R=2 10.83, R=4 10.89." The text says: "post-compose on attention weights is significantly more effective than
  pre-compose on attention scores"; "query-wise and key-wise branches can work independently".
- Table 4 (300B Pile tokens, zero-shot average): Pythia-2.8B 53.1 → DCPythia-2.8B 54.5 (+1.4); Pythia-6.9B 55.1 →
  DCPythia-6.9B 56.7 (+1.6). DCPythia-6.9B beats Pythia-12B on Pile ppl (5.95 vs 6.01).
- Table 6 (TPU v3, pure JAX, no custom kernels): training throughput "2.8B 396 → 295 ×74.5%", "6.9B 201 → 167
  ×83.1%". Table 10: query-wise only at 3:1 local:global gives ppl 10.92 at 405M, at 92.5% throughput (6.9B).
- §3.2: "we found that there is little difference between grouped composition and all-heads composition on
  performance as well as speed."

**Independent evidence:**
- modded-nanogpt record #85 (records/track_1_short/2026-05-27-MuddGatedAndDC/README.md), on the 768-wide speedrun
  model with per-head attention gates already on:
  - "The DC path is deliberately narrow: post-only, no pre-composition, no dense-dense term, only on the final
    non-paired attention layer."
  - "The base attention still comes from FA3; the custom Triton kernel recomputes the local-window QK softmax and
    adds the DC correction."
  - "Known isolated experiments suggest DC alone accounts for about 0.0046 of that gap".
- Meta's MTA paper (2504.00927), Table 2 (880M, 24 layers, 16 heads, 105B SlimPajama tokens): "Transformer 11.25",
  "Talking heads 11.04". That is static composition, the Branch-1 special case, at −0.019 nats. Its unoptimized
  implementation ran at 14.6k vs 54.3k tokens/s (Table 9).

**What was held equal.** DCFormer: tokens, data and hyperparameters; parameters +2.6% at 1.4B (Table 2). Speedrun:
the record's protocol (fixed target loss, fewer steps). MTA: tokens and model shape.

**Normalized to the target.** The per-layer gain at 405M is 0.0029 nats for query-wise composition (0.07/24) and
0.0027 for the projection branch alone (0.064/24). The speedrun's single layer gave 0.0046. MTA's static variant gave
0.0008 per layer. A central 0.0025 per layer × 3 layers ≈ 0.0075 nats ≈ 1.055× gross. Cost: the second pass
recomputes QK for all 6 heads and runs 2 ranks × 2 KV groups = 4 extra attention-times-value products, about 0.83× a
flash forward pass in FLOPs, in Triton (slower than cuDNN on sm_120), forward and backward. On ≤5% of the step that is
+3–5% wall-clock. **Net about 1.02×.**

**Mechanism for the target.**
- Our 6 heads work independently. DCMHA lets each head read with a query-dependent low-rank mix of the other heads'
  attention distributions. That breaks the per-head low-rank bottleneck of the score matrix and cuts head redundancy.
- With GQA-2, heads in the same KV group share values. Within a group, post-composition reduces to a
  query-dependent mix of their outputs y_h, which costs nothing extra but is weaker. Composing across groups is what
  needs the extra pass.
- DCMHA's gate branch is a per-head output gate. Our full-rank sigmoid output gate already covers it (Table 9: the
  gate branch alone is −0.032 nats), so only the projection branch is new.

**Overlaps:**
- It conflicts with row 2 on cost. Under MHA every head has its own values, so the second pass needs 12
  attention-times-value products instead of 4, and attention costs about 2.5× instead of 1.8×. Take one or the
  other; stacking both nets about 1.0×.
- The 9 Gated DeltaNet layers are untouched. A gated delta-rule analogue of head composition is untested and
  belongs to lane 02.

**What keeps it below high.**
- No hybrid evidence: every result has softmax attention in every layer.
- Only 6 heads per layer, against DCFormer's 16–32.
- The independent replications are thin: the speedrun's isolate is reported informally, and MTA tested only the
  static variant.
- The sm_120 kernel cost is unmeasured.

---

## Row 2. MHA in the full-attention layers (KV heads 2 → 6): 1.01×, medium

**Sources:**
- Marin fast_track hold-one-feature-out ablation (github.com/marin-community/marin/issues/9288; results comment by
  ClassicLarry, 2026-09-20).
- Marin MLA experiment (#6522).
- Knocking-Heads Attention (arXiv 2510.23052, PDF read).

Verbatim, from Marin #9288:
- Baseline: "Baseline `fasttrack-moe-d512` / `-d768`: Paloma macro loss **3.156 / 2.872**. Data-match: 2,385 / 6,930
  steps = 1.25B / 3.63B tokens".
- Result row: "| drop_gqa (full KV = Q heads) | 3.1383 | −0.0176 | 0.90 | 0.94 | 2.8469 | −0.0254 | 0.83 | 0.87 |",
  read as d512 loss, Δ, Sc, Sw, then the same four for d768.
- Definitions: "Sc (equal-tps) = compute the ablation needs to reach the baseline's loss ÷ its own budget"; "Sw
  (MFU-adjusted) = `Sc × tps_base/tps_abl`".
- Shape, from experiments/grug/fast_track/launch.py: d768 is `SmallShape(768, 8, 6, 1, 1)`, meaning hidden 768, 8
  layers, 6 heads, 1 local and 1 global KV head (MQA); `head_dim=128`, `max_seq_len=4096`, `sliding_window=2048`,
  `global_every=4`. The model is a Muon-family MoE in which every layer is softmax attention.

Other sources:
- Marin #6522: "Best config `MLA hd128 dc512 v2 norm_gain XSA` beats it at **both** scales — d512 3.5317 vs 3.5570
  (−0.025), d768 3.1979 vs 3.2219 (−0.024)". It also gives the overhead: "the training flop overhead from MLA is 20%
  for full MLA on every layer, and 5% if we only use on 1/4th of the layers".
- KHA Table 1 (A0.8–6.6B MoE, 18 layers, 32 query heads, 75B tokens, AdamW): baseline loss by KV heads 1/2/4/8/16/32 =
  "1.864 1.855 1.856 1.851 1.849 1.846".

**What was held equal.** Marin: tokens (data-matched), with Sc counted on each arm's own budget and Sw on measured
throughput. KHA: tokens and query heads.

**Normalized to the target.**
- Marin: MQA → MHA in all 8 layers is 0.0032 nats per layer. From 2 KV heads, about half of the 1 → 6 gain remains:
  KHA's curve shows 1 → 2 is the steepest step. That gives 3 × 0.0016 ≈ 0.005.
- KHA's flatter curve gives about 0.001 for 2 → 6 over 3 layers.
- Central about 0.003 nats ≈ 1.02× gross. Cost: K and V projections grow 768 → 768 each from 256: +2.4M matmul
  parameters over 3 layers, +1.7% FLOPs per position. The attention kernel's FLOPs are unchanged. **Net about 1.01×.**

**Mechanism.**
- KV heads don't change attention FLOPs, and the KV cache isn't part of the metric.
- With GQA-2, the 6 heads read only 2 × 128 value dimensions per position. They are the only layers that retrieve
  exactly over 4K, and CORE is scored on few-shot, in-context prompts.
- MHA triples the value read bandwidth.
- Possible upside, unquantified: MoME adds memory into each KV head's values (`MoME(c, self.kvh, ...)`, 2 slots per
  head). With 6 KV heads its reads per token triple with the same table. MoME's size is lane 05's.

**Overlaps:** row 1, on cost. MLA gives the same KV capacity at +5% FLOPs and only adds KV-cache savings, which don't
count here, so MHA is the cheaper way.

**What keeps it below high:** loss only, no benchmarks; no hybrid evidence; our starting point is GQA-2, not MQA.

---

## Row 3. Knocking-heads value MLP in the full-attention layers: 1.01×, medium

**Source:** Zhou et al., "Knocking-Heads Attention", arXiv 2510.23052 (PDF read; Ant Group / inclusionAI).

Verbatim:
- Table 5 (100B tokens, 4 KV heads, 32 query heads, head dim 128):

  | Model | Layers | Baseline | KHA-MLP | KHA-Linear |
  |---|---|---|---|---|
  | MoE 0.44B active | 12 | 1.896 | 1.881 (−0.015) | 1.882 (−0.014) |
  | MoE 0.8B active | 18 | 1.807 | 1.787 (−0.020) | 1.791 (−0.016) |
  | MoE 1.6B active | 23 | 1.762 | 1.737 (−0.025) | 1.742 (−0.020) |
  | Dense 0.61B | 24 | 2.017 | 2.013 (−0.004) | 2.007 (−0.014) |
  | Dense 1.68B | 24 | 1.892 | 1.884 (−0.008) | 1.872 (−0.020) |
  | Dense 3.94B | 36 | 1.815 | 1.811 (−0.004) | 1.807 (−0.008) |

- Table 2 (A0.8B, 75B tokens): value-only MLP 1.832 (−0.024) against baseline 1.856, the best placement; "Gate" on V
  only 1.919 (+0.063).
- §4.3 (1T tokens, 6.1B total / 1.01B active): "the baseline model exhibited numerous training spikes during the first
  half of training, whereas applying KHA significantly reduced spike frequency. Furthermore, once loss stabilized in
  the latter half of training, the model with KHA consistently achieved 0.015 lower loss at equivalent training
  steps." Table 4 overall average 49.13 → 50.39 (+1.26), with MMLU-Pro 23.42 → 21.62.
- §4.1: "All models are trained using Adam optimizer with weight decay 0.1".
- Overhead: "only 0.55% of the total layer computation". The linear variant folds into the projections at inference.

**What was held equal:** tokens, data, shape. Parameters grow slightly with the shared matrices.

**Normalized to the target.**
- The MoE gains coincide with spike suppression: Figure 2 shows spiky baselines.
- Our stack already suppresses spikes. Muon was spike-free at 4× LR and GatedNorm cut spikes 10× in Qwen3.8-Next's
  stress test (research/03).
- The dense rows are the cleaner guide: 0.0002–0.0008 nats per layer.
- Over 3 layers that is about 0.0015 nats ≈ 1.01×, at about zero cost (a 128×128 MLP on 2 KV heads' values per
  token). **About 1.01×.**

**Mechanism.** A shared, identity-initialized transform of every head's values. Heads start isolated and learn to
share a value basis. It acts as implicit regularization across heads; this is the paper's own hypothesis.

**Overlaps:**
- MoME also writes into the values. Apply the MLP before the memory is added.
- An untested transfer to the Gated DeltaNet values belongs to lane 02.

**What keeps it below high:** one group; AdamW only, with Muon untested on the shared matrices; the main mechanism
(spike suppression) is already present in our stack; benchmarks are mixed (MMLU-Pro −1.8).

---

## Checked and dropped (cited reason each; please don't re-research)

- **XSA, exclusive self attention (claimed here).**
  - Paper (2603.09078, Apple, AdamW, every layer attention): 0.7B +0.26, 1.3B +1.03, 2.7B +1.36 average points
    (Table 2). Read off Figures 4–6 at 1.3B: about 0.02 nats.
  - At our width it does nothing. Marin #9288 at d768: "drop_xsa … 2.8709 | −0.0014 | 0.99 | 0.98", and a follow-up
    note: "XSA continues to show no real gains on new recipe."
  - nanochat dev/LOG.md (2026-03-24): "Slightly better step quality but not wall clock".
  - modded-nanogpt record #82: −0.00076 nats.
  - It also conflicts with MoME. Projecting out the self-value would remove a token's own memory row, which is why
    nanochat applied it only to "non-VE layers".
  - Expected 1.00×.
- **DIFF Transformer V1/V2.**
  - V2 (huggingface.co/blog/microsoft/diff-attn-v2) reports "a gap of 0.02 to 0.03 at 1T training tokens" at
    production scale only, with no small-scale or benchmark numbers. It doubles the query heads, roughly doubling the
    kernel time of our 3 layers (+3–5% wall-clock).
  - An independent test of V1 (MTA paper, Table 2, 880M): 11.25 → "11.15 (0.02)" ppl, within about one standard
    deviation.
  - Net ≤ 1.0×.
- **More query heads / attention inner dimension > d.**
  - Kimi K2 (2507.20534 §2.3, Figure 6): "Doubling the number of attention heads yields only modest improvements in
    validation loss (ranging from 0.5% to 1.2%)". That was every layer, MLA.
  - Our 3 layers would gain about 0.002–0.006 nats against +7–9% cost (q, gate and o projections plus the kernel).
  - Net < 1.
- **Data-dependent or learned positions in the full layers: PaTH, FoX, Inkling's query-conditioned bias, GRAPE,
  stick-breaking, selective attention.**
  - The all-attention gains are real:
    - PaTH 2505.16381 Table 2 (760M, 50B tokens, 4096 context): Wiki ppl 19.01 → 18.03, average 52.7 → 54.2.
    - GRAPE 2512.07805 Tables 1–2: additive biases beat RoPE by 0.6–1.5 points.
    - Marin #9438: MLA+Inkling 1.08–1.12× compute (with MLA folded in) at 0.93–0.97× throughput. Without a kernel it
      ran 189–191k vs 250k tok/s (#7208, "not promotable").
  - In a Gated DeltaNet/KDA hybrid, the global layers' position scheme doesn't matter at short context:
    - Qwen3.8-Next (2608.30320): "RoPE and a NoPE variant … show little difference during pretraining".
    - Kimi Linear (2510.26692, Table 5, 1.4T tokens): "Kimi Linear (RoPE) attains similar scores on short-context
      tasks".
    - Marin d768: "full_rope_local … −0.0001 | 1.00".
  - PaTH's Householder products are the delta rule's algebra, which our 9 Gated DeltaNet layers already apply. Its
    Triton kernel is 1.2–1.3× Triton FA at 8K–16K (2505.16381 Figure 1), more against cuDNN.
  - FoX's own ablation says gains "decrease as we increase the model size" and grow with context (2503.02130).
    Stick-breaking is only "competitive" with softmax+RoPE (2410.17980).
  - Net ≤ 1.01×.
- **2-simplicial attention** (2507.02754): "On models smaller than 2.0 billion (active) parameters, we see no gains
  from using 2-simplicial attention." Its own 1B rung has worse NLL (+0.79% GSM8k, Table 2).
- **Multi-Token Attention** (2504.00927): 11.25 → 10.91 ppl at 880M, but 5.7k vs 54.3k tokens/s, with no
  flash-compatible kernel (Table 9).
- **TPA** (2501.06425), **MEA** (2601.19611: 46.39 vs 45.88 average at 1B), **IHA** (2602.21371: P² attention cost,
  FLOP parity only with local windows), **paired-head attention** (modded-nanogpt #58: −65 steps on 128-token windows;
  it doubles the key sequence, which on 4K global layers doubles kernel cost), **mixed-width QK** (#90/#92: a speed
  trick for attention-bound 124M models; ≤1% here). All are single-group, dominated by rows 1–3, or cost more than
  they return at ≤5% attention share.
- **MLA** (Marin #6522): the same KV-capacity gain as row 2 at +5% FLOPs. The KV-cache savings don't count toward
  the metric.
- **Value / projection gates** ("Abstention and Noise Filtering", 2609.22005: sink+projection gate best,
  10M–350M). We already have a sink plus a full-rank elementwise output gate, a superset.
- **Q/K learning-rate slowdown for upper layers** (2605.10504): "in LLaMA-style blocks, the same intervention is
  nearly unnecessary".
- **LEMA** (2609.25802): "Matched softmax transformers approximately half their size", i.e. worse.
  **Quantized softmax** (2609.33591): +0.004 nats at K=16; a speed lever only where attention dominates.

## Components the target already has, checked against new evidence (no change)

- **Sigmoid output gate.**
  - Marin d768: "drop_attn_gate … 2.8749 | +0.0025 | 1.02 | 0.99", about break-even on wall-clock for a headwise
    gate.
  - nanochat d12 (2026-01-17): "Attention gates | No improvement".
  - Qwen and Kimi Linear (Table 1: without the gate 5.67 vs 5.65 validation ppl) favor it.
  - Nothing overturns it. Narrowing our full-rank 768×768 gate to headwise would save under 1%.
- **Half RoPE.** Marin d768 −0.0001; nanochat "No improvement". Neutral at 4K; keep it for long context.
- **Block AttnRes** (lane 04, noted for the lead). Marin #9438 independently confirms it: d512 −0.029 (1.19×), d768
  −0.031 (1.25×), d1024 −0.028 (1.26×), d1280 −0.022 (1.23×), at 0.94–0.98× throughput.

## Handoffs (other lanes' claims, not researched here)

- Key offset / KV-shift on the attention keys: Canon, lane 02. Marin's ladder kept "MLA partial key offset".
- Attention temperature / QK-gain: lane 14.
- FP8 attention: lane 13.
- Value residual: lane 04.
- MoME reads per head: lane 05.
- Hybrid ratio and placement: lane 02.
