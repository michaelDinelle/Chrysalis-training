# 05-memory: memory tables, n-gram embeddings, input-vocabulary scaling (2026-10-05)

| Lever | Expected | Confidence | Evidence |
|---|---|---|---|
| Engram n-gram tables beside MoME, built as a plain hashed bigram table (5× vocab rows, zero-init, added to the embedding source) rather than canonical Engram | 1.05× | low-medium | MoME 2609.15126 Tab. 12/16/17; modded-nanogpt #201 and ANVIL2; nanochat LOG 2026-01-27/28; our screens 2026-10-01; 2601.07372; 2608.30320 Tab. 7–9; failed: 2609.35578, 2605.20948 |
| MoME memory doubled (151M → 302M) with rows grouped 2:1 by embedding kNN (c_grp = 2) | 1.07× | medium | MoME 2609.15126 Tab. 2, 17 (768×12, 3 seeds); JTok 2602.00800; nanochat VE log 2026-01-17; X-GRAM 2604.21724 Tab. 5 |
| Memory Grafting: frozen n-gram memory from a strong donor model's mid-layer states (exact 2–4-gram match, hashed table as fallback) | 1.15× | low | 2605.20948 Tab. 1, 2, 5 (768×12 MoE at 0.29B active; 1024×24 at 0.55B active) |

Rows: 1 raised (locked row, confidence low → low-medium, Expected kept), 2 added, 0 lowered.

## How Δloss becomes a multiplier here

One conversion is used throughout, stated once:

- **In-house:** Chrysalis 4 vs Chrysalis 2 ended 0.020 nats/token lower on validation without code. Over the stable phase, that was a 1.07–1.17× multiplier (research/11). That gives ≈1.10× per 0.020 nats at the target's scale, or ln k ≈ 4.8 · Δnats.
- **Cross-check:** Chinchilla's data term at 1.9B tokens gives dL/dlnD ≈ 0.28 × 1.03 ≈ 0.29 nats per e-fold. That puts 0.020 nats at 1.07×, so the conversion carries roughly ±30% in ln k.
- **Papers that report bits per byte with 32k BPE:** 1 bpb ≈ 3.1 nats/token (≈4.5 bytes/token), so ln k ≈ 15 · Δbpb.
- **CORE (nanochat family):** about +0.13 CORE per 10× compute (research/10), so ln k ≈ 17.7 · ΔCORE.

## Row 1: Engram n-gram tables beside MoME (locked row; Expected kept at 1.05×, confidence low → low-medium)

### What the locked row cited, corrected

2501.16975 is the Over-Tokenized Transformer (Over-Encoding, ByteDance), not Engram, which is 2601.07372.

- Over-Encoding (OE) is the same lever at a different site: hashed 2/3-gram embeddings summed into the input embedding.
- With Block AttnRes, the embedding is a source every block can attend to. That makes the input site the natural one for us, so OE is folded into this row rather than given its own.

### Closest evidence to the target: an n-gram table beside a token-indexed value memory, at 768 wide

**MoME paper, 2609.15126, nanochat d12 (768 wide, 12 layers, 3e18 FLOPs ≈ 3.3B tokens, 3 seeds, iso-FLOP).**

Table 17 (Bigram vs MoME at matched memory; val bpb / CORE):

| | val bpb | CORE |
|---|---|---|
| Base | 0.8785 | 0.1447 |
| Bigram 151M | 0.8636 | 0.1533 ±0.0116 |
| MoME 151M | 0.8621 | 0.1571 |
| MoME 302M | 0.8569 | 0.1635 |

> "MoME achieves lower validation bpb than the matched-memory Bigram row at every tested memory size." (§4.3)

Table 12 is the compound case: MoME slots indexed by a bigram hash, with one table shared across layers. Val bpb / CORE:

| Memory budget | Bigram-indexed MoME | Token-indexed MoME (Table 17) |
|---|---|---|
| 151M (6V × A2/6) | 0.8624 / 0.1647 | 0.8621 / 0.1571 |
| 302M (12V × A2/6) | 0.8582 / 0.1549 | 0.8569 / 0.1635 |
| 604M (12V × A2/12) | 0.8546 / 0.1604 | 0.8533 / 0.1586 |

- At equal memory, bigram indexing matched token indexing at 151M and lost by 0.0013 bpb at 302M and 604M. CORE moved within noise.
- The paper's own claim is narrower: the compound "improves over Bigram under the same parameter budget" (§4.3, "Compound scaling with Bigram"). It does not claim to beat MoME.
- Read as added memory, the n-gram-indexed 302M (0.8582) against MoME 151M (0.8621) is −0.0039 bpb ≈ 1.06×.

**modded-nanogpt PR #201 (124M; the model already had value embeddings).**

> "Bigram Hash Embedding (-5.1s)" … "Reduce step count from 1765 to 1600"

- This is ≈5% of a 104.9 s record.
- On design: "I did some of testing on more advanced ways to integrate the hashed embeddings with gating, trigrams, and multiple hashes. Very simple direct addition to the residual stream outperformed by a decent margin."

**nanochat dev/LOG.md (Karpathy; the model already had value embeddings).**

- 2026-01-27, at d12: "Still, on all axes (steps, wall clock, flops), this somewhat parameter-bloated architecture beats the baseline". The same entry reports that the full Engram gate gave a "Slight improvement, but quite a bit of complexity added", that "Trigrams didn't help", and that early-only injection "Actually hurt performance".
- 2026-01-28: "At larger scale (d25), the improvement was tiny and disappeared entirely when measured by wall clock time. It also bloated the VRAM used."

**Our screens (results/2026-10-01_screens/report.txt).** These used Chrysalis 1's canonical Engram, no MoME and 5 tokens/parameter.

| Width | Multiplier for removing Engram | Engram's multiplier |
|---|---|---|
| 384 | 1.09× | 0.92× |
| 512 | 0.96× | 1.04× |
| 640 | 0.94× | 1.06× |

- CORE deltas were 0.0131, −0.0018 and −0.0013, all inside the 0.027 noise floor.
- MoME instead of Engram scored 1.36× / 1.07× / 1.10× at the same widths.

### Larger scales (benchmarks move there, but not at our size)

- **Engram, 2601.07372 §6.2.** On a 12-layer 3B MoE with 0.56B active and 100B tokens: "achieving Val Loss = 1.768, a substantial improvement over the MoE baseline (Δ = 0.04)." At 27B against an iso-parameter MoE: MMLU +3.0, BBH +5.0 (§4.2).
- **Qwen3.8-Next, 2608.30320 §2.3.** These runs used 300 tokens per active parameter, with a GDN hybrid.
  - Table 7: n-gram embedding at layer 2 took loss 1.585 → 1.541 and the average 45.44 → 47.94.
  - Table 8, trading experts for slots at a fixed budget: "downstream benchmarks show no clear improvement over the MoE-only baseline."
  - Table 9: "Loss decreases monotonically as the N-gram vocabulary grows, while downstream performance does not follow the same trend". Benchmarks peak at 20–50× the vocabulary.
  - On GDN: "the relative performance of different placements is similar under full attention and GDN".
- **OE, 2501.16975 Table 1.** OLMoE-1.3B (260M active, 500B tokens): loss 2.554 → 2.472, downstream 0.510 → 0.524. The authors add: "in terms of downstream evaluation metrics, the performance improvement of OE diminishes … the sparse parameters utilized in the MoE architecture … may overlap with the benefits provided by sparse embedding parameters" (§4.1).
- **LongCat, 2601.21204 §3.1.** "N-gram Embedding should be introduced when the number of experts exceeds its 'sweet spot'". At 280M activated it "consistently underperforms its MoE counterpart once the ratio exceeds 30". Our total/active ratio is about 7.7.

### Failed or shrinking replications below 1B

- **FactorEngram, 2609.35578 Table 1 (Baidu reproduction of Engram).** At 340M, WikiText PPL went 23.19 → 22.29 and the average 48.10 → 49.06. At 1B with 120B tokens, WikiText went 15.57 → 15.60 and the average 55.61 → 55.81.
- **Memory Grafting, 2605.20948 §4.2.** "vanilla Engram underperforms the MoE baseline in this 1B-scale setting, with 45.03 versus 45.62" (768×12, 0.29B active).
- **X-GRAM, 2604.21724 Table 3.** Engram at 1.15B averaged 46.9 against a 47.4 baseline. At 0.73B it averaged 47.2 against 44.7.
- **MoME paper Table 16 (d24, 6e19, one seed).** The canonical Engram adaptation scored 0.7029 bpb / 0.2698 CORE. Bigram scored 0.6943 / 0.2871, against pure dense 0.7042 / 0.2843 (Table 19). Bigram's bpb gain barely moved CORE.
- **Engram-Nine, 2601.16531.** "the collision-free design does not consistently improve validation loss".

### What was held equal

- MoME paper: FLOPs, tokens, seeds and backbone. The memory budget was matched within each table.
- modded-nanogpt: the validation target (3.28), with steps cut.
- nanochat: steps, FLOPs and wall-clock, all reported.
- Our screens: FLOPs-matched and paired.

### Multiplier for the target

- At 768×12 with a token memory already present: 1.06× (MoME Table 12, as added memory), ≈1.05× wall-clock (#201), "all axes" at d12 (nanochat), and 1.06× at 640 (our screen).
- The simple form costs about 1% of wall-clock.
- **1.05×.**

### Mechanism at the target

- MoME is indexed by the current token only. Its slot gate reads the hidden state at layers 3/7/11, the full-attention layers.
- A bigram/trigram table gives arbitrary vectors conditioned on the previous token(s) from layer 0. The GDN width-4 convolutions are linear in their neighbours and can't build those vectors.
- Overlaps with what Chrysalis 6 has or adds:
  - the GDN short convolutions;
  - Canon convolutions (02-mixers' locked row): local mixing, the same role;
  - MoME: static per-token memory.

### Implementation the evidence supports

Use the nanochat / modded-nanogpt "engram-lite", not canonical Engram, which Chrysalis 1 used:

- **Table:** hash `(36313·x[t]) ^ (27191·x[t−1]) mod (rows−1)`, with rows = 5 × vocab = 327,680. nanochat: "Swept a number of settings and 5 was optimal".
- **Init:** zero.
- **Injection:** with AttnRes, add it to the embedding source; otherwise add it to every block with a learned λ (init 0.1).
- **Optimizer:** AdamW at the embedding LR.
- **Superposition:** in the bag phase, read the mean of the bag's bigram rows, the way MoME reads bags now. Chrysalis 3 showed that skipping memory during bags is costly.
- **Larger tables help loss, not benchmarks.** ANVIL2's dose grid (124M; rows → final val CE):
  - 377,280 → 3.3149 / 3.3152
  - 21,150,720 → 3.2825 / 3.2863
  - 84,602,880 → 3.2791

  "worth ~5 millinats of val there, and ~36 millinats against record #89's row count." Qwen Table 9 shows benchmarks saturate beyond 20–50× the vocabulary. That makes ~1.3–3.3M rows the ceiling with benchmark evidence, and only for much longer training.

### Cost

- **Compute:** hashing runs in the loader, plus one gather and one scatter per token. There are no projections in this form; canonical Engram's W_K/W_V add about 1.2% FLOPs.
- **GPU memory:** 252M parameters take 4.0 GB with fp32 AdamW, or about 0.5 GB with a bf16 table and modded-nanogpt's row-RMS Adam (β1 = 0, one fp32 per row). The 12-layer peak is now 21.1 GB on a 31.4 GB card (research/12).
- **Engineering:** small. Chrysalis 1's hashing and tree_taps code exists.

### Overlaps

- Row 2: both add sparse memory. Adopting both should give about 1.09–1.10×, not 1.12×.
- Row 3: Memory Grafting contains this table as its fallback, so the two stack.
- Canon convolutions.

### What keeps it below high

- **Benchmarks:** no source shows a benchmark gain for an n-gram table on top of a token-indexed value memory below 1B. The MoME paper's compound CORE results are within noise.
- **Mechanism overlap:** MoME Table 12 has token indexing ≥ n-gram indexing at equal parameters at our width.
- **Scale trend:** the gain fades from d12 to d25 (nanochat) and from 340M to 1B (FactorEngram). That fails CLAUDE.md's three-rung scale test at sub-1B. It returns at ≥0.5B active with MoE and long training (Engram, Qwen, LongCat).

## Row 2: MoME memory doubled, 151M → 302M, rows grouped 2:1 (new, 1.07×, medium)

### Where the target is now

Chrysalis 4 has MoME on the 3 full-attention layers, each 65,536 rows × 6 slots × 128 = 50.3M, so 151M in total after growth (chrysalis/model.py `MoME`). That equals the MoME paper's d12 151M budget, which spreads 6 layers × 32,768 rows × 6 slots.

### Verbatim (2609.15126, d12, 3e18 FLOPs, 3 seeds, iso-FLOP)

Table 17:

| Memory | val bpb | CORE | wall (min) |
|---|---|---|---|
| 151M | 0.8621 ±0.0003 | 0.1571 ±0.0030 | 111.89 |
| 302M | 0.8569 ±0.0002 | 0.1635 ±0.0067 | 115.68 |
| 604M | 0.8533 | 0.1586 | 123.70 |

- CORE peaks at 226–302M.
- The wall-clock rise comes from DDP world size 4, which all-reduces each dense table gradient. On one GPU, the added cost is the optimizer's memory traffic: about 3 ms on a 90 ms optimizer step per ~2 s training step (research/12), so under 1%.

Table 2, row grouping (c_grp = 2):

| Budget | val bpb | CORE |
|---|---|---|
| 151M | 0.8621 → 0.8611 | 0.1571 → 0.1583 |
| 302M | 0.8569 → 0.8561 | 0.1635 → 0.1664 |

> "c_grp = 2 gives the highest CORE at both budgets" (§4.3)

- The grouping map is a kNN over a lightly trained embedding. Chrysalis 4's trained embedding serves at no cost.

### Normalization

- −0.0052 bpb ≈ 1.08× at 3.3B tokens.
- Our rows see about 3.5× fewer updates: 1.9B positions over 65,536 rows, against 3.3B over 32,768.
  - OE: "The larger vocabulary size requires longer training until the gains converge" (§4.2, Fig. 9).
  - Engram-40B was under-trained at 262B tokens (§4.2).
- That gives ~1.06× for the doubling, plus ~1.01× for grouping, which targets exactly the under-trained rare rows. **1.07×.**

### Independent support (token-indexed parameters scale log-linearly)

- **JTok-M, 2602.00800 §4.2.2:** "each doubling of JTok-M parameters reduces the loss by approximately 0.0118" (MoE backbones). Its 35% compute saving (Table 4: 2.6537 → 2.5981 at 3e18) needs η = 50, which would be 4.7B parameters at our 94M active.
- **nanochat VE, 2026-01-17:** "Any attempt to reduce the capacity of value embeddings (param sharing, low rank, projections) fail. The model wants many of them".
- **X-GRAM Table 5 (frequency-aware rows):** "Hybrid 1× (50% memory) improves average accuracy from 47.53 to 48.48 while reducing the table parameters from 2.35B to 1.17B".

### Caution

MoME Table 13 tested the memory on an MoE backbone (d24, 6e19, one seed):

| | val bpb | CORE-22 |
|---|---|---|
| MoE-FFN | 0.6903 | 0.2886 |
| MoE-FFN + MoME | 0.6913 | 0.2986 |

So the memory added no loss gain on an MoE backbone there, and +0.010 CORE. Our own screens did show MoME gains on our MoE: −0.153 at 384 and −0.039 at 512 against the earlier MoME settings.

### Mechanism

- More context-gated slots per token row. Grouping moves capacity from rare tokens, whose rows are under-trained, to slots on frequent ones.
- **Design inference (unverified):** if the added 151M goes to one GDN layer per group, inject it before that layer's width-4 value convolution. The conv then builds n-gram features of the memory, which X-GRAM's ablation credits heavily (Table 4: "w/o X-gram Extraction" PPL 17.702 → 18.420, average 49.68 → 47.80).
- The tested form is 12 slots per row on the existing 3 attention layers. The d12 sweep varied slots at fixed layers.

### Cost

- **GPU memory:** +2.4 GB (fp32 parameters, gradients and Adam moments for 151M).
- **Wall-clock:** under 1%.
- **Engineering:** small. Slot count and kNN map only. Bags already work.

### Overlaps

- Row 1.
- 01-moe's finer experts compete for the same GPU memory.

### What keeps it below high

- **Groups:** one group for MoME scaling itself. The other groups' evidence is the general token-memory law.
- **Benchmarks are thin:** the CORE gain from 151M to 302M is about 1σ, and CORE flattens past 302M.

## Row 3: Memory Grafting (new, 1.15×, low)

### Method

- Take the top 1M most frequent 2-, 3- and 4-grams in our tokenizer.
- Run a donor model offline on each n-gram's text. Store the last-token hidden state from an early (~10% depth) and a mid (~60% depth) layer as frozen tables.
- In training, use the longest exact match at the recipient layers through a learned projection and a gate. A hashed Engram table is the fallback for misses.

### Verbatim (2605.20948; trainable parameters held equal, MoE experts reduced to pay for projections; same tokens)

| Setting | MoE | Engram | Memory Grafting |
|---|---|---|---|
| 0.92B / 0.29B active, 12 × 768, 50B tokens (Table 2) | 45.62 | 45.03 | 46.98 (Qwen3.5-35B-A3B) |
| Same, one grafted layer (Table 5) | 45.37 | 44.54 | 46.58 |
| 2.8B / 0.55B active, 24 × 1024, 100B tokens (Table 1) | 51.95 | 52.43 | 53.86 |

- The donor matters: DeepSeek-V2-Lite gave 46.42, GLM-4.7-Flash 45.83.
- "reaching 0.92× training throughput".
- "extracting a 3M n-gram memory from Qwen3.5-35B-A3B requires only about 3 A100 GPU-hours".
- Memory: 3,000,000 entries × 2048 dims in bf16, "≈ 12 GB" per layer, two layers.

### Normalization

- The paper's own scale step (MoE 45.62 → 51.95, ≈3.8× compute) gives ≈3.3–3.6 points per doubling.
- The grafted memory's own share is Memory Grafting minus Engram: +1.95 / +2.04 / +1.43, or +0.80 / +0.77 / +1.31 without BoolQ, which swings 9 points between the baselines.
- That is 0.22–0.6 doublings, 1.16–1.5× gross. The ~0.92–0.97× throughput then applies.
- Taking the lower, BoolQ-free half: **1.15×.**
- Treating this increment as additive to MoME, since MoME plays the "trainable token memory" role, is an inference.

### Mechanism

- A strong model's contextual representations of frequent n-grams arrive as an O(1) lookup: teacher knowledge without logit distillation over the corpus.
- CKA shows the recipient aligning with deeper donor layers earlier (§4.3.2).
- The paper's recipient (768 × 12 MoE) is our geometry.

### Cost

- **Host memory:** 24 GB of frozen tables live in pinned host RAM. The box is PCIe 5.0 x16 (results/2026-10-01_1538 gpu.csv).
  - Indices are deterministic, so the loader computes matches and prefetches.
  - Traffic is about 2.1 GB/step at 2048 dims, or 0.5 GB with an offline PCA to 512 dims. Either way it is small next to a ~2 s step.
- **Compute:** two d_donor → 768 projections per grafted layer. That is about +7% FLOPs at 2048 dims, or ~+2% at 512.
- **Offline:** donor states can be computed with only the donor's first ~25 layers, which fit on the 5090 in FP8.
- **Engineering:** medium. A matcher in the loader, the host-table pipeline, and bag handling (mean over the bag, as for MoME).

### Overlaps

- It contains Row 1 as its fallback, and stacks on it.
- It overlaps 10-distill: both deliver teacher signal.

### What keeps it below high

- One group, unreplicated, with no follow-ups on arXiv.
- Not tested beside a token-value memory, with GDN, or with superposition.
- Benchmarks moved at two scales, but single-seed, with BoolQ noise.

## Screened out, no row

- **Product-key memory layers.** Memory Layers at Scale (2412.09764) and UltraMemV2 (2508.18756), which reports "performance parity with 8-expert MoE models". No gain is shown over a fine-grained MoE like ours, and the kernels are heavy.
- **STEM (2601.10639).** MoME beat it at 125M, 350M and 0.6B in the MoME paper's independent test (Table 3: CORE 0.1483 / 0.2179 / 0.2556 against 0.1686 / 0.2286 / 0.2737), at 1.00–1.09× wall time.
- **MoVE, JTok and PLE.** MoVE and JTok lose to MoME on CORE (MoME Table 16). LongCat: "PLE underperforms relative to N-gram Embedding" (§5.3).
- **SCONE (2502.01637).** Needs extra training FLOPs for its f-gram model.
- **L³ (2601.21461).** "We leave the problem of using both MoEs and L3 in the same model for future work".
- **TN-gram (2606.08347).** A 1,024-token vocabulary, Parameter-Golf scale.
- **Lngram, TF-Engram and NGM.** Latent-space memory or post-hoc modules, not pretraining levers.
- **Out of lane:** SimReg (2605.08809) is an auxiliary loss claiming 30% faster convergence. It's 09-objectives' if unclaimed.

Unverified: the GDN-before-conv placement in Row 2, and the additivity assumptions in Rows 1 and 3.
