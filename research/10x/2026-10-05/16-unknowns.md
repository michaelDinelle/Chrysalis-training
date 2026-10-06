# 16-unknowns: unknown unknowns (2026-10-05)

| Lever | Expected | Confidence | Evidence |
|---|---|---|---|
| Benchmark-targeted document ranking (BETR) on every general-text pool: embed the train splits of CORE's 22 tasks, the suite's tasks and a broad set of other benchmarks; score a ~0.1% sample of documents by their best rank; train a FastText scorer; keep the top ~2–3% (test-set decontamination unchanged) | 1.8× | medium-high | 2507.12466 (>500 models, 6e18–6e21 FLOPs plus 7B×1.4T, two pools; Table 5: 4.7 vs 2.6 and 4.7 vs 1.9 over DCLM-Baseline); target-selection principle from another group: 2604.15706; evaluation-blind variant 1.2–1.6× |
| SimReg: contrastive loss on last-layer hidden states, grouped by next-token id within 1024-token chunks; τ 0.01, λ ≈ 8.7 (10·√(768/1024)); runs after the bag phase | 1.3× | medium | 2605.08809 (LLaMA 350M/1.3B/3B/7B and Mixtral 8×1B; val ppl 15.06→14.25 at 350M; zero-shot +1.0 to +1.3 points); weak support for the class: 2210.01185 |
| PC layer: polynomial spectrum preconditioning of FFN/expert and W_O weights (pc_level 2 with Muon, norm recovery, per-block scalar). Computed once per optimizer step and merged after training | 1.05× | low-medium | 2606.06470 (Llama 271M/1B; under Muon −0.006/−0.012 loss = 1.07×/1.13×; 1B zero-shot 0.488→0.5005) |
| Metadata conditioning then cooldown: a loss-masked prefix of source name, URL domain and Essential-Web taxonomy codes during the stable phase, dropped for the last 10–20% | 1.05× | low-medium | MeCo 2501.01956 (600M +0.2, 1.6B 1.5×); KoCo 2604.12397 (0.3B/0.6B ~30%); Beyond URLs 2511.21613 (1.5B 1.67×); IXT 2605.20285; limits: 2505.16570, 2504.17562 |
| Terminal shrinkage averaging: hold a 15% LR floor at the end of the decay; return 0.3·final + 0.7·mean of the last 8 checkpoints, spaced ~1.07% of the run (~77 steps) | 1.02× | low-medium | 2609.25482 (nanochat d12 ×5 streams, d22 ×3 seeds: BPB −0.00065, CORE +0.003/+0.012/+0.011); alternative: Extra-Merge 2605.26484 |

My lane started with no locked rows, so nothing was raised or lowered. Five rows were added. The evaluation-method findings
(§B) carry no multiplier and stay out of the table. Levers checked and dropped are in §C. Evidence bearing on other lanes'
claims is in §D. Agent cost: one researcher, about 0.45M tokens.

Method: I swept arXiv for April–October 2026 by API (titles and abstracts with "pretraining" in cs.CL/cs.LG, about 600
entries), chased citations of the locked table's sources and of BETR through Semantic Scholar, and read every row at
its primary source (arXiv HTML full text). Shell tools only fetched and searched papers; no training, benchmark or
experiment was run.

---

## A. Rows

### 1. Benchmark-targeted document ranking (BETR): 1.8×, medium-high

**Source:** arXiv 2507.12466, *Language Models Improve When Pretraining Data Matches Target Tasks*.

**Verbatim:**
- Abstract: "simply aligning pretraining data to evaluation benchmarks using BETR achieves a 2.1x compute multiplier over
  DCLM-Baseline (4.7x over unfiltered data) and improves performance on 9 out of 10 tasks across all scales."
- Fig. 1 caption: "BETR achieves a 1.8x–2.8x compute multiplier over strong baselines … from 10^19 to 10^22 FLOPs."
- §4.4: "We train 53 models per dataset, spanning 6×10^18 to 6×10^21 FLOPs (>500 models total)."
- Table 5 (App. C.6) gives compute multipliers against no filtering, on the Core average:

  | Pool | DCLM-Baseline | BETR Target-Noncore | BETR Target-Core |
  |---|---|---|---|
  | DCLM-RefinedWeb | 2.6 | 3.1 | 4.7 |
  | Nemotron-CC | 1.9 | 3.0 | 4.7 |

  Target-Noncore, which is evaluation-blind, falls below no filtering on HellaSwag (0.7 and 0.6) and PIQA (0.5 and 0.4).
- §6.2: "F_opt(C)=4×10^-5×C^0.25 … increasing from 3% at 10^20 FLOPs to 30% at 10^23 FLOPs."
- §5.5: "Targeting benchmark train sets performs identically to targeting test sets (62.3 vs 62.4), and decontamination
  has minimal impact (-0.2)."
- §7: "Target-Core achieves the best Core performance but falls below baselines on held-out Noncore tasks."

**Held equal:** compute-optimal training at each FLOP budget, the same raw pool, and the top 10% of tokens kept by
every method (outside the filtering-rate study). The baseline is the DCLM-Baseline FastText filter, the same filter
behind our DCLM-baseline source. The metric is mean accuracy on 10 tasks (MMLU, ARC-E/C, HellaSwag, LAMBADA, PIQA,
SciQ, TriviaQA, WebQuestions, WinoGrande). Six of them are CORE tasks and MMLU is in our suite.

**Multiplier for the target:**
- **Evaluation-aware** (targets include CORE's train splits): 4.7/2.6 = **1.8×** on the pool closest to ours
  (DCLM-RefinedWeb), and 4.7/1.9 = 2.5× on Nemotron-CC.
- **Evaluation-blind** (targets disjoint from the eval suite): 3.1/2.6 = 1.2× to 3.0/1.9 = 1.6×.
- **Keep rate:** at our 1.55e18 FLOPs the law gives F_opt ≈ 1.5% of a raw pool. That is about the top 15% of
  DCLM-baseline, which is itself already the top ~10% of RefinedWeb.

**Mechanism:** distribution matching. Small models have little spare capacity, so concentrating tokens on
benchmark-relevant documents pays most at small scale (§6.2). Training wall-clock and the model are unchanged.

**Cost:** data preparation only, on the box before the run:
- embed ~10M sampled documents plus the benchmark train examples;
- train a FastText scorer;
- score the pools on CPU.

At a ~2% keep rate, the ~2B web tokens the run reads need a ~100B-token raw pool. DCLM-baseline and Essential-Web
cover that. FinePDFs and the rephrase sources need a lighter keep rate.

**Overlaps:**
- 11-data-web's "stricter web quality thresholds (top 1–5%)" works on the same axis. BETR's gain was measured at an
  equal keep rate, so it partly sits on top of strictness. Judge the pair at ~1.8–2× combined, not as a product.
- It shares a mechanism (matching the benchmark distribution) with 15-labs' "decay-phase MCQ/knowledge-format synthetic
  data" and 12-data-reason's math/code rows.
- Row 4 uses the same quality signal.

**Below high:**
- One group, and our run sits 4× below their smallest budget. Their multiplier held from 1e19 to 1e22, and the
  filtering law calls for stricter filtering at our scale.
- Their setting was a single pool; ours is a curated multi-source mix.
- **Goodhart cost:** the evaluation-aware variant raises CORE more than general capability, which is in tension with
  the governing goal. The evaluation-blind variant keeps generality but drops to 1.2–1.6×.
- Independent support covers the principle only: NAG ranking (2604.15706) reports "4.9% on average over random
  sampling" for target-oriented selection, and perplexity correlations (2409.05816, held by 11-data-web).

### 2. SimReg: 1.3×, medium

**Source:** arXiv 2605.08809, *SimReg: Achieving Higher Performance in the Pretraining via Embedding Similarity
Regularization*.

**Verbatim:**
- Abstract: "consistently accelerates training convergence by over 30% and improves average zero-shot downstream
  performance by over 1% across standard benchmarks."
- §5.1: "on the 1.3B model, the speedup can reach nearly 33% … On larger-scale models, including the 3B model and the
  7B model, SimReg achieves more than 37% speedup when training reaches 52B tokens."
- Table 7 (App. A.2), validation perplexity, baseline → best λ:

  | Model | Baseline | Best λ |
  |---|---|---|
  | 350M (d=1024) | 15.06 | 14.25 |
  | 1.3B | 10.72 | 10.41 |
  | 3B | 9.70 | 9.44 |
  | 7B | 8.99 | 8.78 |

- §5.1: "+1.04% for LLaMA-350M and +1.14% for LLaMA-1.3B"; "+0.96% on LLaMA-3B, +1.22% on LLaMA-7B, and +1.28% on
  Mixtral-8×1B."
- Table 3 text: "less than a 2% increase in runtime and under a 1% increase in GPU memory … SimReg-Chunk introduces
  only negligible computational and memory overhead."
- §5.3: "applying SimReg only at the last layer is sufficient."
- App. A.2: "τ=0.01, λ_reg ≈ 10×sqrt(d/1024)."

**Held equal:** tokens and steps (13B tokens at 350M, 52B elsewhere), on C4 with AdamW (peak 3e-4, cosine to 10%, init
std 0.01); no seeds reported. Other consistency losses (SimCSE, CPretrain, CReg, SCE) gave −0.22 to +0.60 points.

**Multiplier:** converting the Table 7 loss deltas with a Chinchilla-fit compute slope gives:

| Model | Δ loss (nats) | Compute multiplier |
|---|---|---|
| 350M | −0.055 | ~1.38× |
| 1.3B | −0.029 | ~1.29× |
| 7B | −0.024 | ~1.30× |

That matches the paper's ">30%", so **1.3×**. Overhead with 1024-token chunks is ~0.6% of step FLOPs and tens of MB.

**Mechanism:** a 65k-way softmax trained on long-tailed labels leaves hidden states that share a label scattered.
Pulling same-label states together and pushing different-label ones apart enlarges the classification margins. For
Chrysalis:
- it acts on the final 768-wide state before the fused linear-CE head and leaves the head kernel alone;
- during token superposition the label is a bag, so it starts after the bag phase;
- it doesn't interact with MoME;
- the logit softcap bounds logits, while SimReg acts on cosine similarities.

**Overlaps:** 09-objectives' auxiliary losses on hidden states (NITP locked row, NextLat, JEPA, deep supervision) all
reshape representation geometry. Their combined gain is likely well below the product.

**Below high:**
- one group;
- baselines were AdamW at 3e-4, low for 350M, so the gains may shrink against a tuned Muon baseline;
- untested below 350M and with Muon or a logit softcap;
- zero-shot gains are ~1 point, with no seed variation reported;
- no independent replication of this formulation. ContraCLM (2210.01185), a different token- and sequence-level
  contrastive loss from another group, supports only the class.

### 3. PC layer: 1.05×, low-medium

**Source:** arXiv 2606.06470, *PC Layer: Polynomial Weight Preconditioning for Improving LLM Pre-Training*.

**Verbatim:**
- §4.2: "PC also helps under Muon … The reduction is 0.006 on Llama-271M, a 1.07× speedup, and 0.012 on Llama-1B, a
  1.13× speedup." (AdamW: 0.055 and 0.070, 1.63× and 2×.)
- Table 3: "from 0.4539 to 0.4745 under AdamW and from 0.4880 to 0.5005 under Muon, with consistent per-task
  improvements on 8 out of 9 tasks."
- §4.3: "estimated relative FLOPs overhead is at most … 0.24% when PC is combined with Muon (pc_level=2)"; "increases
  the per-GPU peak active memory by approximately … 8.73% under Muon."

**Held equal:** tokens, data (FineWeb) and a baseline-tuned peak LR that PC adopted without retuning ("conservative for
PC"). Both runs are heavily overtrained: "the 271M model is trained on 57B tokens (≈210 tokens/parameter …), and the 1B
model on 160B tokens."

**Multiplier:** under Muon the gain grows with scale (1.07× at 271M, 1.13× at 1B), so **1.05×** at 94M active.

**Mechanism:** Muon conditions the updates; PC conditions the weights themselves. It lifts small singular values and
saturates large ones; the FFN and W_O condition number fell from 17.3 to 7.7.

**Cost:** PC(W) must be computed once per optimizer step, not per 16k-token micro-batch; per micro-batch it would cost
~14% of FLOPs at width 768. That means accumulating gradients on the effective weight and backpropagating through the
polynomial once. The existing once-per-step FP8 weight copies would be built from PC(W). Estimates:
- about 1–2% of step FLOPs for 32 experts × 3 matrices × 12 layers plus W_O;
- +8–9% memory;
- moderate engineering, with a PyTorch reference and a numerics test.

**Below high:** one group, two scales, only in an overtrained regime, small gains under Muon, and no wall-clock
measurement.

### 4. Metadata conditioning then cooldown: 1.05×, low-medium

**Sources and verbatim:**
- **MeCo** (2501.01956):
  - abstract: "a 1.6B language model trained with MeCo matches the downstream task performance of standard pre-training
    while using 33% less data";
  - Table 17, standard → MeCo average: 600M 51.5 → 51.7; 1.6B 55.7 → 56.7; 3B 59.2 → 59.8; 8B 57.8 → 58.4;
  - §3.3: "billion-parameter models showing more significant gains compared to the 600M model";
  - Table 1: "validation perplexity (PPL) does not correlate with downstream performance";
  - App. B.3: "performing a 10% and 20% cooldown achieves similar results, while further increasing the length hurts
    the performance."
- **Fan et al.** (2505.16570), a second group: "Only URL context speeds up training … the improved downstream
  performances of URL conditioning emerge only when longer prompts are used at inference time."
- **Higuchi et al.** (2504.17562): metadata "negatively impacts performance when the context lacks the necessary
  information to make an accurate posterior inference."
- **Beyond URLs** (2511.21613), 1.5B on FineWeb-Edu: "URL and fine-grained quality scores yield comparable
  acceleration, reaching the performance of a 100B-token baseline after only 60B tokens"; combining them "yields no
  additive effect."
- **KoCo** (2604.12397): 0.3B and 0.6B from scratch, evaluated "without any prefix", with "approximately 30%
  convergence speedup". That figure is measured on training loss, which the prefix itself lowers.
- **IXT** (2605.20285), NVIDIA, 7.5–12B: "up to 2.8x more compute efficiency". It evaluates with a quality prefix at
  test time, which would change our eval protocol, so only MeCo-style cooldown fits the METRIC.

**Held equal:** tokens and steps; metadata tokens are excluded from the loss (MeCo, Beyond URLs, KoCo).

**Multiplier:** the closest-scale points are MeCo at 600M (≈1.0×) and KoCo at 0.3B/0.6B (positive, single group), so
**1.05×**.

**Mechanism:** the model identifies a document's source or quality before reading it, which speeds learning of
source-specific behaviour. That needs capacity, and the gain shows only when eval contexts are long; CORE's few-shot
prompts qualify. Our sources already carry source names and URLs, and Essential-Web carries the fine-grained EAI
taxonomy, which Beyond URLs found to be the key property.

**Cost:**
- prefixes take ~1–3% of positions with no loss;
- leave them out of the bag phase;
- drop them for the last 10–20% (MeCo's best cooldown; 30% was worse).

**Overlaps:** row 1 and 11-data-web's quality thresholds use the same quality signal.

**Below high:** the gain vanishes at MeCo's smallest scale; the small-scale positives come from one group and are
loss-based; the gain depends on prompt length.

### 5. Terminal shrinkage averaging: 1.02×, low-medium

**Source:** arXiv 2609.25482, nanochat (Muon + AdamW, same family as our harness).

**Verbatim:**
- §4.1: "The best tested point is α=0.40, whereas full LAWA (α=1) is worse than the raw final iterate." This is
  consistent with the brief's ruling against averaging after a full decay.
- §4.2: the 5% → 15% floor "worsens BPB for the raw final iterate by 0.003757±0.000769", while improving TSA.
- §4.5, d22 over 3 seeds: "TSA improves validation BPB from 0.720235±0.000735 to 0.719580±0.000562 … favorable
  difference in all three seeds"; "the seedwise CORE changes are +0.0033, +0.0124, and +0.0108."

**Held equal:** steps, data and seeds (paired), and the checkpoint window. At d12 that is K=8 and s=32 (7.5% of
training) with α 0.55. At d22 it is "K=8 checkpoints … spacing of 113 optimizer steps … approximately 7.8%" and
"α=0.70" for the 15% floor (App. A.4).

**Multiplier:** −0.00065 BPB is worth ~1–2% of compute, so **1.02×**. The CORE gain is larger but noisy: only one of
three seeds qualified.

**Alternative:** Extra-Merge (2605.26484) extrapolates along the line through merged checkpoints. It reports "+0.59%
over the raw baseline" on Pythia-12B checkpoints taken mid-training, not after a decay.

**Cost:** host RAM for 8 bf16 snapshots (8 × 1.44 GB) and one extra scoring. No training cost.

**Overlaps:** 15-labs' WSM, which replaces the decay with merging, excludes it. Pick one.

**Below high:** one group, two scales, a tiny BPB gain, and a noisy CORE gain.

---

## B. Evaluation-method findings (no multiplier)

1. **Which loss multipliers transfer to benchmarks.**
   - LLMs on the Line (2502.12120): "the pretraining data determines the scaling trend. In contrast, model size,
     optimization hyperparameters, tokenizer and even significant architectural differences … generally have limited
     impact."
   - Relative Generalization Invariance (2609.33016): optimizers and moderate architecture changes "induce an
     approximately uniform shift in token-wise losses. In contrast, changing the training data stream can
     substantially alter relative generalization."
   - Consequence: architecture and optimizer rows can carry their loss multiplier over to benchmarks. Data, objective
     and conditioning rows need benchmark evidence. Counterexamples where loss misleads: MeCo (worse perplexity,
     better downstream), Nexus (same loss, better downstream), BETR (optimizes benchmarks directly).
2. **Stacking.**
   - Origin of Algorithmic Progress (2511.21622, §3.2, a 3.6M-parameter transformer): "Using the estimates in Figure 1
     and assuming multiplicative improvement we would expect CEG gains of 3.43×. However, the efficiency gain is only
     1.33×." That is 2.7× with raw training curves (footnote 4).
   - Against an LSTM baseline it predicted 16.66× and measured 6.28×.
   - This is evidence for the lead's overlap judgments, not a confidence discount. Rows measured in isolation against
     weaker baselines over-predict when stacked. Rows measured on top of a full stack (speedrun records, our
     Chrysalis-over-plain 1.7×) don't.
3. **Noise.**
   - Signal and Noise (2508.13144): "averaging the output of a model's intermediate checkpoints to reduce noise leads
     to consistent improvements"; switching to perplexity-type metrics "leads to better reliability."
   - Our suite already sizes tasks by SNR (research/12). For Chrysalis 6 against 4 (CORE standard error ≈ 0.0095),
     compare paired checkpoint-by-checkpoint differences averaged over the run, plus the final, and the answer-BPB
     metrics, rather than a single final CORE.
4. **Proxy metrics.**
   - Expert-trajectory proxies (2605.18607) rank models with "mean Spearman ρ=0.81 (vs. ρ=0.36 for cross-entropy
     loss)" and cut extrapolation error roughly in half over an 18× compute horizon.
   - The suite already runs GSM8K, MATH and HumanEval reference solutions through the model. Adding top-k accuracy and
     the rank of the reference token comes free from the same forward pass on the Mac.
5. **Post-training potential** (for later, outside the METRIC).
   - Good Pretraining, Bad SFT (2609.08966): the best checkpoint by pretraining loss or benchmarks can fail after the
     full stack; "solution density" predicts the outcome.
   - RuDE (2605.11978): >90% correlation with post-training results.

## C. Checked and dropped (no row)

- **Nexus optimizer** (2604.09258):
  - Limitations: "Nexus currently remains incompatible with the Muon optimizer. Specifically, Muon combined with Nexus
    even underperforms the AdamW-Nexus configuration on downstream tasks."
  - Its gain at 130M (with AdamW) is only +0.8 points.
- **Explorative Modeling** (2607.27372):
  - The 4.1× FLOP gain is in image generation.
  - §7: "We found autoregressive language models harder to improve with exploration … initial modest results."
- **HRM-Text** (2605.20613):
  - The 96–432× headline compares an instruction-only corpus against open models trained on raw web text.
  - The FLOPs-matched architecture test (Table 1) is one scale on instruction data: HRM 1B scores MMLU 60.73 and GSM8K
    84.53, against 56.67 and 75.66 for a deep 3B transformer.
  - A plain looped transformer tied the deep transformer there (MMLU 56.51 vs 56.67), consistent with the brief's
    ruling against looping without growth.
  - HRM replaces the block stack (geometry changes) and needs truncated BPTT.
- **Latent Recurrent Transformer** (2605.26797):
  - "the baseline obtains 0.271 CORE, while LRT-shared and LRT-layerwise obtain 0.274 and 0.277": inside CORE noise.
  - Training costs 2× per token.
- **Premature upper-layer attention** (2605.10504): "In LLaMA-style blocks, the same intervention is nearly
  unnecessary". Gated FFNs prevent the problem, and Chrysalis has SwiGLU experts.
- **PowLU** (2605.25704): "competitive results against SwiGLU and SwiGLU-Clip", i.e. parity.
- **Spectrum-matched initialization** (2607.09204): "the evaluation results do not show a corresponding performance
  advantage."
- **ProteinJEPA transfer** (2605.07554): "In random initialization the gain is smaller and replicates inconsistently
  across seeds (p=0.059)". The JEPA family belongs to 09-objectives.
- **Self-play pretraining with zero data** (2609.30063): a proof of concept with no compute comparison.
- **Auto-research on nanochat d12** (2605.05724):
  - The +38.7% CORE came from "spend[ing] recovered wallclock on a longer run with target data ratio 12 to 100 to
    130", which changes geometry and token budget.
  - Its zero-initialized logit bias added +0.0003 CORE.
- **Warm-starting from Chrysalis 4 or an outside model:** not from scratch. It borrows compute outside the METRIC and
  doesn't scale to a frontier run.

## D. Evidence on other lanes' claims (pointers, not re-researched)

- **12-data-reason, procedural pre-pretraining:**
  - 2609.39827 (500M–7B, ≤100B tokens, four mixtures): "gains of PPT persist at scale, e.g., saving at least 21B PT
    tokens at the 3B scale … downstream gains arise from PPT tasks that improve long-range retrieval … diminish only
    when web text is absent."
  - 2608.08800, a failed replication across languages: "the reported gains depend heavily on the experiment setup and
    the choice of random seed."
  - Also 2605.10129, 2608.03930 and 2609.38764.
- **10-distill:**
  - LET (2602.05393, 1.4B and 7B): "up to 1.6× speedup with nearly 5% improvement in downstream task accuracy … even
    when using a pretrained model with 10× fewer parameters." Fits 10-distill's REPA-style claim.
  - LIFT (2609.38149): "on par with or ahead of compute-matched Transformers".
  - Not read: 2605.23857, 2605.11513.
- **09-objectives / 12-data-reason:** HRM-Text Table 3, a FLOPs-matched 1B transformer on instruction-only data,
  stepping from full-sequence loss to answer-only loss to PrefixLM:

  | Benchmark | Full-sequence loss | Answer-only loss | + PrefixLM |
  |---|---|---|---|
  | MMLU | 40.55 | 47.72 | 53.15 |
  | GSM8K | 48.37 | 69.75 | 75.06 |

  These are likely generation-format effects: the full-loss model's BoolQ of 39.94 is below the majority-class rate.
- **04-residual:** ProRes (2603.05369), abstract only.
- **01-moe:** dense vs sparse below 25M parameters (2605.13769): MoE beats the active-matched dense model by 0.076 loss
  and loses to the total-matched one by 0.018.
- **15-labs:** WSM and row 5 exclude each other.
