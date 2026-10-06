# 11-data-web: web corpora, filtering, synthetic rephrasing, packing (2026-10-05)

| Lever | Expected | Confidence | Evidence |
|---|---|---|---|
| Best-fit packing: every row starts at a document start (BOS), documents split only when longer than the row, rows drawn once without replacement | 1.05× | medium-high | 2404.10830 App. C.3 Table 10 (13B, masked baseline); 2405.13226 Table 5 (1B, masked baseline); modded-nanogpt record #26; nanochat LOG 2026-01-13; Olmo 3 2512.13961 (long context); mixed in continual pretraining 2505.22018 |
| ClimbMix as the stable-phase web base, in place of DCLM-baseline + our Essential-Web HQ filter (~45% of tokens) | 1.15× | medium | nanochat LOG 2026-03-04 and LEADERBOARD Run 4 (CORE, 2 h 46 → 2 h 01); CLIMB 2504.13161 Fig. 1 (1B, 32–400B tokens); nanochat discussion #469 (DCLM no better than FineWeb-Edu on CORE, D12/D14) |
| Synthetic slice by format: replace the Ultra-FineWeb-L3 multi-style rewrites (10%) with FinePhrase math + table; total synthetic share unchanged | 1.05× | medium | 2604.13977 Tables 3–4 and its released per-checkpoint results; REWIRE 2506.04689 Table 1 (CORE at 1B and 3B) |

All multipliers are on CORE plus the pretraining eval suite per wall-clock at Chrysalis 4's geometry. None of the three
changes training FLOPs, memory or step time; all are data-side.

---

## 1. Best-fit packing (locked row, lowered from 1.1× to 1.05×, confidence medium → medium-high)

**What the target does today.** `chrysalis/data.py` draws each row as a window at a uniformly random offset into a
source shard (`i = self.rng.integers(0, len(s) - width)`). Document masking is on (segments split at `<|bos|>` and at
row starts), so nothing attends across documents, but every row's first segment is the tail of a document with no BOS
and no prefix, and its last document is cut. Every CORE prompt starts with BOS (`eval/core.py`: "tokenizer adds
<|bos|>").

Side effect of the same sampler: offsets are drawn with replacement, so reads are Poisson. At Chrysalis 4's 0.64–0.67
expected reads per token (research/11), 1 − e^−0.65 ≈ 48% of each pool is read at least once and ≈26% of the tokens
trained on are second or later reads, so "no source is read more than once" holds only in expectation. By the
data-constrained law (2305.16264) a 2–3× repeat of a quarter of the stream is worth ≈1% of tokens; rows drawn once from
a permutation make once-only reading exact for free.

**Primary source: Ding et al. (AWS, ICML 2024), arXiv 2404.10830.**
- Setup (§4, Table 3): LLaMA architecture, 13B on RefinedWeb at 2k and 8k context for 500B tokens; 7B on the Stack at
  2k for 300B tokens. Compute is equal: packing adds "no more than 0.01% additional training sequences" (§3.1, Table 2:
  +0.0024% / +0.00063% / +0.0028%).
- The headline ("relatively +4.7% on reading comprehension; +16.8% in context following; and +9.2% on program
  synthesis", abstract) does not apply to us. App. C.1: "we follow the standard practice to allow attention to cross
  document boundaries when using concatenation ..., but mask that out when using Best-fit Packing". The headline mixes
  the masking effect, which we already have, into the packing effect.
- The comparison that matches our target is App. C.3 Table 10 (13B, 2k, 500B tokens), which adds concatenation with the
  document mask:

  | | PPL | RDC | NLI | CTX | SUM (ROUGE-2) | CMS |
  |---|---|---|---|---|---|---|
  | Concat, no mask | 9.64 | 46.71% | 49.26% | 40.60% | 12.16 | 64.38% |
  | Concat + mask | 9.53 | 47.92% | 50.35% | 42.41% | 11.79 | 64.77% |
  | Pack + mask | 9.53 | 48.92% | 52.31% | 46.30% | 13.14 | 64.84% |

  "We find that though perplexity gain can be attributed to the attention mask, Best-fit Packing is critical for
  achieving optimal performance in downstream tasks." Against a masked baseline: loss unchanged, commonsense unchanged,
  reading comprehension +1.0, NLI +2.0, context following +3.9.

**Independent replications.**
- **Apple, Dataset Decomposition (arXiv 2405.13226, §3.6 Table 5).** OpenLM-1B, RefinedWeb, 8k context, 103B tokens,
  "All models are trained with the same hyperparameters". Their "regular" evaluations are 14 of CORE's 22 tasks (§3:
  CSR = PIQA, COPA, OpenBookQA; LU = LAMBADA, HellaSwag, Winograd, WinoGrande; RC = SQuAD, BoolQ, CoQA; WK = Jeopardy,
  ARC-E, ARC-C, WikiDataQA).

  | | CSR | LU | RC | WK | Avg | Long-context avg |
  |---|---|---|---|---|---|---|
  | Baseline-8k + DM | 60.2 | 64.1 | 42.8 | 41.8 | 52.4 | 27.1 |
  | Pack-8k + DM [Ding] | 60.3 | 64.0 | 44.6 | 41.8 | 52.7 | 27.7 |

  Seed noise is "∼0.3 for regular benchmarks" (§3.2), so the +0.3 average is ≈1σ; the RC +1.8 is the signal. Packing
  raises average context per token from 930 to 1,064 on RefinedWeb ("1,344 for ... [DD] compared to 930 for the
  baseline ... and 1,064 when packing [17] is applied").
- **modded-nanogpt record #26** (2025-07-12, 124M on FineWeb, document-masked attention already in place;
  records/track_1_short/2025-07-12_BosAlign/README.md): "Updated distributed_data_generator() to align to bos token for
  training data", together with "Reduced number of iterations from 1770 to 1750, increased cooldown frac from 0.4 to
  0.45, and decreased minimum lr schedule factor from 0.1 to 0.05". At most 1.1% fewer steps for alignment and schedule
  combined, on loss.
- **nanochat** (dev/LOG.md, 2026-01-13): BOS-aligned BestFit-Crop became the default with no CORE delta reported: "The
  BOS-aligned dataloader already provides the key benefit (every row starts with proper context)". Adding varlen
  document masking on top: val_bpb 0.85427 → 0.85407, "almost noise".
- **Olmo 3** (arXiv 2512.13961, long-context extension only): "Compared to the naive concatenate-then-split approach,
  best-fit packing yields substantially improved performance on long-context benchmarks." Olmo 3 keeps
  concatenate-then-split for pretraining and midtraining.
- **Mixed result:** Seamless Packing (arXiv 2505.22018; continual pretraining of GPT-2-large, Llama-3.2-1B and
  Qwen2.5-1.5B on domain corpora, scored after fine-tuning): "For every model, BFD baseline method under-performs
  traditional method of concatenation and truncation in 2 to 4 tasks".
- **Supporting, confounded:** a 3.8B nanochat-style model on ClimbMix went from CORE 0.338 to 0.384 when context went
  from 1,024 to 2,048, and "Squad and boolq alone are 83% of the gain" (hugovergnes.github.io/little-lm-3-8b; token
  counts differ, 57.3B vs 65.3B). CORE's reading tasks reward context available in training.

**Normalized to the METRIC.** With the mask already on, both controlled studies agree: loss unchanged; commonsense,
world knowledge and language understanding unchanged; reading comprehension +1.0 points (13B, 8 tasks) to +1.8 (1B,
SQuAD/BoolQ/CoQA). CORE has 3 reading tasks of 22, so ΔCORE ≈ +0.0014 to +0.0025. CORE rises ≈0.04 per compute doubling
near our scale (GPT-2/GPT-3 families, research/10) and less per token doubling at a fixed model (≈0.025), which puts the
lever at 1.03–1.07×; 1.05× is the centre. HumanEval bits per byte should also gain (Table 9: undefined-name
hallucinations 5.10% → 2.41% on HumanEval), but that table is against unmasked concatenation.

**Mechanism for the target.** Tokens in an orphan suffix are trained without their grounding context (2404.10830 §2.1:
the loss penalty decays with distance from the cut), and the row's start never matches inference, where BOS is always
present. Our full attention has an explicit softmax sink, so the BOS-as-sink motive behind the modded-nanogpt change
matters less here; what remains is context. Token superposition rows carry 8 × 4,097 tokens of text, so fragments are a
small share there; the gain lands in the 80% of steps with 4,097-token rows.

**Cost.** No training compute or memory. Engineering on the loader and prep:
- Per shard: document offsets from the BOS delimiters (already in the shards); documents longer than 4,097 tokens split
  into 4,097-token chunks.
- Best-Fit-Decreasing over chunk lengths with the segment tree from 2404.10830 (O(N log L); Table 1 reports 10,816 s
  single-threaded for 1B documents, and our pools are ~10M documents). Padding ≤0.003% (Table 2), with targets set to
  −1 as the bag code already does.
- Rows served from a seeded permutation, so exact resume is a position in it. The bag phase packs into 32,776-token rows.
- The simpler alternative is nanochat's online BestFit-Crop (no prep, no padding), which discarded 34.6% of FineWeb-Edu
  tokens at T = 2,048 and so needs proportionally bigger pools.
- Tests: every row starts with BOS; no document is split unless longer than the row; resume is exact; per-source reads
  are ≤1.

**Overlaps.** Document masking (already in) is the other half of Ding's headline. 08-schedules claimed Dataset
Decomposition's length curriculum for the context-ramp row; only DD's Pack-vs-mask row is used here.

**Below high because** the benchmark movement on CORE-type tasks is small and confined to reading comprehension (Apple's
+0.3 average is ≈1σ), nothing below 1B is measured on benchmarks against a masked baseline, and the one other
independent test (continual pretraining) is mixed.

---

## 2. ClimbMix as the stable-phase web base (new)

**Primary source: CLIMB (NVIDIA), arXiv 2504.13161.** ClimbLab clusters Nemotron-CC plus smollm-corpus into 20
clusters; ClimbMix is 400B tokens drawn with mixture weights found by proxy-model search. Search objective (§4 setup):
"We optimize using PIQA, ARC_E, and HellaSwag validation data, then evaluate on test sets." Fig. 1 ("Pre-training a 1B
model on Nemotron-ClimbMix shows better scaling than training on other datasets. We measure the average performance on
12 downstream benchmarks."), equal model, tokens and hyperparameters:

| Tokens (B) | 32 | 80 | 160 | 240 | 320 | 400 |
|---|---|---|---|---|---|---|
| ClimbMix (labelled) | 46.36 | 48.28 | 50.67 | 51.35 | 51.97 | 52.43 |
| Nemotron-CC-HQ (read off plot) | ≈45.2 | ≈47.1 | ≈49.6 | ≈50.4 | ≈50.8 | ≈51.0 |
| DCLM-baseline (read off plot) | ≈44.6 | ≈46.7 | ≈48.9 | ≈49.6 | ≈50.0 | ≈50.2 |
| FineWeb-Edu (read off plot) | ≈44.5 | ≈46.8 | ≈48.3 | ≈48.8 | ≈49.2 | ≈49.4 |

ClimbMix at 32B tokens matches DCLM at ≈70B (≈2.2×); at 80B it matches DCLM at ≈140B (≈1.75×); at 160B it already beats
DCLM at 400B. The same group built ClimbMix and ran this comparison.

**Independent replication on our metric: nanochat** (dev/LOG.md, 2026-03-04): "This is by far the single biggest
improvement to nanochat's GPT-2 speedrun time, bringing it down from **2 hours 46 minutes to 2 hours 1 minute** — a 27%
reduction." The target is equal CORE (GPT-2's 0.2565; 7 runs averaged 0.25714 with max − min 0.01646, LEADERBOARD Run 4),
on equal hardware, with depth re-tuned (d26 → d24). That is 1.37× on wall-clock, the METRIC's unit. "This is the sixth
attempt at beating FineWeb-EDU on CORE score — the previous five all failed"; LEADERBOARD: "tried to swap the dataset
many times, each time with a negative result (FineWeb, DCLM, Olmo)". At small scale (nanochat discussion #469, D12 and
D14), DCLM-baseline against FineWeb-Edu: "No gains in CORE on small models, better perfomance on lambada_openai, but worse
performance on ARC benchmarks and maybe also on some others."

**Normalized to the METRIC.** On CORE, ClimbMix ≈ 1.37× FineWeb-Edu, and FineWeb-Edu ≥ DCLM (nanochat, #469). Our web
share is 45%: DCLM 20%, plus 25% from our own Essential-Web taxonomy filter. That filter has no published
general-benchmark test; Essential-Web's own paper used DCLM-baseline as its general base. Applying 1.37× to that 45% while
the synthetic, PDF, math and code 55% stays fixed gives ≈1.15×. This is an estimate: mixtures are not additive (in HF's
runs below, FineWeb-Edu-HQ + DCLM beat both alone).

**Mechanism for the target.** Domain and format targeting toward CORE's commonsense tasks. Nanochat discussion #696
(50K-row samples) finds ClimbMix overrepresents "Q&A Forum (+7.0pp), Comment Section (+5.0), FAQ (+4.4), Tutorial
(+4.3)" and "Home & Hobbies (+8.2pp)", while FineWeb overrepresents "Knowledge Article (+10.0pp), Nonfiction Writing
(+9.0)". WebOrganizer (arXiv 2502.10341, Table 1, DCLM 1b-1x, 29B tokens) shows the same lever on DCLM-fastText data:
average 55.1 → 56.1, with HellaSwag +4.1, PIQA +3.8, ARC-E +2.0 and ARC-C +2.4, but WinoGrande −1.2 and OBQA −1.0.
ClimbMix is already well curated: re-filtering it with the DCLM classifier lowers CORE at d12, d16, d20 and d24 (AutoData
arXiv 2609.19754, Table 1: 0.1403 → 0.1362, 0.2053 → 0.2006, 0.2364 → 0.2245, 0.2609 → 0.2470); "Human-designed
curation pipelines struggle on a well-curated pool."

**Caveat on validity.** CORE's HellaSwag (10,042 items) and PIQA (1,838 items) are those datasets' public validation
splits (counted in data/eval_bundle), the same splits CLIMB used as its search objective. A 20-weight cluster mixture
cannot memorize items, and 13-gram decontamination still applies. Even so, part of ClimbMix's CORE gain on those two
tasks is selection on CORE's own items, and may carry less to capability outside CORE. That is a tension with the
governing goal of general intelligence.

**Cost.** Data prep only:
- ~2B tokens of ClimbMix: karpathy/climbmix-400b-shuffle is text; NVIDIA's release is GPT-2 token IDs with a
  detokenizer.
- Our tokenizer, then 13-gram CORE decontamination, then one `SOURCES` entry.
- Its CC BY-NC license was the only blocker (research/07), and that is now lifted.

**Overlaps.** Partly with row 3: both shift the format mix toward Q&A, FAQ and tutorials, which helps reading and
knowledge. ClimbMix's home and hobby topic skew targets HellaSwag and PIQA, where structured synthetic data is weakest,
so the two are partly complementary; expect less than the product together. ClimbMix contains code and math clusters;
12-data-reason's code and math shares stay as they are. 16-unknowns' benchmark-targeted selection claim (BETR) is the same
family.

**Below high because** there is no head-to-head against a mix like ours (30% structured synthetic plus PDFs), the CORE
replication is one group at one scale (d24), and of the benchmark-targeting caveat.

---

## 3. Synthetic slice by format (new)

**Today.** Synthetic data is 30% of the mix:
- FinePhrase 10%, all four formats;
- Ultra-FineWeb-L3 Q&A 10%;
- Ultra-FineWeb-L3 multi-style 10%.

The multi-style card describes the last one as rewriting "single-source web content into multiple expression styles
(encyclopedia, textbook, blog, abstract, etc.) while summarizing and reorganizing core knowledge points". That is
restyling, not question, problem or table formats.

**FinePhrase study (HF), arXiv 2604.13977.** Setup: 1.2B Qwen2 architecture; 21B tokens (10k steps); 50/50 with
FineWeb-Edu-HQ (FWHQ); a 12-benchmark macro average that includes ARC-E, SQuAD v2, OBQA, CSQA, WinoGrande, PIQA,
HellaSwag, MMLU-Redux and GSM8K.
- **Restyling prompts (Table 3):** DCLM alone 13.77; Distill 13.17; Wikipedia 13.14; Knowledge List 13.11; Extract
  Knowledge 11.81; Summarize 13.01. In the paper's words, "most rephrasing methodologies provide negligible utility
  beyond curated web text".
- **Structured formats (Table 4):** math 15.31, table 14.83, faq 14.45, tutorial 14.30.
- **Noise:** seed standard deviation is ±0.16–0.49 (App. E.2, Table 21), so the 1.7–2.2-point gap from Wikipedia-style
  to math or table is 4–13σ.
- **The seven tasks that are also in CORE.** I read these from their released per-checkpoint CSV (step 10,000, 50/50
  with FWHQ, same Gemma-3-1B generator):

  | | Wikipedia-style | Table | Math |
  |---|---|---|---|
  | Seven CORE-overlap tasks (ARC-E, HellaSwag, OBQA, PIQA, SQuAD v2, WinoGrande, CSQA) | 0.121 | 0.134 | 0.140 |
  | Same six without SQuAD | 0.070 | 0.077 | 0.074 |
  | MMLU-Redux | 0.135 | 0.147 | 0.144 |
  | GSM8K | 0.104 | 0.112 | 0.124 |

**REWIRE (Meta), arXiv 2506.04689, Table 1, CORE on the DCLM benchmark.**

| | CORE, 1B-1x | CORE, 3B-1x |
|---|---|---|
| Raw text only | 0.289 | 0.362 |
| Raw + Nemotron-CC MQ Wikipedia rephrasing | 0.285 | 0.360 |
| Raw + Nemotron HQ extracted knowledge | 0.295 | 0.364 |
| Raw + ReWire | 0.299 | 0.364 (0.375 at 60/40) |

Wikipedia-style restyling was the only synthetic variant at or below raw-only at both scales. That is a second group,
measured on CORE itself.

**Normalized to the METRIC.**
- At a 50% share, moving from restyling to structured formats adds 0.013–0.019 on the CORE-overlap tasks at 1.2B.
- Our swap is a 10% slice next to 20% of other structured synthetic, so returns diminish: in HF's ratio sweep the same
  seven tasks gain only 0.006 from 20% to 30% synthetic.
- I expect ≈+0.003 CORE, which is 1.05–1.07× at CORE's slope, plus MMLU and GSM8K bits per byte in the eval suite.
  Expected 1.05×.

**Mechanism.** Restyling restates content in another register. Problem → solution, table → Q&A and FAQ formats add
explicit question-and-answer structure, which reading (SQuAD, CoQA), knowledge (ARC) and math tasks use. Structured
synthetic data is slightly worse than DCLM on HellaSwag and PIQA (FinePhrase §5.1), so the real-web share (DCLM or
ClimbMix) stays.

**Cost.** Data prep only: FinePhrase's math and table configs (`finephrase_table` is already a source; add
`finephrase_math`), decontaminated as usual.

**Overlaps.**
- The decay already uses FinePhrase faq, table and tutorial (12-data-reason's decay row).
- Partly with row 2 (formats).
- MoME's largest per-source gain was on templated synthetic code (research/11), so templated formats may suit the memory.
  That is speculative.

**Below high because** Ultra-FineWeb multi-style itself was never tested against these prompts; I infer its type from
its description. Its own card claims L3 beats FinePhrase, in a figure with no numbers. The prompt comparison is at one
student scale, and the 10%-slice effect is extrapolated.

---

## Checked, not a lever (so no lane re-reads these)

1. **Raising the synthetic share above ~30–40%.**
   - HF's sweep with FWHQ as the real data finds a peak "between 60% and 80% synthetic mix (16.8)" (2604.13977, App. E.2,
     Table 22: 10% 15.1, 30% 15.8, 60% 16.8, 90% 16.7).
   - My steps-to-match from their CSV (step 9,000, before the decay, averaged over the four formats): 30% → 60% is ≈1.36×
     on the seven CORE-overlap tasks and 1.2× without SQuAD.
   - With DCLM in the mix (same CSV, one seed, weights presumably equal parts, CORE-overlap / without SQuAD at step
     9,000), the share stops mattering beyond ~33%, inside seed noise:

     | Mix | CORE-overlap | Without SQuAD |
     |---|---|---|
     | FWHQ + DCLM, 0% synthetic | 0.1224 | 0.0757 |
     | + table (~33%) | 0.1464 | 0.0764 |
     | + math (~33%) | 0.1469 | 0.0789 |
     | + all four formats (~67%, a 50k-step run at its 9k checkpoint) | 0.1489 | 0.0778 |

   - REWIRE at 3B: 60/40 (0.375) beats 50/50 (0.364).
   - Kang et al. (Meta and VT, arXiv 2510.01631), on loss: "“Good” ratios of synthetic data in training data mixtures
     depend on the model size and data budget, empirically converging to ∼30% for rephrased synthetic data." Their
     "speed up 5-10x" is against unfiltered Common Crawl.
2. **Stricter quality thresholds.**
   - DCLM Table 5 (7B-1x): top 10% gives Core 41.0, 15% gives 39.8, 20% gives 38.7.
   - FineWeb (arXiv 2406.17557, App.): "a threshold of 3 yields the best average performance"; threshold 4 is worse.
   - AutoData Table 1: the DCLM classifier on ClimbMix lowers CORE at d12–d24.
   - HF CSV: FineWeb-Edu ≥4 alone 0.104 against DCLM 0.123 on the CORE-overlap tasks.
   - Our pools are already the top 10–15%; stricter filtering costs diversity.
3. **Wikipedia, now that its license is allowed.** DCLM Table 24 (1B-1x): "DCLM-baseline only" Core 31.7, "+ Filtered
   Wiki" 31.0. DCLM Table 6: adding RPJ extras (including Wikipedia) takes DCLM-baseline from 31.1 to 29.9.
4. **Nemotron-CC (v2.1) HQ as the web base.**
   - REWIRE Table 1: Nemotron-CC HQ diverse QAs score CORE 0.284 against DCLM's 0.289 at 1B, and 0.363 against 0.362
     at 3B.
   - Nemotron-CC Table 5 (8B, 1T tokens): +3.1 average over DCLM, but mostly MMLU +5.6 and CSQA +11.7; HellaSwag +0.3,
     WinoGrande +0.3, PIQA +0.4.
   - open-sci-ref (arXiv 2509.09009) Table 5 (1.7B, 1T tokens): average 0.66 against 0.57, driven by MMLU (0.50 vs 0.24)
     and CSQA (0.62 vs 0.19), multiple-choice-format effects that CORE's LM scoring doesn't reward.
   - About 1.0× on CORE.
5. **Released model-selected or refined web sets.**
   - PreSelect on CORE (REWIRE Table 1): 0.277 against DCLM-baseline's 0.289 at 1B, and 0.353 against 0.362 at 3B.
   - AutoData: its CORE gains are "not statistically significant", and at d24 it "performs similarly to the default
     ClimbMix".
   - DCLM-pro (ProX GitHub README, 2025-02-17): "Preliminary experiments show that models trained on DCLM-pro can
     achieve >1.5% performance gain on average within 50B tokens"; self-reported, and no independent CORE test found.
   - UltraX (arXiv 2607.08646): >2% relative at 1B on 20B tokens on raw corpora; refining high-quality subsets "yields
     more limited and less stable gains".
6. **Filtering wild AI-generated text** (arXiv 2609.40295).
   - On loss: "training on unfiltered web text at August 2026's AI share (31.1%) requires 1.6× as much compute as
     training on its human subset at 20 tokens per parameter".
   - On CORE, App. G: "CORE ... performance increases similarly when models are trained on additional AI or human
     tokens" (+1.6 against +1.9 points).
   - Our real-web sources are 2024 crawls or earlier, where the AI share was 10.1% in June 2024 (Fig. 1).
   - About 1.0× on this METRIC. It matters for fit to human text and for generation style, which is a governing-goal
     tension rather than a CORE lever.
7. **Global fuzzy deduplication.** DCLM-baseline "still leaves many duplicates in the dataset, yet does not seem to
   adversely effect downstream performance" (App. L.2.4; MinHash would remove 85%). We sample a tiny fraction of each
   pool, so duplicates rarely land in one run.
8. **Related-document packing** (In-Context Pretraining). Dataset Decomposition Table 5 (1B): ICLM's regular average is
   51.7 against 51.5 for Baseline-8k without a mask, below Pack + mask at 52.7. It also needs cross-document attention,
   which conflicts with our mask.
9. **Fully synthetic corpora.** FinePhrase Table 2: SYNTH 10.03 and Cosmopedia 10.33 against DCLM's 13.77.
10. **Essential-Web taxonomy compound filters** (arXiv 2606.07778). Measured as answer loss on GSM8K, Minerva, MMLU,
    HumanEval and MBPP, on a proprietary corpus. "On MMLU, the pattern inverts: broader filters consistently outperform
    strict ones." Not tested on CORE.

**Noise note for whoever judges data changes on CORE.** Nanochat's 7 identical d24 runs on ClimbMix spread 0.01646 in
CORE, and Karpathy reports that shard order alone moves it. Data effects of 0.003–0.005 CORE are below single-run noise
at that scale.
