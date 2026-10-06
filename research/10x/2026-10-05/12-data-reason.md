# 12-data-reason: math, code, science and reasoning data (2026-10-05)

| Lever | Expected | Confidence | Evidence |
|---|---|---|---|
| More code and math, decay weighted to high-value sources, sources may repeat (stable math+code 15% → 25%, decay 20% → 30%; no source past 2 passes) | 1.3× | medium-high | 2408.10914; 2406.03476; 2305.16264; Llama 3 2407.21783; OLMo 2 2501.00656; Olmo 3 2512.13961; MiniCPM 2404.06395; Poolside 2605.27605; 2409.04556; 2503.10061; MoE repeats 2609.11917 |
| Reasoning SFT-style data: diverse short CoT Q&A (math, code, STEM, logic) at ~5% of the stable mix and ~12% of the decay, plain text, on top of the row above | 1.15× | medium-high | Front-loading 2510.03264; Nemotron Nano 2 2508.14444; Olmo 3 2512.13961 (T9, T10); MiniCPM 2404.06395 (T1); MixtureVitae 2509.25531 |
| Procedural pre-pretraining: k-Shuffle Dyck (or NCA) for ~0.5–1% of the run's tokens before step 0, then reset optimizer and schedule | 1.1× | medium-high | 2502.19249; 2601.21725; 2603.10055; 2609.39827 (500M–7B, to 100B tokens); 2605.10129; null on loss 2609.38764 |
| Thinking-augmented math and STEM documents (TPT: thoughts from a small open model attached to source documents) | 1.1× | medium | 2509.20186; Tufa Labs 2026-04-24 (0.8B); 2503.18866 |

Rows: raised 1 (the locked row, medium → medium-high), added 3, lowered 0.

**How the metric is read here.** Each row gives its multiplier on CORE and on each eval-suite number (MMLU, GSM8K,
MATH and HumanEval bits per byte). The Expected column is their geometric mean with equal weight on all five. If CORE
alone is the headline, use each row's CORE figure: every row in this lane is about 1.0× on CORE except procedural
pre-pretraining (about 1.1×).

## Precondition: decontaminate the eval suite before any of these mixes

- `prep/data.py` `eval_ngrams()` builds its 13-gram index only from `core.yaml`'s 22 tasks.
- `eval/core.py`'s suite also scores four files that no training source is checked against:
  - `world_knowledge/mmlu.jsonl` (14,042 rows)
  - `symbolic_problem_solving/gsm8k.jsonl` (1,319)
  - `symbolic_problem_solving/math.jsonl` (5,000)
  - `programming/human_eval.jsonl` (164)
- Every row below adds data from pipelines seeded with GSM8K/MATH-style problems. None of these document
  decontamination against those test sets: the UltraData-Math card, the Nemotron-Pretraining-SFT-v1 card, or the
  IFM/Math-Reasoning card.
- **Fix:** add the four files to the index before building the mixes. Otherwise part of the suite's gain is leaked
  answers.
- **Format inflation (not leakage):** the GSM8K template is GSM8K's own train format (`Question: … Answer: … #### n`).
  Data in that format lowers GSM8K bits per byte partly through format alone, so read it next to MATH bits per byte.
  - The same applies to LSAT-style synthetic questions and CORE's `agi_eval_lsat_ar`.

## Row 1: More code and math, decay weighted to high-value sources, sources may repeat (locked; re-rated)

**The change for Chrysalis 6.**

| | Today | Proposed |
|---|---|---|
| Stable mix | math 7%, code 8% | math 10%, code 15% (25%) |
| Decay mix | math 10%, code 10% | math 15%, code 15% (30%) |

- Sources: UltraData-Math L3 and UltraData-Code L3.
- The extra share comes out of the web and rephrased shares; 11-data-web owns those.
- If the decay mix is ever split in two, put the heaviest skew in the last ~15% of training. Databricks found 10–20% of
  training optimal for general benchmarks.
- **No repetition needed.**
  - The bags read ~2.4× the positions, so the stable phase reads ~4.1B text tokens. At these shares, math needs ~0.41B
    and code ~0.61B.
  - The L3 pools hold 88B (math) and ~150B (code).
  - Cap any source at 2 passes: MoEs overfit from 4.

**Evidence (numbers verbatim from the sources; what each held equal):**
1. **Cohere, 2408.10914.** Tokens held equal: 200B per pretraining variant, 40B per cooldown. Scales 470M and 2.8B.
   - §3.3, Fig. 4: 25% code gives the best NL reasoning, +3.4% relative over 0% code.
   - World knowledge is −3.4% relative at 25% code and −31% at 75%. Code benchmarks rise almost linearly with share.
   - §3.5, Fig. 6 (470M; cooldown of 40B = 10% of its tokens, 20% code). Against no cooldown:
     - with code: +3.6% NL reasoning, +10.1% world knowledge, +20% code;
     - without code: no NL-reasoning or code gain, +3.1% world knowledge.
   - Their NL-reasoning set includes six CORE tasks (BoolQ, PIQA, COPA, HellaSwag, WinoGrande, ARC-E). World knowledge
     is TriviaQA and NQ.
2. **Databricks, 2406.03476.** 7B on 1T tokens; FLOPs held equal; only the mix of the last X% changes.
   - Table 6, 0% → 20% domain upsampling (Table 4 mix: CC 30%, domain-specific 35%, code 35%):

     | | MMLU | GSM8K | HumanEval | Gauntlet v0.3 core | Language Understanding |
     |---|---|---|---|---|---|
     | 0% | 35.69 | 14.71 | 17.23 | 35.37 | 61.52 |
     | 20% | 42.59 | 22.97 | 23.40 | 39.32 | 60.08 |

   - Gauntlet core is CORE's parent suite.
   - Table 7, the same at 10% without the math sets: MMLU 29.71, GSM8K 11.37, core 32.54, all below no upsampling.
   - The abstract claims parity with Llama-2 7B, a model trained for twice as long.
3. **Muennighoff, 2305.16264.** Compute held equal.
   - 8.7B for 4 epochs: 0.5% higher validation loss than one epoch.
   - 4.2B on 84B tokens: filling up to 50% with code shows no deterioration on 19 NL tasks, and bAbI jumps once code is
     added.
4. **Llama 3, 2407.21783.**
   - §3.1.2: the final mix is about 50% general, 25% math and reasoning, 17% code and 8% multilingual, chosen by
     small-model scaling-law experiments.
   - §3.1.3, annealing that includes the GSM8K/MATH train sets: 8B +24.0% (GSM8K) and +6.4% (MATH) on validation;
     405B negligible.
5. **OLMo 2, 2501.00656, Table 12.** 7B microanneals from the finished checkpoint.
   - GSM* rises from 28.5 to 63.5 with 35/65 math/DCLM (576M tokens) and to 61.0 with 10/90.
   - 1×/2×/4× math copies give 63.5/66.0/65.0. MMLU goes from 59.8 to 60.1–60.5.
   - TinyGSM in code form scores 25.0 (it degrades); its MIND rewrite scores 65.5, and 70.0 with 2 copies.
   - Table 13: Dolmino Math is repeated 2× in the 100B mix and 4× in the 300B mix.
6. **Olmo 3, 2512.13961.**
   - Table 5, the final 100B midtraining mix: ~19% math, 20% code, ~8% thinking traces, ~14% QA, ~6% instructions and
     ~32% web/PDF.
   - Table 7, a math-code-thinking-skewed mix against the final mix:

     | | Math | Code | MC STEM | MC Non-STEM | GenQA |
     |---|---|---|---|---|---|
     | skewed mix | 60.8 | 35.6 | 62.5 | 69.6 | 65.9 |
     | final mix | 57.3 | 31.2 | 66.4 | 77.4 | 73.1 |

7. **MiniCPM, 2404.06395, Table 1.** Decay with high-quality + SFT data against pretraining data only, with the same
   SFT afterwards.
   - 2.4B: MMLU 44.6 → 50.9, GSM8K 27.7 → 42.3, HumanEval 27.7 → 30.4.
   - 1.2B: MMLU 47.9 → 49.6, MATH 7.9 → 10.5, GSM8K 34.2 → 31.8.
8. **SmolLM2, 2502.02737.** A production run, not an ablation.
   - §4.5: the decay (last 10%) is 14% math, 24% code, 58% web and 4% Cosmopedia.
   - Table 8, stage 3 → 4: GSM8K 10.01 → 32.60, HumanEval 17.68 → 22.60.
   - §3.3: Infi-WebMath4+ plateaus after ~10 epochs.
   - §6: the 135M and 360M models read Stack-Edu and math from the start.
9. **Poolside Laguna, 2605.27605.** §3.2.3: AutoMixer fit on ~60 proxies (0.5B MoE, 60B tokens).
   - Table 3, its mix validated at 3B on 1.5T tokens:

     | Gains | | Regressions | |
     |---|---|---|---|
     | GSM8K | +41% | ARC-C | −6.8% |
     | MATH | +25% | WinoGrande | −1.4% |
     | HumanEval+ | +43% | PIQA | −0.9% |
     | MMLU | +5% | HellaSwag | −1.3% |

   - Table 4, the final mix: raw code 30.6%, math 9.0%, synthetic code-text 25.4%, web 25.2%.
10. **Petty et al., 2409.04556** (374M, 132B tokens). More code helps arithmetic and compositional tasks, and hurts
    linguistic-structure and world-knowledge tasks.
11. **Roberts et al., 2503.10061** (Meta, 9 compute scales). Knowledge QA is capacity-hungry; code is data-hungry.
12. **Jha et al., 2609.11917** (80M–1B active).
    - MoEs degrade from 4 repetitions; dense 80M models repeat past 8× with minimal loss.
    - Repeating StarCoder inside an otherwise unique DCLM mix follows the same overfitting curve.

**Replications and failures.**
- **Same direction:** Cohere (470M), MiniCPM (1.2B, 2.4B), Poolside (3B), Databricks and AI2 (7B), and Meta (8B).
- **Limits:**
  - Llama 3 405B gets nothing from annealing.
  - Marin 8B's retro: oversampling arXiv, Wikipedia, StackExchange and synthetic math in microanneals didn't beat the
    100%-pretraining-mix control until FLAN was added.
- **Tradeoffs:**
  - Olmo 3 Table 7, Poolside, and Petty (above).
  - MobileLLM-R1 (2509.24945, Table 8), at 140M against SmolLM2-135M; not token-matched (4.2T against 2T tokens):

    | | GSM8K | HumanEval | commonsense average |
    |---|---|---|---|
    | MobileLLM-R1-140M (reasoning-heavy recipe) | 16.3 | 15.9 | 44.3 |
    | SmolLM2-135M | 1.8 | 0.0 | 50.7 |

**Multiplier on the metric for the target.**

| Number | Multiplier | Why |
|---|---|---|
| HumanEval bits per byte | ~1.6× | Code tokens ×1.75; code is data-hungry and nearly linear in share |
| GSM8K and MATH bits per byte | ~1.5× | Math tokens ×1.45, more of them in the decay; code also transfers to math (MobileLLM-R1 leave-one-out, §2.1.2) |
| MMLU | ~1.05× | |
| CORE | ~1.0× | Symbolic tasks (5 of 22) gain and knowledge tasks lose a few percent. Cohere's 470M cooldown, the only small-scale CORE-like result, is positive |

- Equal-weight composite: (1.0 × 1.05 × 1.5 × 1.5 × 1.6)^(1/5) ≈ 1.30×, so 1.3× stands.
- Pushing harder (stable 30%, decay 40%+) raises the suite further but lowers CORE: Olmo 3 Table 7 and MobileLLM-R1.

**Mechanism at the target.**
- Three of the suite's four numbers are in-domain math or code. At fixed geometry, their loss falls with in-domain
  tokens.
- At 94M active, knowledge saturates on capacity rather than data (Roberts). Moving ~10% of the web tokens therefore
  loses little; Cohere's −3.4% world knowledge at 25% code bounds the loss.
- Data read during the LR decay counts most, and more so at small scale (Llama 3: 8B against 405B).

**Compute, memory, engineering.** No change to step time or memory. Two mix strings change, and the math and code pools
grow (both sources are already in `prep/data.py`).

**Overlaps and interactions.**
- The shares compete with 11-data-web's rows: the web corpus, rephrasing and Wikipedia.
- MoME memorized templated synthetic code in Chrysalis 4 (code validation −0.51). Judge this row on HumanEval bits per
  byte, not code validation loss.
- Row 2 stacks on top of this row; its multiplier is incremental.

**What keeps it below high.**
- No controlled CORE result exists at ≤200M parameters.
- The composite depends on how CORE is weighted against the suite.

## Row 2: Reasoning SFT-style data in the stable mix and the decay (new)

**The change.**
- **Sources:**
  - `nvidia/Nemotron-Pretraining-SFT-v1`: gated under the same NVIDIA agreement as our Nemotron-CC v2.1 shards. Per
    its card: math 190.6B, code 58.5B and general 87.5B tokens, plus STEM, academic-QA and logic/reading subsets;
    generated by DeepSeek-R1, Qwen2.5 and others.
  - `IFM/Math-Reasoning` (Apache-2.0) and `nvidia/OpenCodeReasoning`. Both are already defined in `prep/data.py`
    (`reason_math_*`, `reason_code`).
- **Shares:** ~5% of the stable mix and ~12% of the decay. That is ~0.2B + ~0.06B tokens, against pools of hundreds of
  billions, so no repeats.
- **Prefer diverse, short Q&A over long-CoT traces.** Front-loading's long-CoT set scored 54.98 against 64.09 for the
  diverse set at base, and 4096-token rows truncate long traces.
- **Use plain `Question:`/`Answer:` text.** In Olmo 3, chat special tokens in midtraining data dropped GSM8K from 49.43
  to 0.

**Evidence.**
1. **Front-loading, 2510.03264** (NVIDIA/CMU). 8B Mamba-2 hybrid on 1T tokens: 80% base + 20% reasoning data,
   token-matched. The base mix already holds math and code.
   - Table 1, base models (the diverse set is Nemotron-Pretraining-SFT-v1):

     | | Average | Math | Science (MMLU, MMLU-Pro) | Code | General reasoning (ARC-C, HellaSwag, WinoGrande, RACE) |
     |---|---|---|---|---|---|
     | no reasoning data | 52.70 | 47.17 | 47.13 | 40.89 | 75.63 |
     | diverse set | 64.09 | 75.56 | 54.38 | 49.94 | 76.48 |

2. **Nemotron Nano 2, 2508.14444,** §2.3.2 and Table 3. 8B: 100B tokens of continued pretraining from a 14.5T
   checkpoint, with 5% fundamental-reasoning SFT data replacing Common Crawl. Compared with a 14.6T model:

   | MMLU-Pro | Average math | MMLU | Average reasoning | Code |
   |---|---|---|---|---|
   | 44.24 → 56.36 | 37.92 → 39.70 | 72.67 → 72.98 | 71.79 → 71.43 | 59.49 → 59.61 |

   - Fig. 3, the phase-3 mix: stem-sft 32%, code-sft 10.9%, math 11%, code 16%.
3. **Olmo 3, 2512.13961.**
   - Table 10, a 100B integration test at equal tokens, with and without thinking traces and instruction data: average
     48.8 → 50.7, MC STEM 63.6 → 64.9, MC Non-STEM 74.0 → 75.7.
   - Table 9, a 5B microanneal of meta-reasoning + program-verifiable data against web only:

     | GSM8K | Minerva | MBPP | HumanEval | MMLU | GenQA |
     |---|---|---|---|---|---|
     | 18.4 → 26.8 | 6.3 → 13.6 | 6.2 → 12.6 | 7.9 → 19.5 | 55.2 → 53.7 | 53.7 → 52.9 |

4. **MiniCPM, 2404.06395, Table 1:** see Row 1 (SFT data in the decay helps at 2.4B; mixed at 1.2B).
5. **MixtureVitae, 2509.25531** (LAION/Ontocord/JSC; open-sci-ref protocol; 130M–1.7B).
   - §3.5, 100B tokens: removing the instruction/reasoning/math part drops GSM8K from 0.47 to 0.03.
   - Table 1, 1.7B on 300B tokens against DCLM. The averages are equal (0.56); the web bases differ.

     | | MMLU | CSQA | BoolQ | LAMBADA | HellaSwag | PIQA |
     |---|---|---|---|---|---|---|
     | MixtureVitae | 0.38 | 0.49 | 0.75 | 0.48 | 0.54 | 0.70 |
     | DCLM | 0.25 | 0.20 | 0.69 | 0.65 | 0.67 | 0.76 |

**Failures and limits.**
- Long-CoT data alone is weak in pretraining (Front-loading's long-CoT set).
- MobileLLM-R1's SFT ablations (§4): math or code data reduces MMLU, more so in small models.
- MCQ-style tasks rise while LM-style tasks fall (MixtureVitae).
- Olmo 3's reasoning microanneal: MMLU −1.5.

**Multiplier, incremental over Row 1.**

| Number | Multiplier |
|---|---|
| GSM8K bits per byte | ~1.4× |
| MATH bits per byte | ~1.3× |
| HumanEval bits per byte | ~1.15× |
| MMLU | ~1.1× |
| CORE | ~1.0× (MCQ-type tasks such as CSQA and BoolQ up, LAMBADA- and HellaSwag-type down) |

The composite is ≈1.18×; the table says 1.15×.

**Mechanism.**
- The suite's GSM8K and MATH bits per byte score step-by-step solutions after `Question:`/`Problem:` prompts, which is
  exactly SFT-style math. HumanEval scores a solution after a docstring, which is the shape of code SFT.
- A 94M model barely picks up worked-solution style from web text. Diverse SFT data supplies it directly, as in
  Front-loading's diversity finding.

**Compute, memory, engineering.** Nothing changes at training time. Data prep:
- one new source (two are already defined);
- plain-text formatting;
- the decontamination above, which must also cover CORE's `lsat_ar`, since Nemotron's fundamental-reasoning set is
  synthesized from LSAT, LogiQA and AQuA-RAT.

**Overlaps.**
- It hits the same benchmarks as Row 1.
- Row 4 partly substitutes for it.
- Teacher logits are 10-distill's lane; this row is traces as data only.

**What keeps it below high.** Every controlled result is at ≥1.2B. At ≤200M, CORE may lose
(MobileLLM-R1, MixtureVitae).

## Row 3: Procedural pre-pretraining (new)

**The change.**
- Before step 0, train the 8-layer starting model on k-Shuffle Dyck (k = 128, as in Hu et al.) or NCA rollouts (Lee et
  al.) for ~0.5–1% of the run's tokens (~10–20M).
  - For scale: Yamaguchi used 500 steps ≈ 1% of pretraining compute; Jiang used 0.1–0.3% of tokens.
- Then reset the optimizer moments and the LR schedule (Hu, Yamaguchi) and start the normal run, bags first.
- Map the 256 bracket symbols to fixed token IDs, or re-initialize those embedding and head rows afterwards. Lee et al.
  transfer everything except the embeddings.
- MoME stays off during this phase.
- Avoid the "Set" task: −7.2.

**Evidence.**
1. **Hu et al., 2502.19249** (NYU; ACL 2025). Pythia-1B on 1.63B C4 tokens. With 30M tokens of k-Shuffle Dyck first, it
   reaches the baseline's final loss after 1.10B total tokens: 33% fewer (§6). The marginal rate is also ≫1 at 160M.
2. **Jiang et al., 2601.21725** (Idiap/Adelaide).
   - 0.1–0.3% procedural tokens reach the same loss with 55% (C4), 67% (CodeParrot) and 86% (DeepMind-Math) of the
     data.
   - Table 3: 1.3B on 6.6B C4 tokens, perplexity 28.8 → 27.3; 350M on 1.6B, 40.3 → 39.0.
3. **Lee et al., 2603.10055** (MIT). 164M NCA tokens at 400M, 600M and 1.6B.
   - Up to 6% lower perplexity and 1.4–1.6× faster convergence.
   - Appendix D, token-efficiency gains: 31% (OpenWebText), 27% (OpenWebMath), 49% (CodeParrot).
   - Fine-tuned GSM8K pass@1 3.8% → 4.4%; HumanEval pass@1 6.8% → 7.5%.
   - The baseline is weak: AdamW with 0.5M-token batches.
4. **Yamaguchi et al., 2609.39827** (Sheffield/MBZUAI/HF/NII). SmolLM3 architecture, 500M–7B, 21B–100B tokens, four
   pretraining mixtures.
   - The downstream average covers 10 tasks: RACE, ReCoRD, SciQ, ARC-E, OBQA, HellaSwag, PIQA, COPA, SIQA and LM tasks.

     | 500M | 1B | 3B | 7B |
     |---|---|---|---|
     | +0.8 | +1.4 | +1.3 | +0.6 |

   - Table 15 (Marin mix, 3B): pre-pretraining reaches 62.3 at 63B tokens; without it, 62.0 at 84B. That is "at least 21B
     PT tokens" saved (≈1.33×) for ~1% of the pretraining compute.
   - Table 3a: raising the math share from 1.3% to 17% keeps the gain (+2.0 against +1.9).
   - Gains are largest on LAMBADA, ReCoRD and HellaSwag.
   - Table 3b: k-Shuffle Dyck +1.3, NCA +1.2, Set −7.2.
   - The OLMo 3 mixture gained nothing at 1B or 3B.
5. **Guo et al., 2605.10129** (Shanghai AI Lab). 1B with 65M pre-pretraining tokens: the same final loss with up to 49%
   fewer pretraining tokens on noisy data.
6. **Null: Shinnick et al., 2609.38764.** SmolLM-135M/360M, tuned Muon, 20 tokens per parameter, ~1% Stack data:
   - LM loss comparable at 135M and slightly worse at 360M;
   - fine-tuned multi-hop QA up (MuSiQue +3.9 F1).

**Multiplier.**
- **CORE ~1.1×.** CORE-like averages gain +0.8 points at 500M, worth ~1.15× by the 3B points-per-doubling slope. The
  largest gains are on LAMBADA and HellaSwag, which are 3 of CORE's 22 tasks.
- **Suite bits per byte ~1.1–1.2×.** NCA reached 27–49% token efficiency on math and code text, against a weak
  baseline.
- **Passkey likely improves:** verbatim-retrieval NLL improved (Yamaguchi), and Jiang's NIAH went from 10% to 98% in
  small models.
- **Composite ≈1.1×.**

**Mechanism.**
- The phase builds long-range retrieval and copy circuits in attention, which the run otherwise learns slowly.
  Yamaguchi traces the gain to retrieval, not to a grammar prior.
- In Chrysalis, retrieval sits in the 3 full-attention layers, and Dyck nesting also exercises Gated DeltaNet's state.
- It is independent of the math share (Table 3a), so it stacks with Rows 1–2.

**Compute, memory, engineering.**
- ~1% of the run's compute and no memory change.
- A ~50-line generator, a phase flag, and the optimizer and schedule reset.

**Interactions.**
- The bags of 8 start right after this phase; that combination is untested.
- Depth growth is unaffected (the phase trains the 8-layer model).
- CORE's `bigbench_dyck_languages` may rise from Dyck exposure. That isn't leakage, but read that task separately.

**What keeps it below high.**
- The only test near our scale with a tuned Muon baseline at 20 tokens per parameter saw no loss gain (Shinnick).
- Superposition, Gated DeltaNet and MoE are untested with it.

## Row 4: Thinking-augmented math and STEM documents (TPT; new)

**The change.**
- For the math (and STEM) share, train on each source document followed by a thought written by a small open reasoning
  model.
  - TPT found DeepSeek-R1-Distill-Qwen-1.5B better than its 7B sibling (Table 4).
  - Tufa Labs used a same-size 0.8B generator.
- Keep the share's token count. It then covers about a third as many documents.

**Evidence.**
1. **TPT, 2509.20186** (Microsoft). 8B from scratch on 100B tokens of MegaMath-Web-Pro-Max + FineWeb-Edu; training
   tokens held equal.
   - Table 1, all scores generative with answer extraction (MMLU and MMLU-Pro are 2-shot CoT):

     | GSM8K | MATH | BoolQ | MMLU | MMLU-Pro |
     |---|---|---|---|---|
     | 19.2 → 50.1 | 9.1 → 21.8 | 66.5 → 75.0 | 26.2 → 46.7 | 10.3 → 26.2 |

   - Fig. 1 claims 3× data efficiency.
   - Midtraining from 1.5B, 3B and 7B checkpoints also improves reasoning after SFT.
2. **Tufa Labs** (blog, 2026-04-24, Saponati et al.). 0.8B dense on 12B tokens; MegaMath-Web-Pro-Max rewritten by a
   same-size generator; equal tokens.
   - It matches the baseline's GSM8K with 3–6× fewer tokens, and MATH500 with ~2.5× fewer (few-shot CoT).
3. **Ruan et al., 2503.18866** (Stanford/Toronto). Data-constrained continued pretraining on math at 1B: latent-thought
   augmentation beats raw data, and EM bootstraps it.

**Multiplier.** On top of Rows 1–2: GSM8K and MATH bits per byte ~1.3× each; CORE, MMLU and HumanEval 1.0×.
Composite ≈1.1×.

**Mechanism.** The thoughts spell out the intermediate steps that a 94M model can't reconstruct from terse solutions, and
the suite scores step-by-step text.

**Compute, memory, engineering.** ~0.3B generated tokens from a ~1B model: a few GPU-hours of batched inference on the
box before training. Nothing changes at training time.

**Overlaps.**
- Row 2: both add CoT text, so the combined gain is less than the product.
- UltraData-Math L3 is already rewritten (Q&A, dialogue, textbook styles), so the gain over it is smaller than TPT's gain
  over MegaMath-Web-Pro-Max.

**What keeps it below high.**
- Every benchmark that moved is generative CoT with answer extraction. That favours format, while our suite scores
  likelihoods.
- One group from scratch at ≥1B; the 0.8B replication is a blog.

## Checked, not added

- **LLM-rewritten math and code corpora** (SwallowMath/SwallowCode, MegaMath-Web-Pro, Nemotron-CC-Math): already
  covered. The UltraData L3 sets are rewrites themselves.
  - UltraData's card: math L3 scores +3.62 on MATH500 and +3.34 on GSM8K against Nemotron-CC 4plus (MiniCPM-1.2B,
    100B tokens).
  - Code L2+L3 scores +8.42 on EvalPlus against L2 alone (1B, 10B tokens).
  - Olmo 3's microanneals rank SwallowMath (+16.0 MATH / +24.5 GSM8K) and CraneMath (+18.5 / +27.4) among the top
    sources, so these are a level we already have, not a gap.
- **MIND-style math dialogues:** already part of UltraData-Math L3.
- **Long-CoT traces, CodeI/O, Reasoning Core and reasoning gyms:** evidence only at the SFT stage, or weak in
  pretraining (Front-loading's long-CoT set).
- **Repeating beyond 2 passes:** Phi-4's 12 epochs of synthetic data (beating 4 epochs plus fresh web) was measured on
  dense models. MoEs overfit from 4 (2609.11917).
- **Self-play pretraining with zero data (2609.30063):** a proof of concept with no pretraining-efficiency number.
- **Search coverage:** the shared web-search allowance ran out mid-lane. Speedrun replications of pre-pretraining were
  checked in the nanochat and modded-nanogpt logs; none exist.
