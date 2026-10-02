# The next run: where we are, and the plan (2026-10-01)

Evidence:
- The 2026 research pass of 2026-09-30, numbered in Sources below. Its readers worked from full texts unless marked (P). The
  abstracts of [3], [11], [12] and [17] were re-checked on 2026-10-01.
- Our first full run (checkpoints/archive/b-chrysalis-7238).
- Memory and speed measured on the RTX 5090 on 2026-10-01 (§4).

## 1. Where we are

**The result.** Chrysalis 635M (95M active) on 1.9B tokens took 5.9 hours on one RTX 5090. It scored
CORE 0.130 (GPT-2 Small: 0.114) with a validation loss of 2.141.

**What it can and can't do.** CORE's centered accuracy per task at the final checkpoint (0 = chance):

| Strong | | At or below chance | |
|---|---|---|---|
| bigbench_cs_algorithms | 0.45 | boolq | −0.36 |
| bigbench_qa_wikidata | 0.34 | arc_challenge | −0.01 |
| arc_easy | 0.33 | openbook_qa | 0.00 |
| lambada_openai | 0.32 | jeopardy | 0.01 |
| piqa | 0.26 | winogrande | 0.03 |

It completes patterns and text well. It doesn't reliably store facts: it puts "British" (16%) ahead of "German" (14%)
for Einstein. And it can't answer questions about a passage it has just read: BoolQ is below chance.

**The architecture isn't what holds it back.**
- Chrysalis reached a tuned plain transformer's loss with 1.79× / 1.58× / 1.73× less compute at three sizes. Its lead on
  benchmark answer loss grows with size, and it wins per GPU-hour.
- The 2026 evidence still backs every part of it (§3).

What holds it back:
1. **Compute:** 1.8e18 FLOPs.
2. **Data:** no encyclopedic source, little question-answer or reading-comprehension text, and few reasoning traces.
3. **Total parameters:** in MoEs, knowledge tracks total parameters more than active ones (R² 0.67 vs 0.41, 201 models
   [17]).

**What this work taught us:**
- **Plan a run to its end.** Much of the final quality arrives in the decay. Re-warming a decayed model cost +0.18
  validation loss (measured). So extensions now branch from `ckpt/pre_decay`, and a resume always keeps the run's own
  settings and schedule.
- **Comparisons need a noise floor.** Two runs of the same setup drift apart, because backward kernels use atomics.
- **Measure rather than copy.** The published sampling optimum (η 0.002) was wrong for this model; top-p 0.98 measured
  best.
- **At 1280 wide, activations fill the card, not parameters** (§4).

## 2. The next run

| | First run | Next run |
|---|---|---|
| Shape | 768 × 12, 32 experts | 1280 × 16, 32 experts (64 if §4's footprint work fits them on one card) |
| Active / total parameters | 95M / 635M | 351M / 2.07B (3.66B with 64 experts) |
| Tokens | 1.9B | ~7B, 20 per active parameter (more raw tokens with token superposition) |
| Compute | 1.8e18 FLOPs | ~1.9e19 FLOPs |
| Hardware | one RTX 5090, 5.9 h | 8 RTX 5090s in data parallel (each holds the whole model), ~8 h |
| CORE | 0.130 | target ≥ 0.30 |

**Why this size.**
- The next run gets about 10× the first run's compute. The compute-optimal model for that is about 350M active on
  about 7B tokens (20 per parameter).
- The ladder's top rungs need 4× (E) and 13× (F) that compute to train fully. With it, they would see 4.9 and 1.6
  tokens per parameter.
- Rung D (1280 × 20) would see 13.6. Dropping it to 16 layers lands on 20.

**Where it lands.**
- In both the GPT-2 and GPT-3 families, each 10× of scale added about +0.13 CORE at this level. So scale alone projects
  about 0.26, between GPT-2 XL (0.257) and GPT-3 Large (est. 0.266).
- 0.30 (GPT-3 XL, est. 0.291) needs the levers in §3 to add about 2× effective compute. 0.32 needs about 3×.

**The shape is provisional.** Screen 4 tests depth growth and deeper, narrower shapes. Block AttnRes's best
width/depth ratio is about 45 [25]; 1280 × 16 is 80.

## 3. What should take it from 0.26 to 0.30+, ranked by evidence

| # | Lever | Measured effect | Across scales | Screen |
|---|---|---|---|---|
| 1 | **Knowledge and reading data, weighted into the decay** | Fact-seeking QA from Wikipedia in the last 100B tokens: SimpleQA (multiple choice) 40.2 → 50.2 [1]. Cross-page QA: SimpleQA pass@128 +14 at 7B, +12 at 32B [2]. Table rephrasings: SQuAD v2 +18.7 [3]. DeepSeek credits data for SimpleQA-verified 30.1 → 42.3 [4]. Rewritten views beat repetition for facts [9] | In production at 20T+ tokens; the value of synthetic data shrinks at high tokens per parameter [5, 6] | 1 |
| 2 | **~20% reasoning data from step 0** | 8B on 1T tokens, token-matched: base average 52.7 → 64.1 [7]. Below 1B it costs MMLU [8] | One scale, plus production (Nemotron 3 [1]) | 2 |
| 3 | **Token superposition (TST):** for the first 25–30% of steps, each position reads a bag of contiguous tokens (mean embedding in, multi-hot loss out) | Up to 2.5× less pretraining time at 10B-A1B; 1.8× at 3B; −0.07 loss at equal FLOPs at 270M and 600M [11]. Inference is unchanged. It reads 1.4–1.9× more raw tokens | 4 scales, growing; one seed; untested with linear attention, AttnRes or n-gram memory | 3 |
| 4 | **Depth growth:** train at half depth, then copy the middle groups at 50–80% of training | 1.30× at 1e18 FLOPs → 1.55× at 1e20. A 7.4B grown model matches GPT-3 13B's CORE with about 20× less compute [12] | 2 decades of compute, growing; vanilla transformer only | 4 |
| 5 | **More total parameters:** experts first, then gated memory | Knowledge tracks total parameters [17]. LatentMoE: MMLU-Pro +4.6 to +5.7, from 2B active up [18]. Engram holds at 3 sizes of ≥ 0.57B active [19], but independent replications below 1B shrink or vanish [20–22]. MoME-style memory: CORE +0.025 at nanochat d24 [23] | Experts: production. Memory below 1B: weak | 5 |
| 6 | **NITP auxiliary loss** (predict the next token's shallow-layer state) | +0.8 to +2.7 average points at 7 scales (0.5B to 45B-A5.5B) for about 2% more FLOPs [13] | 7 scales, holds | 6 |
| 7 | **LR transfer, scored after the decay** | The best LR after the decay can be up to about 4× the stable-phase optimum (47.6M–1.7B) [26]. Qwen's LR and batch refit: +4.1 average [24] | Untested across scales | 7 |

**Keep**, since the evidence supports them:
- the 3:1 Gated DeltaNet hybrid [24];
- Block AttnRes with zero-initialized queries [25];
- sigmoid output gates and GatedNorm [24];
- per-head Muon with weight decay ∝ η²;
- FP8 (blockwise measured 1.34× net on a 5090 [30]);
- partial RoPE, never NoPE [24];
- WSD with a decay-phase mix.

**Drop or deprioritize:**
- **MTP in pretraining:** DeepSeek V4.1 dropped it [4], and nanochat saw no gain [22].
- **Checkpoint averaging after a full decay:** no gain [28, 29], and our tail EMA at rung A scored worse than the raw
  weights.
- **Next-concept prediction:** its benchmark gain fades after annealing, +2.45 → +0.59 [14].
- **Looping without growth:** loses at matched compute [15].
- **Diffusion LMs:** 14–23× the compute for equal loss [16].
- **HyperP's multiplier:** about 1.0× at 208M; it appears at 3.8B [27].

## 4. Footprint: the deep optimization

Measured on one RTX 5090 with FP8, compiled blocks and the expandable-segments allocator:

| 1280 × 16 | Total | Micro-batch | Peak memory | Tokens/s |
|---|---|---|---|---|
| 16 experts | 1.27B | 16k tokens | out of memory | — |
| 16 experts | 1.27B | 8k tokens | 29.2 GB | 2,450 (at the memory limit, 1/13 speed) |
| 16 experts, recompute | 1.27B | 16k tokens | 21.3 GB | 32,700 |
| 32 experts, recompute | 2.07B | 16k tokens | 30.0 GB | 32,100 |
| 64 experts | 3.66B | 8k or 16k tokens | out of memory | — |

- **Recompute costs nothing in speed here.** Recomputing each block in the backward pass instead of storing its
  activations, the 2.07B model runs at about 88 TFLOPS of model FLOPs. The first run, which needed no recompute,
  ran at the same rate. It becomes the default from 1024 wide.
- **Today's training state costs about 11 bytes per expert parameter:** fp32 weights and gradients, bf16 momentum, and
  a bf16 copy for the kernels. That caps one card at about 2B total parameters.
- **64 experts on one card (3.66B) needs about 5 bytes per expert parameter.** Three changes get there. Each goes behind
  a flag and is checked against today's numerics at the smallest rung:
  - bf16 master weights updated with stochastic rounding, which also removes the separate bf16 copy (−4 bytes);
  - bf16 expert gradients (−2 bytes);
  - 8-bit momentum (−1 byte).
- **When 64 experts go in:** only if those changes match today's loss within the noise floor, and 64 experts beat 32 on
  the knowledge slice at all three rungs (screen 5).
- **Data parallel across the 8 cards:**
  - Each card holds the whole model, and gradients are all-reduced in bf16 once per step over PCIe.
  - Batches are 1M tokens, so about 0.5 s of all-reduce (2.07B parameters, at an assumed 15 GB/s) sits against about
    4 s of compute per step.
  - The first job on the 8-card box is to measure its real all-reduce bandwidth.

## 5. Screens

**Protocol:**
- **Where:** the 8-card box, one card per run, eight at a time.
- **Rungs:** 384 × 6, 512 × 8 and 640 × 10, the comparison shapes of
  [results/2026-09-30_speedrun15](../results/2026-09-30_speedrun15/report.txt). Arms are matched in FLOPs and scored by
  the pre-registered multiplier rule in `experiments/speedrun15_report.py`.
- **Noise floor:** three seeds of the baseline at the smallest rung. A change counts only if it beats 2σ at all three
  rungs and doesn't shrink with size.
- **Metrics:** validation loss per source; CORE (500 examples per task) and answer loss; and three slices:
  - knowledge: jeopardy, qa_wikidata, ARC, OpenBookQA;
  - reading: SQuAD, CoQA, BoolQ;
  - reasoning: cs_algorithms, operators, dyck, lsat_ar, CommonsenseQA.

  Below the top rung, answer loss is the primary signal, since several tasks sit at chance. Memory and attention
  changes also get a 4K multi-key needle-in-a-haystack probe.

| # | Screen | Arms | Passes if |
|---|---|---|---|
| 1 | Knowledge data | From each rung's pre-decay state: today's decay mix; ~30% of it replaced by nemo_spec's fact-seeking QA and FinePhrase's table, FAQ and tutorial formats; the same knowledge tokens repeated 4× instead of rewritten | The knowledge and reading slices beat noise at all three rungs; total CORE is no worse; web validation loss rises ≤ 0.01 |
| 2 | Reasoning data | 20% of stable-phase tokens from license-clean reasoning data vs 0%, equal tokens | The reasoning slice beats noise at all three rungs; the knowledge slice doesn't drop beyond noise |
| 3 | Token superposition | Bag sizes 4 and 8 at the smallest rung, then the better one at the other two. Bags stay inside documents; Engram is off during the bag phase | ≥ 1.3× compute multiplier at all three rungs, not falling with size; CORE no worse at equal FLOPs |
| 4 | Depth and shape | Grown from half depth at 50% and 70% of steps; fixed depth; a deeper, narrower fixed shape | ≥ 1.15× at the smallest rung, rising across rungs |
| 5 | Total parameters | 32 vs 64 experts at equal active FLOPs (with §4's numerics); no memory vs Engram vs MoME-style memory at 20–25% of the sparse parameters | The knowledge slice beats noise at all three rungs. For memory: zeroing it at inference removes most of its gain, and NIAH is no worse |
| 6 | NITP | Auxiliary loss on vs off | Answer loss or CORE beats noise at all three rungs |
| 7 | LR transfer | Tune at the smallest rung, then ½×, 1× and 2× at the other two, scored after the decay | The transferred LR is within about 1.4× of each rung's own optimum |

**After the screens:** the winners are combined and checked once at the top rung against today's recipe, because
gains measured alone may not add up.

## 6. Build order

1. **Data** (on the box):
   - FinePhrase split by format (faq, table, tutorial, math) and Nemotron Specialized by subset (Fact-Seeking,
     Generative, Moral-Scenarios, Multiple-Choice), so the decay can weight them.
   - Every source decontaminated against all 22 CORE tasks by 13-gram overlap, so the gains are real rather than
     leaked answers.
   - License-clean reasoning data found and vetted.
   - More web shards, since token superposition reads 1.4–1.9× more raw tokens. MoEs overfit from about 4 repetitions
     [10], so no source repeats more than 3×.
2. **Training procedure:**
   - Token superposition, with the fused head kernel extended to several labels per position (the PyTorch path's full
     fp32 logits wouldn't fit next to the model).
   - Depth growth: copy groups with their weights and optimizer state, keeping the AttnRes blocks aligned.
   - NITP.
3. **Footprint:**
   - Recompute by default from 1024 wide.
   - Expandable segments in train.py.
   - bf16 master weights with stochastic rounding, bf16 expert gradients and 8-bit momentum, each behind a flag with a
     numerics test.
4. **Data parallel:**
   - Launched with torchrun.
   - One data stream per card, resuming exactly.
   - bf16 gradient all-reduce.
   - Checkpoints and logs from the first card only.
   - A test that two cards match one card's loss.
5. **Screens** on the 8-card box (§5).
6. **The main run**, with your go-ahead.
7. **After the run:**
   - full CORE;
   - the Mac's Metal kernels checked at the new shape (`metal.moe_fits`);
   - the playground.

## 7. Licenses

- **Clean:**
  - FinePhrase (ODC-BY) and its generator SmolLM2-1.7B-Instruct (Apache-2.0).
  - `nemo_spec` (CC-BY-4.0 / CC-BY-2.0) with all four of its subsets: Fact-Seeking, Generative, Moral-Scenarios and
    Multiple-Choice.
  - Apache-2.0 or MIT generators and teachers: Qwen3-30B-A3B-Instruct-2507, Qwen3.8-27B, Gemma 4, DeepSeek V4/V4.1,
    GLM-5.3-Flash, MiMo-V2.6 and K2 Horizon.
- **Excluded (the user's call, 2026-10-01): Wikipedia**, CC-BY-SA-4.0 / GFDL. Whether share-alike reaches model
  weights is unsettled.
- **Avoid:**
  - Llama 3 and 3.1 outputs;
  - outputs of models under the Gemma Terms of Use (e.g. Gemma 3);
  - ClimbMix, and AutoData's selection from it (CC BY-NC);
  - GDN-2's code (non-commercial license): reimplement from the paper if needed.

## 8. Corrections applied to earlier notes

- **Checkpoint averaging:** Nemotron's +2–4 points were measured against un-decayed checkpoints. After a full decay
  there is no gain [28, 29] (RECIPE.md, ROADMAP.md).
- **AutoData:** its 125M proxies did not transfer consistently across rungs, and its data pool is CC BY-NC
  (research/05, research/07).
- **Nemotron Specialized-v1.2:** the SimpleQA gain comes from Nemotron 3 Ultra's fact-seeking QA, added in its last
  100B tokens [1]. The dataset we use contains a Fact-Seeking subset. That it is the same set is likely but unverified
  (research/05).
- **Kimi K3:** the blog is dated 2026-07-17; the weights and the arXiv paper came on 2026-07-27, under the Kimi K3
  License, a modified MIT (research/00).
- **DeepSeek V4.1-Flash:** the report is arXiv 2609.19969. Engram is in V4.1 only (research/02).
- **Muon vs AdamW, 1.4× at 130M and 1.1× at 1.2B:** a 2025 result with constant weight decay. In 2026, Muon with
  norm-constrained weights grows its lead from 1.0× at 208M to 1.58× at 3.8B, on loss only [27] (RECIPE.md).

## Sources

1. https://arxiv.org/abs/2606.15007 (Nemotron 3 Ultra)
2. https://arxiv.org/abs/2604.06829 (WRAP++)
3. https://arxiv.org/abs/2604.13977 (synthetic pretraining data: prompts, generators, sources)
4. https://arxiv.org/abs/2609.19969 (DeepSeek V4.1-Flash)
5. https://arxiv.org/abs/2607.25271 (paraphrase value saturates; P)
6. https://arxiv.org/abs/2609.40295 (AI-generated web text)
7. https://arxiv.org/abs/2510.03264 (reasoning data in pretraining; ICLR 2026)
8. https://proceedings.iclr.cc/paper_files/paper/2026/file/c62fb98c25c2318bf3aca24d3b0fc85e-Paper-Conference.pdf (MobileLLM-R1)
9. https://arxiv.org/abs/2609.04180 (rewritten views vs repetition)
10. https://arxiv.org/abs/2609.11917 (MoEs overfit repeated data from 4 repetitions)
11. https://arxiv.org/abs/2605.06546 (Token Superposition Training)
12. https://arxiv.org/abs/2609.19107 (model growth, recursion and boundary operators)
13. https://arxiv.org/abs/2605.24956 (NITP)
14. https://arxiv.org/abs/2609.10715 (Next Concept Prediction)
15. https://arxiv.org/abs/2604.21106 (looping at matched compute)
16. https://arxiv.org/abs/2602.15014 (diffusion LMs vs autoregressive)
17. https://arxiv.org/abs/2604.24827 (Incompressible Knowledge Probes)
18. https://arxiv.org/abs/2601.18089 (LatentMoE)
19. https://arxiv.org/abs/2601.07372 (Engram)
20. https://arxiv.org/abs/2609.35578 (FactorEngram)
21. https://arxiv.org/abs/2606.08347 (TN-gram)
22. https://github.com/karpathy/nanochat/blob/master/dev/LOG.md
23. https://arxiv.org/abs/2609.15126 (MoME)
24. https://arxiv.org/abs/2608.30320 (Qwen3.8-Flash-Next)
25. https://arxiv.org/abs/2603.15031 (Block Attention Residuals)
26. https://arxiv.org/abs/2608.28308 (learning rate after the decay)
27. https://arxiv.org/abs/2603.28743 (HyperP)
28. https://arxiv.org/abs/2604.12374 (Nemotron 3: checkpoint averaging)
29. https://arxiv.org/abs/2609.25482 (Terminal Shrinkage Averaging; abstract only)
30. https://arxiv.org/abs/2608.27370 (blockwise FP8 on an RTX 5090)
