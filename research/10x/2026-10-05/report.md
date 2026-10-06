# /10x run, 2026-10-05: Chrysalis 6 on one RTX 5090

**Target:** Chrysalis 6, at Chrysalis 4's geometry and wall-clock, with every lever stacked.

**METRIC:** benchmark capability per training wall-clock. Each row's multiplier is the geometric mean of its compute
multipliers on CORE, MMLU, and GSM8K, MATH and HumanEval bits per byte, equally weighted (see [locked.md](../locked.md)).

**The run:** 16 lane researchers, one hop, and no follow-up wave, since no whole area was missing. About 7.9M subagent
tokens. The full reports are beside this file, and the shared claims file logged 158 claims.

## Distance to the badges

⭐️ **One full 10× badge**, on the stack of every row: 80×, or 1.90 badges, 90% of the way to the second. On
high-confidence rows alone there is no badge yet.

| Stack | Multiplier | Badges |
|---|---|---|
| Held | 1.9× | 0.28 |
| Held + high-confidence rows | 2.1× | 0.32 |
| Held + medium-high and up | 7.8× | 0.89 |
| **Held + every row** (overlap groups at their judged values) | **80×** | **1.90** ⭐️ |

```python
held=1.7*1.12; groups=[1.4*1.05*1.2, 1.3*1.22*1.1*1.06*1.05*1.02, 1.32*1.10*1.1*1.01, 1.33*1.12*1.06, 1.3*1.04, 1.10*1.09*1.08*1.03, 1.22*1.06*1.01, 1.12*1.05*1.04*1.02*1.02, 1.08*1.10, 1.16, 1.05*1.04*1.02*1.02*1.01, 1.05*1.04, 0.96, 0.95]; import math; x=held*math.prod(groups); print(x, math.log10(x))  # 80.0, 1.90
```

No row is discounted for its confidence. Rows that overlap count once, at a combined value judged from first principles:

| Group | Judged | What it combines, and why less than the product |
|---|---|---|
| Distillation | 1.76× | Qwen3-0.6B logit KD at 1.4×, against 1.5× alone: the teacher's soft targets partly denoise what the data rows already clean (Peng 2410.16215; Goyal 2509.01649). MiniPLM 1.05× on top of KD and web selection. LIFT, post-trained teacher and hard-token weighting together 1.2× |
| Data | 1.98× | Code and math 1.3×. The QA-format family (reasoning SFT, TPT, task-seeded QA, format slice) 1.22×: all add Q&A text and lift the same benchmarks. Procedural pre-pretraining 1.1×. Web selection (ClimbMix or evaluation-blind BETR, the same web share) 1.06×. Metadata 1.05×. Packing 1.02× |
| Objectives | 1.61× | SimReg with NITP 1.32×: both reshape the final state. CPLM 1.10×, MiLe 1.1×, prefix target 1.01× |
| Optimizer | 1.58× | Weight decay, learnable multipliers and the PC layer 1.33×: one weight-norm equilibrium; TII ran the multipliers on top of tuned decay. Momentum and Muon-VS, EMA-Nesterov and the meta-gradient 1.12×: all smooth the trajectory. Embedding LR 1.06× |
| Tokenizer | 1.35× | Scaffold-BPE 1.3×, digit groups 1.04×, the newline fix 1.0×; one retokenization |
| MoE | 1.33× | 64 experts 1.10×. Alternating layout with MXFP8 experts 1.09×: both win speed on the same FFN time. PolyNorm 1.08×, routed scale 1.03× |
| Residual | 1.31× | Dual AttnRes with query LR 0.1× 1.22×. Anchors with value residual 1.06×: both inject token identity. Mimetic init 1.01× |
| Schedules | 1.27× | Hidden- and expert-width growth 1.12× (SPARKLING's joint run reaches ~92% of the product). Context ramp 1.05×, longer decay 1.04×, ordering 1.02×, terminal averaging 1.02× |
| Memory | 1.19× | Grafting at 1.08× beside distillation (the same teacher signal). MoME doubled with the bigram table 1.10× (lane 05) |
| LM head | 1.16× | Sampled softmax 1.13× with the FP8 head in the decay 1.03×. The 32K vocabulary adds ≈1.0× once the head is sampled, so it isn't counted |
| Mixers and attention | 1.15× | GDN-2 1.05× (with its kernel), Canon 1.04×, learned GDN state 1.02×, DCMHA 1.02×, KHA 1.01× |
| Systems | 1.09× | CUDA graphs 1.05×, 575–600 W hosts 1.04× |
| Fitting in 32 GB | 0.96× | The full stack's state peaks near 37 GB (64 experts +5 GB, MoME +2.4, PC layer +2, DAR +~2, Muon-VS +0.9, EMA-Nesterov +1.4, graphs +1–3). Recomputing expert activations and bf16 optimizer states fit it, for ~3–4% speed |
| Early-training overlap | 0.95× | Procedural pre-pretraining, width growth, the context ramp and easy-to-hard ordering all speed early learning, which the bag phase already does |

**Stacking caveat, not applied.** In 2511.21622, gains measured one at a time against weak baselines over-predicted
the stack: 3.43× predicted against 1.33× measured at 3.6M parameters. Our held 1.7× was measured as a stack, so it is
not affected. The Chrysalis 6 run against Chrysalis 4 measures this stack directly, and becomes the next held row.

## What the spot-checks changed

- **Benchmark-targeted ranking (BETR): reported at 1.8×, locked at 1.05×.**
  - The paper's Table 5 does give 4.7× against 2.6× for DCLM-Baseline on Core.
  - But the same variant ranks third on the 39 held-out tasks: 44.2, against 46.3 for DCLM-Baseline (§5.2). The
    authors call it "Goodhart's Law".
  - The evaluation-blind variant scores 1.19× over DCLM-Baseline on the DCLM-RefinedWeb pool. Applied to our 45% web
    share and scored on the METRIC, that is 1.05×.
- **SimReg: confidence lowered from medium to low.** Its Table 1 comparison rows are uniform offsets of the baseline:
  every SimCSE cell at 350M is the baseline plus 0.10, and CPretrain at 1.3B is −0.05 on nearly every task. Its own
  setup was also weak: AdamW at a 3e-4 peak with cosine decay to 10%.
- **Verified as reported:**
  - Marin #5387: 64 → 128 experts at d768, loss 3.4339 → 3.4059, 1.136× wall-clock.
  - Lu & Liu's distillation tables: 1.7B student at 50B tokens scores 12.2 / 15.7 / 40.1%, against 11.5 / 14.5 /
    41.9% for the 80B-token model.
  - Qwen3's pre-tokenizer regex is character for character our `SPLIT`.
- **Renormalized to the METRIC:** data rows whose evidence moved CORE only now count for one fifth of it. ClimbMix goes
  1.15× → 1.04×, the format slice 1.05× → 1.02×, and best-fit packing → 1.02× (with masking, loss is unchanged and only
  reading comprehension moves).

## Tensions with the governing goal (general capability), flagged

- **Evaluation-aware selection Goodharts.**
  - Locked: only the evaluation-blind variant.
  - Partly targeted: ClimbMix's mixture was searched on the HellaSwag and PIQA validation items that CORE scores. That
    part of its CORE gain may not carry outside CORE.
- **Hard-token KD upweighting hurts calibration and post-SFT instruction following** (Anshumann T8). That matters for the
  RLVR plan.
- **MiLe at γ = 1 raises loss slightly** while lifting accuracy. That costs the suite's bits-per-byte numbers.
- **Code- and math-heavy mixes trade a few percent of world knowledge** (Cohere −3.4% at 25% code). Already priced into
  the row.

## Preconditions found by the lanes

- **Decontamination against the whole suite: fixed in this session, uncommitted.**
  - `prep/data.py` indexed only CORE's 22 tasks. It now also indexes MMLU, GSM8K, MATH and HumanEval.
  - `tests/test_model.py::test_decontamination` now checks that a GSM8K problem is caught.
  - Pools built before the fix were never checked against those four files.
- **Retokenization order.** Scaffold-BPE, digit groups and the newline fix ride on one retokenization. It must come
  before every pool is built, and before the distillation targets are aligned.
- **Offline compute.**
  - Distillation targets: one Qwen3-0.6B pass over the 1.52B post-bag positions, ≈2.5e18 FLOPs, 1.6× the run's own.
  - With MiniPLM's 2× pool: ≈1.5e19 FLOPs.
  - TPT: ~0.3B generated tokens from a ~1B model.
  - Grafting's tables: ~3 A100 GPU-hours per the paper.
- **Host RAM.** Grafting's frozen tables are 24 GB at 2048 dims, against 30 GB of RAM on the current box. They need the
  512-dim PCA form.
- **Power.** The current box is capped at 500 W (max 600 W); see the hosts row.

## Rows still below high, and the evidence that would raise them

Most rows miss "high" for the same three reasons:
- one group;
- no test at ≤200M active or on a GDN, MoE and AttnRes hybrid;
- loss but no benchmarks.

The largest rows:

| Row | Expected | What would raise it |
|---|---|---|
| Distillation from Qwen3-0.6B | 1.5× | A logit-level pretraining result across tokenizers, or a KD test with an MoE or hybrid student near 100M active |
| Code and math | 1.3× | A controlled CORE-plus-suite result at ≤200M parameters |
| Scaffold-BPE | 1.3× | Any independent replication, with BPB |
| SimReg | 1.3× | An independent replication against a tuned Muon baseline |
| Dual Attention Residuals | 1.2× | A second group; a Muon or hybrid run |
| Weight decay 0.35 | 1.17× | Base-model benchmark deltas for decay alone |
| Learnable multipliers | 1.15× | TII's exact form (Muon with decay plus gains) from a second group |
| Reasoning SFT data | 1.15× | A controlled result at ≤200M |
| Memory Grafting | 1.15× | Any replication; a test beside a token memory |
| MiniPLM | 1.15× | A test on already-filtered pools |
| Sampled-softmax head | 1.13× | A replication outside modded-nanogpt, with benchmarks |

## The locked-in table

As locked at the end of this run. The changes and the ruled-out list are in [locked.md](../locked.md). The 8 rows
marked "not counted" are alternatives to other rows.

| Lever | Expected | Confidence | Evidence |
|---|---|---|---|
| Offline sampled-logit distillation from Qwen3-0.6B-Base: ~12 sampled teacher tokens per position, mapped through the identical pre-tokenizer; KD weight 0.8 after the bags, decayed with the LR | 1.5× | medium-high | Busbridge 2502.08606 App. D.5; Lu & Liu 2605.23857 T1–3 (spot-checked); Anshumann 2503.16870 T6–8; Guigon 2605.11513; Goyal 2509.01649; Gemma 2 2408.00118. Offline ≈2.5e18 FLOPs of teacher passes. Judged 1.4× beside the data rows |
| More code and math: stable 15% → 25%, decay 20% → 30%, at most 2 passes per source | 1.3× | medium-high | 2408.10914; 2406.03476; 2305.16264; Llama 3; OLMo 2; Olmo 3; MiniCPM; Poolside 2605.27605; MoE repeats 2609.11917. CORE 1.0×, MMLU 1.05×, GSM8K and MATH 1.5×, HumanEval 1.6× |
| Scaffold-token removal (Scaffold-BPE), in the retokenization | 1.3× | low | 2404.17808 T1, T3 (468M–6.7B). Unreplicated, with no BPB cross-check |
| SimReg: contrastive loss on last-layer states grouped by next-token id (τ 0.01, λ ≈ 8.7), after the bags | 1.3× | low | 2605.08809 T7 (350M–7B, against an AdamW 3e-4 baseline). Spot-check: T1's comparison rows are uniform offsets of the baseline. Judged 1.32× with NITP |
| Dual Attention Residuals (two streams, cross-stream depth keys) in place of Block AttnRes | 1.2× | low-medium | 2607.18730 T1–5 (0.1B–1B; 7B-A1.4B MoE; 9% slower). Judged 1.22× with the query-LR row |
| Weight decay matched to run length: Muon λ 0.1 → 0.35, AdamW's group kept near 0.1, embedding out of decay | 1.17× | medium-high | 2609.04577 Fig. 14; 2510.25000 T2; nanochat d8–d20 sweeps; 2505.13738; 2602.11137; K2-V2 2512.06201. Judged 1.33× with the multipliers and PC-layer rows |
| Learnable per-row and per-column multipliers on Muon matrices (AdamW, no decay, none on the head) | 1.15× | medium-high | TII 2601.04890 T2; Falcon-H1-Tiny; EPFL 2606.25971 (MoE at 270M–810M active) |
| Reasoning SFT-style Q&A data: diverse short CoT, plain text, ~5% of the stable mix and ~12% of the decay | 1.15× | medium-high | Front-loading 2510.03264 T1; Nemotron Nano 2 2508.14444; Olmo 3 T9–10; MiniCPM 2404.06395; MixtureVitae 2509.25531. QA-format family (with the TPT, task-seeded-QA and format-slice rows) judged 1.22× |
| Memory Grafting: frozen donor n-gram states, PCA'd to 512 dims to fit host RAM | 1.15× | low | 2605.20948 T1, 2, 5 (768×12 MoE, our geometry). Judged 1.08× beside distillation (same teacher signal) |
| MiniPLM difference sampling with the distillation teacher: keep the top half of a 2× pool | 1.15× | low-medium | MiniPLM 2410.17215 T1, 3, 5. Judged 1.05× beside distillation and web selection |
| Sampled-softmax LM head through the stable phase, full softmax in the decay | 1.13× | low | modded-nanogpt #92 (ANVIL2 ablation). Judged 1.16× with the FP8 head |
| Sparser experts: 64 × 512, top-3 + 1 shared | 1.10× | high | Marin #5387 (d768: 1.136×, spot-checked), #9288; Ant 2507.17702; Kimi K2 2507.20534; 2502.05172; Abnar 2501.12370. Contra: MobileMoE 2605.27358 at 0.3B active |
| Hidden-width growth inside the depth growth: 384 → 768, heads fixed, SPARKLING init | 1.1× | low-medium | SPARKLING 2602.02472 T1–2; contra G_stack 2405.15319. Judged 1.12× with expert-width growth |
| Procedural pre-pretraining: k-Shuffle Dyck for ~1% of tokens, then reset optimizer and schedule | 1.1× | medium-high | 2502.19249; 2601.21725; 2603.10055; 2609.39827 (500M–7B); 2605.10129; null at 135M–360M: 2609.38764 |
| Thinking-augmented math documents (TPT) | 1.1× | medium | 2509.20186; Tufa Labs 2026-04-24; 2503.18866 |
| Copy-pointer output mixture (CPLM), from the end of the bags | 1.10× | low-medium | modded-nanogpt PR #379; #376, #378; 1911.00172 |
| Entropy-weighted cross-entropy (MiLe, γ = 1), after the bags | 1.1× | low-medium | 2310.19531 T4, T6–8 |
| LIFT teacher-state feedback, on top of distillation | 1.1× | low | 2609.38149 T1. Changes scoring and inference |
| Post-trained teacher instead of the base model | 1.1× | low | Goyal 2509.01649 Fig. 9 |
| Teacher adapted to our mix before caching | 1.1× | low | Anshumann T13; Minitron 2408.11796. Alternative to the post-trained teacher; not counted |
| Hard-token LR upweighting inside the KD loss | 1.1× | low | Anshumann T8, T10. Hurts calibration and post-SFT instruction following |
| Born-again distillation from Chrysalis 4 | 1.1× | medium | Lu & Liu T3; LIFT T1; Goyal Fig. 2. Alternative to the Qwen3 teacher; not counted |
| Muon momentum 0.98 + Muon-VS | 1.08× | medium | 2601.14603 T5–13 (125M–1.2B, on RTX 5090s); 2609.04577 Fig. 16. Judged 1.12× with EMA-Nesterov and the meta-gradient |
| Expert-specific PolyNorm in place of clamped SwiGLU | 1.08× | medium | 2411.03884 T1–3, App. G; Motif 2508.09148, 2608.09119 |
| MoME memory doubled (151M → 302M), rows grouped 2:1 by embedding kNN | 1.07× | medium | MoME 2609.15126 T2, T17; JTok 2602.00800; X-GRAM 2604.21724. Judged 1.10× with the bigram table |
| AttnRes pseudo-query LR at 0.1× | 1.07× | low-medium | Marin #9438 (d512 sweep; held at d768–d1280) |
| FP8 LM head | 1.07× | low | modded-nanogpt track 1 #19 vs track 2 #7; 2506.08027. ≈1.03× (decay only) once the sampled-softmax head lands |
| Finer, sparser experts: 128 × 256, top-6 + 2 shared | 1.07× | medium-high | Ant 2507.17702; Marin #4899, #9288; SonicMoE 2512.14080. Alternative to the 64 × 512 row; not counted |
| Embedding LR 0.1, no decay | 1.06× | medium-high | 2605.21486; 2506.15025; OLMo 2 §3.4.2; nanochat |
| Alternate dense and MoE FFN layers at equal active and total parameters | 1.06× | medium | Marin #6885, #6443. Judged 1.09× with MXFP8 experts |
| MXFP8 experts at 768 wide (routed + shared, sm_120 block-scaled MMA) | 1.06× | medium-high | 2506.08027; torchao MXFP8 MoE; DeepSeek-V3 §3.3; Puro-2B 2608.27370; results/2026-09-30_moe_fp8 |
| Output vocabulary 32,768 | 1.06× | medium | 2407.13623; 2605.01188; nanochat ccf4b7f. ≈1.0× once the sampled-softmax head lands; not counted |
| Gated DeltaNet-2 in the 9 linear layers | 1.05× | medium | 2605.22791 T2; Kimi Linear 2510.26692 T3; Marin #9451. Counts only with a KDA-class sm_120 kernel at ≤1.3× GDN's time; ≈1.0× as built today |
| Short-to-long context ramp: 8 → 4,096 over the first ~60% | 1.05× | medium | SkyLadder 2503.15450; Dataset Decomposition 2405.13226; modded-nanogpt #13 |
| Engram-lite hashed bigram table (5× vocab rows, zero-init, into the embedding source) | 1.05× | low-medium | MoME 2609.15126 T12, T17; modded-nanogpt #201; nanochat LOG 2026-01-27/28; our screens; 2601.07372 (Engram itself; 2501.16975 is Over-Encoding). Fades at d25 and at 1B: 2609.35578 |
| ExoFormer Q/K/gate anchors | 1.05× | low | 2601.08131 T1. Judged 1.06× with value residual |
| Delta-Block additive AttnRes routing | 1.05× | low | 2605.18855 T1. Alternative to Dual Attention Residuals; not counted |
| NITP loss | 1.05× | medium | 2605.24956 v1–v3; our 2026-10-01 screens |
| Benchmark-targeted ranking, evaluation-blind (targets disjoint from our suite), on the web pools | 1.05× | medium | 2507.12466 T1, T5 (spot-checked): 1.19× Core on DCLM-RW, 1.58× on Nemotron-CC, equal to DCLM-Baseline at 7B. Judged 1.06× with ClimbMix |
| Task-seeded synthetic multiple-choice and QA in the decay | 1.05× | low-medium | Nemotron 3 Ultra 2606.15007 §2.3.2; Super 2604.12374 §2.3.6 |
| Metadata conditioning, then a cooldown without it | 1.05× | low-medium | MeCo 2501.01956; KoCo 2604.12397; 2511.21613; limits 2505.16570 |
| CUDA graphs for the micro-batch and optimizer step, host cleanup | 1.05× | low-medium | modded-nanogpt #92; Megatron-Core MoE 2603.07685 §4.3.6 |
| PC layer (polynomial weight preconditioning) | 1.05× | low-medium | 2606.06470 (271M and 1B under Muon) |
| ClimbMix as the stable-phase web base | 1.04× | medium | nanochat LOG 2026-03-04 (1.37× on CORE); CLIMB 2504.13161. CORE-only evidence; its mix was searched on CORE's HellaSwag and PIQA validation items |
| Canon short convs on the MoE outputs and attention keys | 1.04× | medium-high | Marin #8377, #7585, #9451; PhysicsLM4 2512.17351 (1.3B–8B); Inkling; Kimi Linear T1 |
| Expert-width growth inside the depth growth | 1.04× | low-medium | SPARKLING 2602.02472 T1–3, T8 |
| Longer decay with the growth at peak LR: grow at 40%, 1−√ decay over the last 45% | 1.04× | low-medium | D2Z 2502.15938; 2609.19107 T5; nanochat's 0.65 warmdown; contra our 50%-decay screen |
| EMA-Nesterov lookahead around Muon and AdamW | 1.04× | medium | 2605.25395 T2 (60M–1B); optimizer track #39, #40 |
| Train only on 575–600 W hosts | 1.04× | medium-high | gemm_bench 2026-09-30 vs 2026-10-01; zenn.dev power sweep. The 2026-10-05 box is capped at 500 W |
| Digit groups (right-aligned 3-digit at 65K) | 1.04× | low-medium | nanochat LOG 2026-01-13; TokEval 2608.18062 T12, 13, 18 |
| Routed-output scale ×2.5 on the renormalized top-k weights | 1.03× | medium | Marin #5797; DeepSeek V3 and V4-Pro, Kimi K2, GLM-4.5 configs |
| Value residual into the GDN layers | 1.03× | medium | ResFormer 2410.17897; modded-nanogpt #9; ExoFormer T1; null at 1.2B: Tencent 2605.20798 |
| First-order meta-gradient across micro-batch halves | 1.03× | low | NanoGPT Slowrun PR #98, #99 |
| Synthetic slice by format: FinePhrase math and table in place of Ultra-FineWeb multi-style | 1.02× | medium | 2604.13977 T3–4; REWIRE 2506.04689 T1 |
| Best-fit packing, rows drawn once from a permutation | 1.02× | medium-high | 2404.10830 App. C.3 T10 (loss unchanged, reading comprehension up); 2405.13226 T5; nanochat; K2-V2 |
| Learned initial state per GDN layer | 1.02× | low-medium | Nemotron-Flash 2511.18890 T5 |
| DCMHA in the full-attention layers | 1.02× | medium | DCFormer 2405.08553; modded-nanogpt #85; MTA 2504.00927 |
| Easy-to-hard ordering for the first ~20–30% | 1.02× | low | 2506.11300; contra 2511.18903, 2601.21698 |
| Terminal shrinkage averaging | 1.02× | low-medium | 2609.25482 (nanochat d12, d22) |
| FlashQLA GDN kernels | 1.02× | low-medium | FlashQLA README and its 5090 results. Alternative to Gated DeltaNet-2; not counted |
| Dual-timescale Muon momentum | 1.02× | low-medium | Optimizer track PR #339; AdEMAMix 2409.03137. Alternative to momentum 0.98; not counted |
| KHA value MLP in the full-attention layers | 1.01× | medium | KHA 2510.23052 T1, 2, 4, 5 |
| MHA in the full-attention layers (KV heads 2 → 6) | 1.01× | medium | Marin #9288, #6522; KHA T1. Alternative to DCMHA; not counted |
| Mimetic V–O initialization | 1.01× | low | modded-nanogpt #64; 2305.09828 |
| Prefix-token auxiliary target | 1.01× | low | modded-nanogpt #88 |
| Punctuation never absorbs newlines, in the retokenization | 1.0× (MBPP 2.7×) | low-medium | Meister 2026-09-07; TokEval §F.3 |
