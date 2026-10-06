# Locked-in multipliers: Chrysalis

Expected compute multipliers at Chrysalis 4's geometry and wall-clock on one RTX 5090. Every /10x run starts from this
table, raises each row toward high confidence on cited evidence, and adds rows. Last run: 2026-10-05
([report](2026-10-05/report.md); full lane reports beside it).

**The METRIC:** benchmark capability per training wall-clock. A row's multiplier is the geometric mean of its compute
multipliers on five numbers, weighted equally: CORE, MMLU, and GSM8K, MATH and HumanEval bits per byte.
- Architecture, optimizer, schedule, objective and kernel rows move all five alike.
- Data rows are weighted per number. Web-data evidence that only moved CORE counts for one fifth.
- Offline teacher and generation compute is stated, not charged to the run.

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

## Changes on 2026-10-05

- **Lowered**
  - Finer, sparser experts: 1.33× → 1.07×. Ant's per-FLOP law holds, but finer experts run 24–31% slower (Marin #4899,
    #9288). The sparser half (64 × 512) is the new top MoE row.
  - Zero-compute experts: 1.05× → 1.0×, dropped. Marin #5409 failed at d768.
  - Peri-LN: 1.05× → 0.9×, dropped. Marin #4993 on a GatedNorm MoE at d768: 0.835×.
  - Value residual: 1.07× → 1.03×. MoME already covers the attention layers.
  - Expert-width growth: 1.1× → 1.04×. Our FFN share is 32% of FLOPs, not SPARKLING's 75%.
  - Canon: 1.08× → 1.04×, confidence medium → medium-high. Our GDN layers already have convs (Marin #9451).
  - Best-fit packing: 1.1× → 1.02×, confidence medium → medium-high. With document masking, loss is unchanged and only
    reading comprehension moves (2404.10830 T10).
- **Raised**
  - Context ramp: 1.02× → 1.05×, confidence low-medium → medium. Apple's replication (2405.13226).
  - Muon momentum 0.98 + Muon-VS: 1.05× → 1.08×, confidence low → medium. 2601.14603 T5–13.
  - Confidence only:
    - weight decay: medium → medium-high (2510.25000; 2602.11137);
    - embedding LR: medium → medium-high (2605.21486; 2506.15025);
    - code and math: medium → medium-high (Llama 3; OLMo 2; Olmo 3; Poolside);
    - Engram: low → low-medium (MoME T12).
- **Spot-checks by the lead**
  - Benchmark-targeted ranking was reported at 1.8×. The paper's evaluation-aware variant Goodharts: it ranks third on
    the 39 held-out tasks (44.2 vs DCLM-Baseline's 46.3, §5.2). Locked instead as the evaluation-blind variant, scored
    on the METRIC.
  - SimReg's confidence went from medium to low. Its Table 1 comparison rows are uniform offsets of the baseline: every
    SimCSE cell at 350M is the baseline plus 0.10.
  - Two data rows were scored on CORE only and were renormalized to the METRIC: ClimbMix 1.15× → 1.04×, and the
    synthetic format slice 1.05× → 1.02×.
- **Added:** 54 rows from the 16 lanes, for 66 in all; 8 are alternatives marked "not counted".

## Held (measured on our runs)

| Lever | Multiplier | Evidence |
|---|---|---|
| Chrysalis over a tuned plain transformer | 1.7× | experiments/speedrun15.sh: 1.79× / 1.58× / 1.73× at 384×6 / 512×8 / 640×10 |
| Chrysalis 4 over Chrysalis 2 | 1.12× | research/11: stable phase 1.07–1.17× |
| Chrysalis 6 over Chrysalis 4: this table's levers as built, stacked (their product here: ~42×) | 1.57× | results/2026-10-06_chrysalis-6: Chrysalis 4's 3.95 h over the time Chrysalis 6 took to reach its final scores, read off Chrysalis 6's checkpoints (mid-decay, so a lower bound). CORE 1.59×, MMLU 1.48×, GSM8K 1.31×, MATH 2.81×, HumanEval 1.10× (bits per byte); 12% of the product's log-gain |

## Checked and ruled out (≤1× on this METRIC; future runs skip these unless new evidence turns up)

- **Architecture**
  - Peri-LN.
  - Zero-compute experts.
  - XSA (Marin #9288, nanochat).
  - DIFF Transformer V2.
  - 2-simplicial attention (no gain below 2B active).
  - MTA (no fast kernel).
  - Parallel attention + MLP (Marin speedrun).
  - LatentMoE at one GPU (Marin #6822).
  - ReLU² or xIELU instead of SwiGLU.
  - Full AttnRes (Marin #5113).
  - Hyper-Connections and mHC on top of AttnRes.
  - nGPT, DyT and Derf with Muon.
- **Tokenizer**
  - Superword tokenizers (SuperBPE, BoundlessBPE): 0.95×.
  - Flat byte models: 0.13×, high.
  - Hierarchical byte models (H-Net, BLT): 0.9×.
  - UnigramLM.
  - A frontier-size vocabulary at 768 wide (131K ≈ 0.85×).
- **Objectives**
  - MTP, re-checked against 2026 lab numbers.
  - TOP, FSP and NextLat.
  - MEAP.
  - Rho-1 and ESLM token selection (slower in wall-clock).
  - CoCoMix.
  - RLP and RPT at 94M active.
  - Online distillation (the teacher's forward pass exceeds our whole step).
  - Deterministic top-K logit caching (biased).
- **Optimizer and schedule**
  - SOAP-Muon in wall-clock.
  - MuonH or Hyperball (an alternative to weight decay; ≈1.0–1.05× at our scale).
  - Schedule-Free+.
  - WSM merging instead of a decay.
  - Souping parallel decays.
  - Batch-size ramps.
  - Multi-stage depth growth.
- **Data**
  - Wikipedia (DCLM T24).
  - Stricter quality thresholds.
  - Nemotron-CC HQ as the web base (≈1.0× on CORE).
  - PreSelect and DCLM-pro.
  - Fully synthetic corpora.
  - Raising the synthetic share above ~33% with DCLM in the mix.
  - In-Context Pretraining packing.
  - Evaluation-aware benchmark targeting (Goodharts; see the spot-checks above).
