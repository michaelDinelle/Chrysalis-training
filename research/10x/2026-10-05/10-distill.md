# 10-distill: distillation and teacher signals (lane report, 2026-10-05)

| Lever | Expected | Confidence | Evidence |
|---|---|---|---|
| Offline sampled-logit distillation from Qwen3-0.6B-Base: ~12 sampled teacher tokens per position (forward KL, τ = 1), mapped onto our vocabulary through the shared pre-tokenizer; KD weight 0.8 from the end of the bag phase, decayed to 0 with the LR | 1.5× | medium-high | Busbridge 2502.08606 (App. D.5 Fig. 33, App. E.4); Lu & Liu 2605.23857 (Tabs. 1–3, 9); Anshumann 2503.16870 (Tabs. 1, 3, 6–8); Guigon 2605.11513 (Tab. 2); LIFT 2609.38149 (Tab. 1, distillation row); Goyal 2509.01649 (Figs. 2, 10); MobileLLM-Pro 2511.06719 (Tab. 12); Peng 2410.16215 (Tabs. 1, 5); Gemma 2 2408.00118 (Tabs. 6–7) |
| MiniPLM difference sampling from the same teacher pass: per source, keep the top half of a 2× pool ranked by [log p_Qwen3(x) − log p_Chrysalis 4(x)] per byte | 1.15× | low-medium | MiniPLM 2410.17215 (Tabs. 1, 3, 5; Figs. 1, 6) |
| LIFT on top of row 1: the teacher's next-token state fed back as an input channel (adds a fusion layer; scoring runs states sequentially) | 1.1× | low | LIFT 2609.38149 (Tab. 1, Fig. 3) |
| Post-trained (instruct/RL) teacher instead of the base model, on top of row 1 | 1.1× | low | Goyal 2509.01649 (Fig. 9) |
| Teacher adapted to our mix before caching (a few billion tokens of continued pretraining), on top of row 1 | 1.1× | low | Anshumann 2503.16870 (Tab. 13); Minitron 2408.11796 (abstract) |
| Hard-token LR upweighting inside the KD loss (CE weight 0.1, 2× LR on the hardest tokens), on top of row 1 | 1.1× | low | Anshumann 2503.16870 (Tabs. 8, 10) |
| Born-again distillation from Chrysalis 4 (same tokenizer, same data). An alternative to row 1, not additive | 1.1× | medium | Lu & Liu 2605.23857 (Tab. 3 diagonal and below); LIFT 2609.38149 (Tab. 1); Goyal 2509.01649 (Fig. 2) |

Locked rows given to this lane: none. Rows added: 7. Raised: 0. Lowered: 0.

**The stack I recommend:** rows 1 and 2, built from one teacher pass. Rows 3–6 are low-confidence increments on row 1.
Rows 4 and 5 conflict: continued pretraining would undo a post-trained teacher's tuning. Row 7 applies only if row 1 is
not taken.

**Offline teacher compute** (the brief: offline compute doesn't count against the run's wall-clock but must be stated).
Rates assume 100–150 TFLOPS of bf16 inference on one 5090.
- Row 1 alone: Qwen3-0.6B forward over the 1.52B post-bag positions. That is ≈1.66 GFLOPs per token (1.19 matmul + 0.47
  attention at 4K context), so ≈2.5e18 FLOPs, 1.6× the run's 1.55e18: about 5–7 GPU-hours.
- Rows 1 + 2: one Qwen3-0.6B pass over a 2× pool of all training text (2 × 4.56B text tokens) ≈ 1.5e19 FLOPs, about
  28–42 GPU-hours. Plus Chrysalis 4 scoring the same pool: ≈0.3 GFLOPs per token, ≈2.7e18 FLOPs.
- Row 5: continued pretraining of Qwen3-0.6B on ~2B tokens ≈ 7e18 FLOPs.
- Row 7: Chrysalis 4 forward over 1.52B positions ≈ 4.6e17 FLOPs.

**Target numbers used** (from the repo and the other lane reports):
- A training step costs ≈0.70 GFLOPs per position in the 8-layer phase and ≈0.90 in the 12-layer phase (08-schedules,
  06-tokenizer). The LM head is 302M of that (6 × 768 × 65,536). The whole run averages 0.82 GFLOPs per position
  (1.55e18 / 1.9e9).
- Throughput: 117.7k–162.0k positions/s (research/12).
- Bags occupy the first 20% of steps and read 3.04B text tokens. The remaining 80% are 1.52B single-token positions.

---

## 1. Offline sampled-logit distillation (new)

### Settings

- **Teacher: Qwen3-0.6B-Base.**
  - 0.6B parameters (0.44B non-embedding), 28 layers, 36T tokens, Apache-2.0 (model card).
  - 2505.09388 Table 8: MMLU 52.81, GSM8K 59.59, MATH 32.44, EvalPlus 36.23, MBPP 36.60.
  - Why this size and not a bigger one: see "Teacher choice" below.
- **Targets.**
  - Per position, draw ~50 samples from the teacher's τ = 1 next-token distribution. That leaves ≈12 unique tokens with
    counts (Anshumann's Random Sampling KD, §4).
  - Map them onto our IDs (see "Mapping onto our vocabulary") and store a uint16 ID plus a uint8 count per slot.
  - 12 slots cost 36 B per position, 55 GB for 1.52B positions.
- **Loss.**
  - One weighted multi-label cross-entropy per position, with target w = (1 − α)·onehot(y) + α·t̂, where t̂ is the mapped
    sampled distribution.
  - That equals (1 − α)·CE + α·KL(t̂ ‖ p_student) plus a constant, so the fused head kernel computes it in one pass.
- **Schedule (Peng's WSD-α, paired with the WSD LR).**
  - α = 0 during the bag phase.
  - Ramp to 0.8 over ~1–2% of steps, and hold through the stable phase and the depth growth.
  - Decay α to 0 with the LR's decay shape over the final 25%, so the decay mix ends on plain CE.
  - 0.8 is the middle of the optima for strong teachers: Lu & Liu Table 2's best α is 0.5–0.8; Peng's best constant is 0.9.
- **Temperature τ = 1.** Busbridge App. G.2 found it "produces the best performing students". Lu & Liu use τ = 1, and Peng
  Table 2 is flat for τ ≤ 2.

### Evidence: verbatim numbers, locations, what was held equal

**Busbridge et al., Apple, ICML 2025 (2502.08606).**
- **Setup.**
  - Students 143M–12.6B and teachers 198M–7.75B, trained on "a few billion to 512B tokens" of the English C4 corpus.
  - Same tokenizer; pure distillation (λ = 1), τ = 1 (§4.1).
- **§1:** distillation is more efficient than supervised learning "if both of the following are true":
  - the student's compute or tokens stay below a size-dependent threshold;
  - "A teacher already exists".
- **App. D.5, Fig. 33.** Compute needed to reach the same student cross-entropy, distillation over supervised. In the
  "best case" (teacher cost excluded), the ratio is ≈0.6 for students of 300M, 500M and 1B, everywhere except near each
  student's asymptote (read from the figure). Fig. 34's data ratio is ≈0.6–0.65.
- **App. E.4:** the 198M student "has all observed data below the dashed line": every distillation beat supervised
  training at 20 tokens per parameter.
- **App. E.1, Fig. 35:** distilled and supervised students follow the same curve from cross-entropy to downstream score,
  so cross-entropy gains carry to benchmarks.
- **Held equal:** student FLOPs. The teacher is free in the best case, which matches our offline accounting.
- **Normalization:** our run sits near compute-optimal (≈20 tokens per active parameter), where the ratio is ≈0.6.
  **≈1.6×.**

**Lu & Liu, Princeton (2605.23857, 2026-05-22).**
- **Setup.**
  - Llama 3 architectures of 0.7B, 1.7B, 3.8B and 8.0B with a 128,256-token vocabulary (App. B, Table 4), trained on
    FineWeb-Edu.
  - Teachers trained on 10–300B tokens; students on 50B. Frozen teacher, "a temperature of τ = 1", α ∈ {0.2, 0.4, 0.5,
    0.6, 0.8, 1.0} (§3.2). 15 downstream tasks.
- **Table 1.**
  - 1.7B student baseline at 50B tokens: in-domain perplexity 12.2, out-of-distribution perplexity 15.7, downstream 40.1%.
  - 1.7B trained on 80B: 11.5 / 14.5 / 41.9%. On 100B: 11.2 / 13.9 / 41.9%.
- **Table 2** (1.7B student, best α per metric):
  - in-domain +4.3% (3.8B teacher on 300B tokens, α 0.8);
  - out-of-distribution +8.9% (8.0B on 100B);
  - downstream +4.3% (8.0B on 30B, and 1.7B on 300B).
- **Table 3** (teacher and student both at 50B tokens):
  - 0.7B student: in-domain +2.8% (8.0B teacher), downstream +2.7% (3.8B teacher, α 1.0).
  - Same-size teacher, downstream: +1.3%, +1.5%, +2.8% and +3.1% at 0.7B, 1.7B, 3.8B and 8.0B.
- **Table 9** (300B tokens, α = 0.2 only): downstream +1.0% (1.7B teacher), +3.4% (3.8B), +3.1% (8.0B). Gains persist at
  176 tokens per parameter.
- **Finding 2** ("Stronger teachers do not guarantee better distillation"). At 300B tokens, downstream ranks
  1.7B (+4.3%) > 3.8B (+3.5%) > 8.0B (+2.8%).
- **App. I:** the gains concentrate on hard tokens: ~4–12% at baseline entropy H ≥ 8 against ~0–1% at H < 2. That is not
  what label smoothing would do.
- **Held equal:** student tokens, data order and seed. The teacher is not charged.
- **Normalization:** interpolating Table 1's 1.7B models,
  - in-domain +4.3% (12.2 → 11.7) matches ~75B tokens: **1.5×**;
  - downstream +4.3% (40.1 → 41.8) matches ~80B: **1.6×**;
  - out-of-distribution +8.9% (15.7 → 14.3) matches ~90B: **1.8×**;
  - the 0.7B student's in-domain +2.8% (14.9 → 14.5) matches ~65B: **1.3×**. Its teachers were trained on only 50B.

**Anshumann et al., Samsung Research, ACL 2025 oral (2503.16870).**
- **Setup:** 300M student, a "well pre-trained 3B teacher", 10B tokens of web data (1.5× Chinchilla, §6.1), offline
  sparse logits.
- **Table 1** (LM loss): CE 2.81. Top-K: K = 12 gives 2.87, K = 50 gives 2.80, K = 300 gives 2.76. Full distillation 2.75.
- **Table 3:** sampled targets with 12 unique tokens point the gradient 4° from full distillation's, with norm ratio 1.0.
  Top-12 is 58° off, at norm ratio 2.4.
- **Table 6** (Random Sampling KD): 12.1 unique tokens give loss 2.75 and 0-shot 43.0. CE gives 2.81 / 40.4, and full
  distillation 2.75 / 42.1.
- **Table 7** (100B tokens, "16x Chinchilla-optimal"): CE 2.48 / 45.0; sampled KD 2.48 / 46.2.
- **Table 8** (Llama-3-8B → 3B, FineWeb-Edu, 100B tokens): CE 2.37 / 55.6; sampled KD (12) 2.35 / 57.5; full
  distillation 2.34 / 57.5.
- **Fig. 4:** the 0-shot gain grows with student size, ≈+0.3, +1.0, +1.4 and +1.85 points at 100M, 300M, 1B and 3B (read
  from the figure).
- **Table 5:** "17 bits for Vocabulary IDs, and 7 bits for probabilities, totaling 24 bits (3 bytes)" per stored token.
- **Held equal:** tokens.
- **Normalization:** take CE losses of 2.81 at 10B and 2.48 at 100B, fit a power law in D through them, and use any
  irreducible loss from 1.5 to 1.8. The distilled 2.75 then sits at **≈1.45×** the tokens.

**Guigon, Dixon & Sander (2605.11513, 2026-05-12).**
- **Setup:**
  - Teacher: a 3.4B Gemma 3-architecture model trained on 106B tokens with a shared 32K SentencePiece vocabulary.
  - Students: 123M and 735M, on the English C4 corpus, trained long: 108B tokens (OT54) and 168B tokens (OT12).
  - Offline top-128 logits; compute-matched (the teacher's logits are precomputed).
- **Table 2** (best configurations, 123M / 735M):
  - C4 log-perplexity: NLL 3.063 / 2.639, KD 3.005 / 2.609.
  - Error rates, NLL → KD:
    - HellaSwag .644/.440 → .622/.428;
    - PIQA .338/.261 → .321/.256;
    - ARC-E .529/.416 → .505/.402;
    - WinoGrande .440/.423 → .433/.407;
    - LAMBADA .527/.445 → .513/.423.
- **p. 8:** at 123M, "roughly half of the KD runs fail to beat NLL on C4 perplexity", but KD beats NLL downstream "on
  nearly all evaluation points".
- **Use here:** no conversion to tokens at our regime. It shows that a 123M student, about our active size, gains on
  every benchmark from offline top-k logits.

**LIFT, Tirosh, Amos & Geva (2609.38149, 2026-09-29), Table 1's distillation row.**
- **Setup:** OLMo 2 architecture, students trained on 5× Chinchilla tokens. The teacher is the same size, trained on
  10× Chinchilla. Same tokenizer.

  | Scale | PPL: Transformer → distillation | MC %: Transformer → distillation | Compute-matched Transformer (tokens, PPL, MC) |
  |---|---|---|---|
  | 135M | 32.43 → 31.77 | 38.1 → 39.1 | 19.3B (1.44×), 31.04, 39.5 |
  | 350M | 25.15 → 24.52 | 43.2 → 44.5 | 49.9B (1.43×), 24.32, 44.1 |
  | 1B | 19.79 → 19.40 | 50.5 → 52.0 | 152.4B (1.42×), 19.17, 51.6 |

- **Normalization:**
  - Distillation recovers 47–76% of the perplexity gain that 1.42–1.44× more tokens buy: **≈1.2–1.3×**.
  - On MC it matches or beats the 1.43× Transformer at 350M and 1B: **≥1.4×**.
  - This teacher is weak (same size, 2× the student's data), so it is a floor for a 36T-token teacher.

**Goyal, Lopez-Paz & Ahuja (2509.01649).**
- **Setup:** 1B students. Teachers: Llama-3.1-8B base (with 125B-token students), and an 8B model trained on the same
  1T tokens (the "IsoData" setup).
- **Fig. 2 (IsoData):** distilled beats standard on HellaSwag, Natural Questions, MBPP and the all-task average at 125B,
  500B and 1T tokens. At 125B the average is ≈38 against ≈35, which standard training reaches near 300B: **≈2–2.5×** (read
  from the figure).
- **Fig. 10:** sampled top-k targets with k = 1 already beat standard pretraining, and k ∈ {128, 256, 1024, All} beat k = 1,
  with "no consistent trend" among them.
- **Fig. 3:** distillation helped in-context tasks at 125B and 500B tokens. It fell behind on needle-in-a-haystack and
  counterfactual QA only at 1T tokens (IsoData).

**MobileLLM-Pro, Meta (2511.06719).**
- Table 12: CE 49.31 against logit KD from Llama 4-Scout 53.74 (average).
- FLOP-aligned: "reducing the number of training steps for the KD model candidate" to pay for the teacher's forward
  pass.
- 1B student, distilled from the full 202,048-entry logits.

**Peng et al., Tsinghua/Zhipu, ACL 2025 (2410.16215).**
- **Setup:** 1.9B student, GLM-4-9B teacher, 100B tokens, offline top-0.95-p / top-100 logits ("about 15 TB", §3.1).
- **Table 1** (pure KD): average 37.7 → 38.3 (+1.6%).
- **Table 5** (all under the WSD LR): no KD 38.2; pure KD 39.6; WSD-α 40.7.
- **Fig. 4:** the 330M student loses with 9B and 32B teachers in the vanilla configuration. Larger students gain more.
- **Fig. 5:** the 1.9B and 3.8B KD students stay ahead at every checkpoint through 500B tokens.

**Gemma 2 (2408.00118, §5).**
- Table 6: 2B on 500B tokens ("10× more than the compute-optimal number"). From scratch 60.3; distilled from a 7B
  teacher 67.7 (average of 3 benchmarks).
- Table 7, validation perplexity: 200M 23 → 21, 400M 19 → 17, 1B 17 → 15.

**Gemma 3 (2503.19786).**
- §2.2: "We sample 256 logits per token, weighted by teacher probabilities", with the rest set to zero and the remainder
  renormalized.
- §5.4, Fig. 8: below ≈30B training tokens a smaller teacher is slightly better (Δ perplexity ≈ +0.0015). The ordering
  reverses for longer training (≈ −0.007 near 300B).

**Industrial practice, without ablations:**
- **Llama 3.2 1B/3B (Meta blog):** "logits from the Llama 3.1 8B and 70B models" served "as token-level targets".
- **Llama 4 Maverick (Meta blog),** an MoE with 17B active parameters and 128 experts: codistilled from Behemoth with a
  loss that "dynamically weights the soft and hard targets".
- **LFM2 (2511.23404):** decoupled top-32 KD from LFM1-7B throughout 10–12T tokens of pretraining, on hybrid students.
- **AFM 2024 (2407.21075):** teacher top-1 labels at weight 0.9: "boosts MMLU and GSM8K by about 5% and 3%".
- **AFM 2025 (2507.13575):** KD in the last 10% of tokens (about 1.4T) from a sparse-upcycled MoE teacher.

### Normalized multiplier for the target

| Source | Student, tokens per parameter | Metric | Token-equivalent |
|---|---|---|---|
| Busbridge, App. D.5 | 300M–1B, near compute-optimal | cross-entropy | ≈1.6× |
| Lu & Liu, Tabs. 1–2 | 1.7B, 29 | in-domain ppl / downstream / OOD | 1.5× / 1.6× / 1.8× |
| Lu & Liu, Tab. 3 | 0.7B, 71 (teachers on 50B tokens only) | in-domain ppl | 1.3× |
| Anshumann, Tabs. 6–7 | 300M, 33 | LM loss | ≈1.45× |
| LIFT, distillation row | 135M–1B, 100 (weak teacher) | PPL / MC | 1.2–1.3× / ≥1.4× |
| Goyal, Fig. 2 | 1B, 125 | task average | ≈2–2.5× |

The central estimate is **1.5×**. Downstream equivalents run at or above the loss equivalents (Lu & Liu, Goyal,
Anshumann's 0-shot).

Training overhead on the 5090 is ≈0–2%:
- Offline targets add no teacher FLOPs to the step.
- Twelve logit gathers per position are ≈18k FLOPs, against the head's 100M forward.
- The loader reads 36 B per position, ≈6 MB/s at 162k positions/s.
- Anshumann's ~10% (Table 4) came from their unfused full-vocabulary loss, which our fused head kernel avoids.

So the multiplier on the METRIC is the token-equivalent.

### Replications, and where distillation failed

- **Gains:** at least 9 independent groups (Apple, Princeton, Samsung, Google-affiliated, Tel Aviv, Meta FAIR, Meta
  MobileLLM, Zhipu/Tsinghua, Google Gemma), students from 123M to 8B, all with benchmarks moved.
- **Failure cases:**
  - Peng Fig. 4: a 330M student with biased top-p/top-k targets at α = 1, at 300 tokens per parameter.
  - Anshumann Table 13: an unadapted 8B teacher gave a 300M student only +0.1 at 0-shot. Row 5 covers this.
  - Guigon: half of the 123M runs lost on perplexity; downstream still won.
  - Lu & Liu Table 5: weak teachers at α = 1 hurt, e.g. 0.7B trained on 10B tokens: −8.6% downstream.
  - Busbridge §5.1: "Supervised learning always outperforms distillation given enough student compute or tokens".
  - Goyal Fig. 3: in-context tasks fell behind at 1T tokens (IsoData).
- **Applicability to row 1:** none of these conditions holds for its settings (unbiased sampled targets, α < 1 with a
  strong teacher, ≈20 tokens per active parameter), with one exception: the small-student risk. Busbridge's 198M and
  Guigon's 123M results address it.

### Mechanism at our scale

- **A better target than one sample.** A one-hot label is one sample from p(· | context). The teacher's conditional
  replaces it with a low-variance estimate.
  - Goyal Prop. 1 (bigram sandbox): the sample complexity for high-entropy rows falls from roughly k² log k to k log k.
  - Lu & Liu App. I: gains sit on the hard tokens.
- **Knowledge we can't otherwise reach.** The teacher saw 36T tokens; we train on 1.9B positions. Its conditionals carry
  knowledge from text this run never sees, which is the point for CORE and MMLU.
- **Compute and memory:**
  - No extra teacher FLOPs during training.
  - About 10 MB of targets per step on the GPU.
  - 55 GB on disk (12 slots).
- **Interactions with what we already have:**
  - The fused LM head already takes several labels per position, for superposition's bags. Arbitrary weights generalize
    that.
  - Logit softcap: unaffected.
  - MoE, MoME, AttnRes and depth growth: untouched. Llama 4 Maverick is an MoE student distilled this way.
  - WSD: α decays with the LR, so the PDF/math/code/QA decay ends on plain CE.
  - Bags stay plain CE (see "Considered and dropped", item 11).

### Teacher choice: signal per teacher FLOP

| Teacher | Params (non-embedding) | Training tokens | MMLU / GSM8K (base) | Forward GFLOPs per token at 4K | Pre-tokenizer vs ours |
|---|---|---|---|---|---|
| **Qwen3-0.6B-Base** | 0.6B (0.44B) | 36T | 52.81 / 59.59 | ≈1.7 | identical |
| Qwen3-1.7B-Base | 1.7B (1.4B) | 36T | 62.63 / 75.44 | ≈3.9 | identical |
| Qwen3-4B-Base | 4.0B (3.6B) | 36T | 72.99 / 87.79 | ≈9 | identical |
| Qwen3.5-2B-Base | ≈2B (24 layers, hidden 2048, 3:1 GDN + gated attention) | not stated | not in the card | ≈4 | 248,320-token vocabulary; regex unverified |
| Chrysalis 4 | 0.72B total, 94M active | 1.9B positions | CORE 0.18 | ≈0.3 | ours |

**Why 0.6B rather than a bigger teacher.** For small students the evidence says to stop short of the strongest teacher:
- **Capacity gap:**
  - Busbridge: there is an optimal teacher loss, and past it the student gets worse. App. D.4.8, Fig. 32: the best-case
    optimal teacher for a 300M student is a Chinchilla-trained model of about 3–5B (read from the figure).
  - Zhang et al. 2311.07052 §3.5: "𝕋⋆ ≈ 2.498·𝕊 − 11.498 ≈ 2.5·𝕊".
  - Gemma 3 §5.4: below ≈30B tokens, the smaller teacher is slightly better.
  - LIFT §5.1: "stronger teachers, either larger or trained for much longer, change the results only marginally".
- **Placing the candidates on that scale.** Chinchilla's fitted loss (Hoffmann et al. 2022, approach 3: 1.69 +
  406.4/N^0.34 + 410.7/D^0.28) puts Qwen3-0.6B on 36T tokens (2.18) at the level of a compute-optimal ≈7B model, and
  Qwen3-1.7B (2.05) at ≈15–20B. Qwen3's curated data make both stronger than this suggests.
- **Our student's place on it.** Its effective dense size lies between its 94M active and 0.72B total parameters, so
  Qwen3-0.6B is close to Busbridge's optimum and to the 2.5× rule. Qwen3-1.7B is past the optimum, though Lu & Liu make
  the penalty mild: 8.0B → 1.7B gave +3.2% against the best +3.4% (Fig. 1).
- **Teacher compute:** 0.6B also costs 2.3× fewer offline FLOPs than 1.7B.

### Mapping onto our vocabulary (the cross-tokenizer choice)

**The pre-tokenizers are identical.**
- Qwen3's pre-tokenizer is a Split regex,
  `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`,
  with "Isolated" behavior, then ByteLevel with add_prefix_space = false and use_regex = false. That is from the
  Qwen3-1.7B-Base tokenizer.json, verified.
- It is character for character our `SPLIT` in prep/data.py:30, with the same ByteLevel settings.
- So every pre-token boundary is a token boundary for both tokenizers. The two differ only inside a pre-token, where each
  vocabulary has merges the other lacks.

**The rule, built once as a table from 151,669 teacher IDs to our token sequences:**
- **Our boundary is also a teacher boundary:** P_ours(s) = Σ_v P_T(v) · 1[first token of ours(v) = s], over the sampled v.
  - Exact when ours(v) begins our tokenization of the pre-token.
  - Otherwise a first-token approximation.
- **Our boundary is inside the realized teacher token u, after our prefix π:**
  P_ours(s | π) = Σ_{v starting with π} P_T(v) · 1[our next token after π in v = s] / Σ_{v starting with π} P_T(v).
  - Exact within the sampled support.
  - If the support is empty, that position takes plain CE.
- **Our token spans several teacher tokens:** only the realized continuation's probability is exact. Use plain CE there.
- **The aligned fraction is unmeasured.** It is a deterministic property of the two tokenizers on our data, and prep
  computes it when it builds the targets.

**Interplay with 06-tokenizer's proposed retokenization.**
- **V = 32,768 helps:** our tokens become finer than Qwen's, so more positions fall inside teacher tokens, the exact case.
- **Dropping newlines from the punctuation clause is harmless:** our tokens only get finer there.
- **`\p{N}{1,2}` digit groups make two-digit targets approximate.** They are a few percent of tokens, more in math.
- **SuperBPE would break the mapping** (06 already says don't adopt it).
- **Order of work:** build the targets after the tokenizer is fixed, on the exact packed rows. The teacher must see the
  same per-document context as the student.

**Options not chosen:**
- **Adopting Qwen3's full 151,669-token vocabulary.** The head grows to 6 × 768 × 151,669 = 699M FLOPs per position
  against 302M. Each position then costs ×1.57 in the 8-layer phase and ×1.44 in the 12-layer phase, which eats most of
  the gain. MoME's per-token rows also grow ×2.3.
- **Truncating Qwen3's BPE by merge rank to our vocabulary size** (the subset regime, 2512.14954).
  - Exact: "exact likelihoods" with "O(1) model evaluations per token". In its vocabulary-trimming table, Qwen2.5-1.5B
    trimmed to 32K reaches GSM8K 63.0 against 60.2, with ≈12% less memory.
  - Against it: our merges would follow Qwen's multilingual order, the compression loss on our mix is unmeasured, and the
    regex would be frozen against 06's digit and newline rows.
  - The identical pre-tokenizer already makes the mapping nearly exact. Listed so the lead can weigh it against 06.
- **ALM, ULD, DSKD, BLD, X-Token, DVLM** (2503.20083, 2604.07466, 2605.21699, 2609.33816). All are post-training or
  on-policy, with no pretraining evidence. ALM matches only binarized chunk likelihoods (49.0 against SFT's 47.7 on
  GSM8K/MATH, 8B → 2B), and adds ≈25% TFLOPS online (its Table 4).

### Compute, memory and engineering

- **Offline:**
  - A teacher pass on the box: HF/vLLM forward plus a sampler.
  - The ID-mapping table.
  - Target shards aligned to our token stream.
  - ≈2.5e18 FLOPs.
- **Training:**
  - The loader gains an aligned target-shard reader.
  - The head kernel generalizes its multi-label path to arbitrary weights, with a PyTorch reference and a numerics test.
  - The α schedule.
  - Engineering effort is small to medium; the multi-label kernel path already exists.
  - Memory: +~10 MB per step.

### Overlaps

- **08-schedules (superposition):** both front-load learning. KD starts after the bags, but the two likely combine to
  less than their product.
- **09-objectives:** Rho-1 token weighting overlaps (KD's gain already lands on high-entropy tokens). Label smoothing and
  soft targets are subsumed. NITP is independent of the next-token target.
- **11-data-web and 12-data-reason:** KD partly denoises data. Peng: the teacher does "implicit noise filtering"; Goyal:
  even k = 1 beats standard pretraining. Cleaner data leaves less for it to fix.
- **05-memory:** memory tables seeded from a donor model are a second teacher channel. Qwen3-0.6B could serve as both
  donor and teacher.
- **13-kernels:** whichever head wins (fused LCE, CCE, an FP8 head) must take ~12 weighted labels per position. A
  sampled-softmax head would interact with soft targets.

### What keeps it below high

- **No pretraining study distills across tokenizers at the logit level.** The identical pre-tokenizer limits the
  approximation to positions inside pre-tokens.
- **No direct test** with an MoE student at ~94M active, with GDN, or next to superposition and MoME. Busbridge's 198M,
  Guigon's 123M and Llama 4 Maverick's MoE student cover the parts separately.

---

## 2. MiniPLM difference sampling (new)

### Settings

- The same teacher pass computes log p_T(x) for every document in a 2× candidate pool per source.
- Chrysalis 4 computes log p_ref(x) for the same documents.
- Score r(x) = (log p_T(x) − log p_ref(x)) / bytes(x), and keep the top half per source (MiniPLM's α = 0.5). Mix weights
  are unchanged and no document repeats.
- **Chrysalis 4 plays MiniPLM's reference.** MiniPLM's reference is "a 104M reference LM trained on 5B tokens" sampled
  uniformly from the corpus (§3.1). Chrysalis 4 is 94M active, trained on 1.9B positions of our sources.
- **No shared tokenizer is needed.** A document's total log-likelihood is a property of its bytes. MiniPLM itself distilled
  across families (§2.5, Table 3).

### Evidence

MiniPLM, Tsinghua CoAI and WeChat AI, ICLR 2025 (2410.17215).

- **Setup:** Qwen-1.5 1.8B teacher; students of 200M, 500M and 1.2B on 50B tokens of the Pile (§3.1).
- **Table 1** (average of 9 zero-shot tasks, at 200M / 500M / 1.2B):

  | Method | 200M | 500M | 1.2B |
  |---|---|---|---|
  | No KD | 39.9 | 43.2 | 44.9 |
  | Vanilla KD (online, training FLOPs matched, teacher charged) | 39.9 | 43.6 | 45.4 |
  | MiniPLM | 41.3 | 44.8 | 46.6 |

- **Fig. 1(a):** MiniPLM matches vanilla KD with "2.2x" less compute at 500M.
- **Table 3** (across model families): a Llama3.1 212M student goes 41.0 → 41.8 (loss 3.52 → 3.43); a Mamba 140M student
  goes 41.6 → 42.6 (3.24 → 3.15).
- **Table 5** (MiniPLM plus vanilla KD): 40.7 / 44.9 / 48.1, against MiniPLM's 41.3 / 44.8 / 46.6. The two stack at 500M
  and 1.2B, not at 200M.
- **Fig. 6:** for a 200M student, a 500M teacher scored best. The 1.8B and 4B teachers did slightly worse, and 300M worse.
- **§3.4:** in the data-limited setting it "reduces the pre-training data requirement by 2.4 times".
- **Held equal:** training FLOPs; selection is offline. The baseline samples the Pile uniformly.

### Normalization to the target

- **What difference sampling does on the Pile:**
  - drops noise (teacher below the reference);
  - down-samples easy, common text;
  - up-samples hard text the teacher knows.
- **What our pools already do:** they are quality-filtered (DCLM-baseline, Essential-Web HQ, FinePDFs-Edu, FinePhrase,
  UltraData), which covers the first effect and part of the second.
- **The estimate:** 1.15× is a first-principles guess at what remains on filtered pools. No filtered-corpus measurement
  exists. The Pile result, ≈2.2× against KD and more against no KD, is the ceiling.

### Mechanism and cost

- **Mechanism:** this is sequence-level teacher signal. It needs no token alignment and is free at training time.
- **Offline:**
  - The teacher pass over 2 × 4.56B tokens: ≈1.5e19 FLOPs. It also produces row 1's targets for the selected documents.
  - Chrysalis 4 scoring: ≈2.7e18 FLOPs.
  - Pools twice the size per source.

### Overlaps and below high

- **Overlaps:**
  - Lanes 11 and 12 (quality filtering and model-based selection).
  - Row 1 (same teacher).
  - Chrysalis 4's own training documents would score high under p_ref and drop out. That is harmless.
- **Below high:** one group, no independent replication found (searched), and no test on filtered corpora.

---

## 3. LIFT: teacher-state feedback (new, low)

**Source:** Tirosh, Amos & Geva (2609.38149, 2026-09-29).

**Setup:**
- OLMo 2 architecture; same-size teachers trained on 10× Chinchilla; students on 5× Chinchilla.
- The input-side state is the teacher's top-k (k = 1024) next-token distribution at τ = 1.5, "projected through the token
  embedding matrix".
- A state-alignment KD term trains the model to predict the next state. In the last 10% of training, the model adapts
  to its own states using 1–2 extra forward passes.

**Table 1, LIFT against the distillation row at matched tokens:**

| Scale | PPL: distillation → LIFT | MC %: distillation → LIFT | RC BPB: distillation → LIFT |
|---|---|---|---|
| 135M | 31.77 → 30.65 | 39.1 → 39.4 | 1.089 → 1.078 |
| 350M | 24.52 → 23.82 | 44.5 → 45.0 | 0.932 → 0.921 |
| 1B | 19.40 → 18.81 | 52.0 → 52.5 | 0.781 → 0.772 |

**Fig. 3b:** against the plain Transformer, LIFT's token advantage grows from 1.3× to 1.6× (135M), 1.8× to 2.1× (350M)
and 1.6× to 2.0× (1B).

**Normalization:**
- Over distillation, LIFT is worth ≈1.15–1.2× tokens on MC and RC (scaled against the Transformer's own 1.42–1.44× token
  step) and ≈1.4× on perplexity.
- Its overheads cost ≈5% of the wall-clock: the fusion layer (≈11d² weights, ~6.5M at d = 768) and the extra passes in
  the adaptation phase.
- Net: **≈1.1×** on top of row 1.

**Cost and fit:**
- **Storage:** k = 1024 states are ~3 KB per position, ~4.6 TB for 1.52B positions. A 12-sample version is untested.
- **Scoring changes:** CORE must run states sequentially or by iterative refinement, because "LIFT w/o states" scores
  like a plain Transformer. That changes eval/core.py, serve.py and the Metal kernels.
- **Overlap with GDN:** our GDN layers already carry state across positions.

**Below high:** a single group, six days old, dense OLMo 2 only, no GDN or MoE, and a change to the scoring and
inference stack.

---

## 4. Post-trained teacher instead of base (new, low)

**Source:** Goyal et al. (2509.01649), Fig. 9.
- 1B students distilled from Llama-3.1-8B in three versions: base, instruct and RL-trained.
- Student scores by teacher, base / instruct / RL:
  - ARC-C 0.385 / 0.412 / 0.424;
  - TriviaQA 0.256 / 0.276 / 0.285;
  - HellaSwag 0.465 / 0.467 / 0.471;
  - SQuAD 0.534 / 0.530 / 0.529;
  - GSM8K pass@16 0.270 / 0.296 / 0.321;
  - MATH500 pass@16 0.122 / 0.158 / 0.188.
- §5.3: the RL teacher "consistently yields the best student", which "surprised us as well".

**Normalization:** on CORE-like tasks, ARC-C +3.9, TriviaQA +2.9 and HellaSwag +0.6 points (SQuAD −0.5) add about a third
to a half of KD's own gain on those tasks: **≈1.1×** on top of row 1.

**For our teacher:** the post-trained Qwen3-0.6B. Its distribution on raw web text, outside the chat template, is
untested.

**Below high:** one group, one teacher family, one student size. It conflicts with row 5.

---

## 5. Teacher adapted to our mix (new, low)

**Evidence:**
- **Anshumann (2503.16870), Table 13:** Llama-3-8B teaching a 300M student on FineWeb-Edu.
  - CE: 2.99 / 40.1.
  - KD without adaptation: 2.98 / 40.2.
  - KD after "teacher adaptation for 50B tokens": 2.96 / 41.1.
- **Minitron (2408.11796), abstract:** "it is beneficial to slightly fine-tune teacher models on the distillation dataset".
  That is in the pruned-student recovery setting.

**Counter-evidence:** off-the-shelf teachers worked well elsewhere: Goyal (Llama-3.1-8B → 1B) and MobileLLM-Pro
(Llama 4-Scout → 1B). Qwen3's mix (web, code, STEM, books, synthetic) overlaps ours.

**Normalization:** adaptation lifted the 300M student's 0-shot from +0.1 to +1.0. That is about 35% of the +2.6 a
same-data teacher gave at that size (Table 6, different data). **≈1.1×** on top of row 1.

**Offline cost:** continued pretraining on ~2B tokens of our mix ≈ 7e18 FLOPs.

**Below high:** one controlled comparison, and contrary results with other teachers.

---

## 6. Hard-token LR upweighting inside KD (new, low)

**Evidence: Anshumann (2503.16870).**
- **Table 10:** with "CE Weight α" 0.1 and "LR Ratio" 2.0 for "Hard" tokens (by teacher-confidence percentile, average LR
  constant), the student closes 125% of the gap between CE and full distillation, against 100% for plain sampled KD
  (300M student, 8B teacher, 10B tokens).
- **Table 8 (3B student):**
  - LM loss 2.35 → 2.32;
  - 0-shot 57.5 → 57.9;
  - post-SFT instruction following 59.4 → 59.1;
  - calibration error (ECE) 0.2 → 1.7.
- **Caveats:** the model is "under-confident", and it "negatively impacts downstream fine-tuning".

**Normalization:** a 25% larger loss gain on a 1.5× lever gives 1.5^1.25 / 1.5 ≈ **1.1×**.

**Cost and risk:** it costs nothing extra. It does hurt calibration, which matters for the RLVR post-training plan.

**Overlap:** 09-objectives (token weighting).

**Below high:** one group, two sizes, and a post-training downside.

---

## 7. Born-again distillation from Chrysalis 4 (new, alternative to row 1)

**What it offers:** an exact tokenizer and exactly our data distribution, so no mapping and no adaptation. The teacher
pass is ≈4.6e17 FLOPs.

**Evidence:**
- **Same-size teachers help.**
  - Lu & Liu Table 3, downstream: +1.3%, +1.5%, +2.8% and +3.1% at 0.7B, 1.7B, 3.8B and 8.0B.
  - LIFT's distillation row (a same-size teacher with 2× the tokens): ≈1.2–1.3× perplexity, ≥1.4× MC.
  - Goyal's IsoData teacher saw the same data as its student and still helped.
- **But this teacher is weaker than its student.** Chrysalis 6 stacks many levers at Chrysalis 4's compute, so this is
  weak-to-strong distillation, which Lu & Liu's below-diagonal cells show is small and mixed:
  - Table 2: a 0.7B teacher trained on 50B tokens gave a 1.7B student +0.7% downstream.
  - Table 3: −0.3% to +1.8%.

**Expected:** **1.1×**, with low α (Lu & Liu: weaker teachers want α ≈ 0.2).

**Not additive with row 1:** both fill the same per-position target slot.

**Below high:** Chrysalis 4 is weaker than Chrysalis 6, and the evidence for that direction is thin and mixed.

---

## Considered and dropped

1. **Online distillation (teacher inside the training step).**
   - Qwen3-0.6B's forward pass (≈1.7 GFLOPs per token) exceeds our whole training step (0.70–0.90 GFLOPs per position).
     Step time grows ~3×.
   - Compute-matched online KD gains are near zero at 200M: MiniPLM Table 1 (39.9 → 39.9).
   - ALRA (2609.03355), Qwen1.5-1.8B online, 200M/500M on ~1B tokens: vanilla KD 34.31 → 35.13 and 34.48 → 35.12;
     ALRA 36.62 / 37.40. ALRA needs student-proposed tokens scored by the teacher, so it can't run offline.
2. **Deterministic top-K caching.** It is biased: Anshumann Table 1 has top-12 at 2.87 against CE's 2.81, and Table 3 a
   58° gradient error. Row 1 uses sampled targets. LFM2's "decoupled Top-K" (2511.23404) fixes the mass term but has no
   ablation.
3. **Top-1 hard labels (AFM 2024).** Cheapest storage, but dominated:
   - Goyal Fig. 10: k = 1 is the worst of the sampled settings;
   - Peng Fig. 3: k = 1 gives ≈+1.2%, against ≈+5% at the best k.
4. **Hidden-state distillation, REPA-style alignment, and LET.**
   - **Guigon (2605.11513), 123M/735M:** hidden-layer distillation "does not consistently outperform a well-tuned
     logit-based KD baseline when training budgets are strictly equalized".
   - **LET (2602.05393).**
     - Setup: 1.4B/7B students on 20B Pile tokens with 125–160M teachers. The teacher's final layer aligns with student
       layer 3 by cosine, λ₀ = 0.1, decaying over 1,500 steps.
     - Results: +2.0 / +2.2 points, "less than two-thirds of the training steps", 1.5% wall-clock overhead.
     - For us it needs a same-tokenizer teacher's hidden states, and only Chrysalis 4 qualifies. That costs ≈+35% step
       compute during the alignment phase online, or ~1.5 KB per position stored. It targets early training, which
       superposition already speeds up. Nothing shows it adds to logit KD.
   - **REPA for autoregressive pretraining:** no source found in 3 searches. The hits were diffusion models and AR→DLM
     adaptation (2605.06885).
5. **n-gram or ∞-gram teachers.** The only lead is an old small-scale rank-distillation paper (2110.06961, not read in
   depth). A free neural teacher dominates, and MoME already holds per-token statistics.
6. **SALT, a small teacher early in training (2410.18779).** Our student is the small model, so row 1 dominates. Not read
   in depth.
7. **Low-entropy token routing** (Goyal §5.1: skip KD on the 15% lowest-entropy teacher positions). It repairs
   in-context losses that appear only at ~1T IsoData tokens. At 125B tokens (1B student), distillation already helped
   in-context tasks (Fig. 3). At our budget it does nothing.
8. **Teacher logits saved during the teacher's own pretraining** (Peng Table 6): worse than offline logits. Not
   applicable.
9. **Multiple or per-domain teachers:** no pretraining evidence found.
10. **Adopting the teacher's full vocabulary, and truncating its BPE:** see "Options not chosen" under row 1.
11. **KD through the bag phase.** The soft bag target would be the mean of the teacher's distributions over the next
    bag's 8 positions. It is natural in our multi-label kernel but untested, so bags stay plain CE.

## Notes for the lead

- **Decontamination:** targets are computed only on our decontaminated text. The teacher's own training data is outside
  our control. Its knowledge transfers, its test items don't.
- **Post-training:** distilled students generate more diverse outputs. Goyal Fig. 4 is annotated "Distillation gives
  diversity ~2× data" at pass@16. That favors RLVR. Row 6 hurts calibration.
- **Research effort:** one agent, ~80 tool calls, ≈0.5M tokens. The shared WebSearch budget (200/200) ran out partway,
  so the remaining checks went straight to arXiv and Hugging Face pages.

## Sources

- Distillation Scaling Laws: https://arxiv.org/abs/2502.08606
- Strong Teacher Not Needed? (Lu & Liu): https://arxiv.org/abs/2605.23857
- Sparse Logit Sampling (Anshumann et al.): https://arxiv.org/abs/2503.16870
- Hidden Layer Distillation for LLM Pre-Training (Guigon et al.): https://arxiv.org/abs/2605.11513
- LIFT (Tirosh et al.): https://arxiv.org/abs/2609.38149
- Distilled Pretraining (Goyal et al.): https://arxiv.org/abs/2509.01649
- MobileLLM-Pro: https://arxiv.org/abs/2511.06719
- Pre-training Distillation design space (Peng et al.): https://arxiv.org/abs/2410.16215
- Gemma 2: https://arxiv.org/abs/2408.00118
- Gemma 3: https://arxiv.org/abs/2503.19786
- MiniPLM: https://arxiv.org/abs/2410.17215
- Law of capacity gap: https://arxiv.org/abs/2311.07052
- Cross-Tokenizer Likelihood Scoring (subset regime): https://arxiv.org/abs/2512.14954
- Offline top-K logits and fused chunked KL: https://arxiv.org/abs/2608.03796
- ALM: https://arxiv.org/abs/2503.20083
- Byte-Level Distillation: https://arxiv.org/abs/2604.07466
- DVLM: https://arxiv.org/abs/2609.33816
- ALRA: https://arxiv.org/abs/2609.03355
- LET: https://arxiv.org/abs/2602.05393
- Minitron in practice: https://arxiv.org/abs/2408.11796
- LFM2: https://arxiv.org/abs/2511.23404
- AFM 2024: https://arxiv.org/abs/2407.21075
- AFM 2025: https://arxiv.org/abs/2507.13575
- Qwen3 technical report: https://arxiv.org/abs/2505.09388
- Qwen3 model cards and tokenizer: https://huggingface.co/Qwen/Qwen3-0.6B-Base, https://huggingface.co/Qwen/Qwen3-1.7B-Base
- Qwen3.5-2B-Base config: https://huggingface.co/Qwen/Qwen3.5-2B-Base
- Llama 3.2 (Meta blog): https://ai.meta.com/blog/llama-3-2-connect-2024-vision-edge-mobile-devices/
- Llama 4 (Meta blog): https://ai.meta.com/blog/llama-4-multimodal-intelligence/
