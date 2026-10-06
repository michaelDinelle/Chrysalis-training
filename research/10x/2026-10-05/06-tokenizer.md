# 06 — Tokenizer (lane report, 2026-10-05)

| Lever | Expected | Confidence | Evidence |
|---|---|---|---|
| Output vocabulary 65,536 → 32,768 (retrained BPE; MoME rows back to its paper's N = V = 32,768) | 1.06× | medium | Our logs: LM head 33–42% of FLOPs, ~22% of wall-clock; Tao 2407.13623 (V_opt ≈ 11k at our C); Compute-Optimal Tokenization 2605.01188 Tab. 2; nanochat ccf4b7f (65K → 32K); MoME 2609.15126 (32,768) |
| Digit groups instead of single digits (`\p{N}{1,2}` at a 32K vocab; right-aligned 3-digit groups at 65K) | 1.04× | low-medium | nanochat LOG 2026-01-13 (d12 = 768 wide, 32K: 0.969 → 0.965 bpb); TokEval 2608.18062 Tabs. 12, 13, 18; HF digits blog (single digits best on arithmetic) |
| Punctuation never absorbs newlines (drop `[\r\n]*` from the punctuation clause) | 1.0× on the suite (MBPP pass@1 2.7×) | low-medium | Meister 2026-09-07 (1.27B, 3 seeds each: MBPP 0.086 → 0.230; ρ = −0.72 over 58 tokenizers); TokEval §F.3 (0.016 → 0.216) |
| Scaffold-token removal (Scaffold-BPE) | 1.3× | low | Scaffold-BPE 2404.17808 Tabs. 1, 3 (468M–6.7B, 100B tokens; +0.76 avg at 64K, +1.25 at 32K); no independent LM replication |
| Superword tokenizer (SuperBPE ≡ BoundlessBPE; Length-MAX, SupraTok): don't adopt | 0.95× | medium | TokEval Tabs. 12–13 (+0.0031 / +0.0105 BPB at 596M / 1.27B); 2605.01188 Tab. 2 (worse at all 8 budgets); Arcee 2602.17004 §2.1.2 (null); SuperBPE 2503.13423 (+4.0 at 8B, generation-scored) |
| Flat byte-level model, no tokenizer: don't adopt | 0.13× | high | Efficiency Gap 2605.12928 §5.1 (7.9× compute at BPB 1.0); H-Net 2507.07955 Tab. 2 (LlamaByte 0.859 vs 0.756); 2609.12303 §5.1; 2605.01188 |
| Hierarchical byte model (H-Net, BLT, AU-Net, proxy compression): don't adopt | 0.9× | low-medium | H-Net Tab. 2 (wins only at ≥ GPT-3-Large FLOPs, ~300× ours); BLT 2412.09871 §5.1 (parity at compute-optimal, not at wall-clock); 2605.01188 (T* ≈ 4.2 B/token at our C); 2602.04289 |

Target: Chrysalis 6 at Chrysalis 4's geometry on one RTX 5090 (768 wide, 8 → 12 layers, ~94M active, 1.55e18 FLOPs,
~4.0 GPU-hours). Locked rows given to this lane: none. Rows added: 7. Raised: 0. Lowered: 0.

All seven rows ride on one retokenization (new `tokenizer.json`, every data pool re-encoded on the box). The first
four can stack: 1.06 × 1.04 × 1.0 × 1.3 ≈ 1.43× at face value, most of it from the low-confidence Scaffold row.

## Baseline facts (our repo)

- Tokenizer: byte-level BPE, 65,536 tokens, trained on 3 GB (DCLM 40%, FinePhrase 20%, FinePDFs 15%, math 10%,
  code 15%). Regex (prep/data.py:30) is GPT-4-style with single digits (`\p{N}`) and the punctuation clause
  ` ?[^\s\p{L}\p{N}]+[\r\n]*`. Held-out bytes/token: DCLM 4.27, FinePhrase 4.98, FinePDFs 4.44, code 3.83, math 3.05
  (ROADMAP.md).
- LM head cost: 6 × 768 × 65,536 = 302M FLOPs per position, against 714.6M total in the 8-layer phase (42%) and
  920.9M in the 12-layer phase (33%) (`flops_per_token` in results/2026-10-02_chrysalis-4/log.jsonl, start and grow
  events).
- LM head wall-clock: K1 (bf16, fused linear + softcap + CE) measured 21 ms at d = 512 and 39 ms at d = 1024 per 16k
  micro-batch (ROADMAP.md §5), so ~27–30 ms at 768. The GEMM count gives the same: 4.95 TFLOP at ~210 TFLOPS is
  23.6 ms, plus the CE pass. Phase-weighted micro-batch time from research/12's throughput (bags 155.9k, 8 layers
  162.0k, 12 layers 117.7k, decay 117.1k positions/s) is ~121 ms. **The head is ~22% of the run's wall-clock.**

---

## 1. Output vocabulary 65,536 → 32,768 — 1.06×, medium

**Mechanism at the target.** Halving V halves the head's three GEMMs and its CE pass: ~27 → ~13.5 ms of ~121 ms,
so **+12.6% positions/s**. Compression falls ~5.5%: Tao et al.'s fit f(V) = a·ln²V + b·lnV + c (a = 0.0064,
b = −0.1581, c = 1.2047; §2.2, Eq. 3) gives 4.19 chars/token at 65,536 and 3.96 at 32,768. Net: **+6.4% bytes of
text per wall-clock at the same trunk.** Today's recipe needs ~6% more wall-clock to read that text, so ~1.06×,
provided per-byte modeling is unchanged at 5.5% lower compression. Two sources say it is:
- Compute-Optimal Tokenization's latent-model law puts the optimum at T* = T₀/C^δ with T₀ = 18.2, δ = 0.035
  (§3.4), i.e. **T* ≈ 4.2 bytes/token at our 1.55e18 FLOPs**. Our mix averages ~4.2 today, and ~3.95 at 32K. The
  fitted penalty F·ln²(T/T*), with F = 0.032, is ~0.0001 BPB.
- Its masked-vocabulary runs (Llama 3 tokenizer at 126,000, 75% masked → T = 4.16) lose only 0.0074 BPB at 1e19
  (Table 2: 1.0709 vs 1.0635). The paper notes "we still consider the original V = 126,000 for FLOPs computation",
  so the smaller vocabulary got no credit for the cheaper head. Most of that 0.0074 is the 9% fewer bytes read
  (≈0.0057 at the table's 0.042 BPB per doubling). About 0.002 BPB is left for per-byte modeling.

Sweep, same arithmetic: 24K ≈ 1.07×, 32K ≈ 1.06×, 16K ≈ 1.05× (compression falls faster than the head saves), 131K
≈ 0.85× (the head becomes ~36% of wall-clock). 32,768 is the pick: it is flat against 24K, keeps code and math
compression, and matches MoME's and nanochat's tested setting.

**Evidence, verified at the source:**
- Tao et al., *Scaling Laws with Vocabulary* (arXiv 2407.13623, NeurIPS 2024). Six groups of models, N_nv 33M to
  1.13B, "solely vary the vocabulary size V from 4K to 96K … under the same FLOPs budget" (§4.1).
  - Fitted laws: "Nnv = 0.08 ∗ C^0.50, Nv = 0.20∗C^0.42" (§4.1). At C = 1.55e18 these give N_nv ≈ 100M (we have
    94M active) and N_v ≈ 8.7M, i.e. **V_opt ≈ 11k at d = 768, ~6× below our 65,536.**
  - Downstream check at N_nv = 2.87B (Table 3): under-trained (2.8e20 FLOPs), V = 24K averages 43.9 vs 43.2 for 32K;
    over-trained (2.3e21), V = 43K averages 51.6 vs 50.3.
  - At N_nv = 302M the optimum moves "16K → 10K" when data-bound and "16K → 24K" when over-trained (§4.3).
  - At N_nv = 85M, 64K embeddings cluster: "they have been insufficiently trained" (App. A.3).
- *Compute Optimal Tokenization* (Meta FAIR, Limisiewicz … Liu … Zettlemoyer, arXiv 2605.01188). 320 subword and
  988 latent models, 50M–7B, budgets 5e18–2e21 (§2.2), DCLM data, BPB on C4. Table 2 and the T* law are as quoted
  above. Under large budgets the masked vocabularies even win: "the models with 90% and 75% of vocabulary masked
  (yet still included in FLOPs computation) outperform the models with original BPE tokenizers" (§4).
- nanochat. Commit ccf4b7f (2026-01-07): "nudge hyperparameters … with the results of the sweeps and miniseries.
  vocab size down to 32K." The time-to-GPT-2 speedrun (runs/speedrun.sh) now trains with "vocab size 2**15 = 32768".
  This is a practitioner choice on our exact metric (wall-clock to CORE); the sweep numbers are not published.
- MoME (arXiv 2609.15126), verified: "Shared byte-level BPE tokenizer with vocabulary size 32,768", rows N = V =
  32,768, on nanochat d12 (135M, 768 wide) and d24. **32,768 is MoME's tested setting**; our 65,536 rows are an
  extrapolation of it.
- Over-Tokenized Transformer (arXiv 2501.16975, §3.1, Fig. 2), synthetic CFG: larger output vocabularies "degrade
  performance in smaller models", while larger input vocabularies help at every size. App. C, OLMoE: over-decoding
  "significantly lags behind the baseline in the early stages of training", and wins only after 200B tokens.
- Counter-point, same regime check: Scaffold-BPE's 468M runs (Tables 1, 3; 100B tokens, ~200 tokens/parameter,
  heavily over-trained) average 51.43 at 64K vs 50.81 at 32K, at equal tokens. That is the over-trained direction
  Tao predicts; Chrysalis 6 sits near Tao's compute-optimal N_nv for its budget.

**Held equal in the estimate:** trunk geometry, batch size, data mix, wall-clock. It is not a training
result: it is our measured head share times a fitted compression curve.

**Cost.** CPU work on the box: retrain the tokenizer (minutes) and re-encode every pool (~30 GB of text). Config
changes: `vocab=32768`, `mome_rows=32768`. Engram's canonical ids regenerate on load, and ids still fit uint16.
About 125M fewer parameters (embedding 25M, head 25M, MoME 75M), so ~2 GB less training state (fp32 weights,
gradients and Adam moments). Pools need ~6% more text, inside their ~15% spare.

**Overlaps.**
- **Head-cost kernels (lane 13: FP8 LM head, Cut Cross-Entropy filtering, sampled-softmax head).** They compete for
  the same ~22% of wall-clock. With the head GEMMs in FP8 (2.0–2.9× bf16 at our shapes), the head drops to ~12%,
  and the vocabulary cut is then worth ~1.0×. Count one of them, or recompute the vocabulary cut on top.
- MoME rows (lane 05): this returns MoME to its paper's N = V. If lane 05 wants more rows, it indexes beyond the
  vocabulary anyway.
- Embedding LR row (locked, 1.06×): partial overlap. Both fix rarely-updated embedding rows; halving V doubles each
  row's update rate.
- Token superposition: bags of 8 cover ~5.5% fewer bytes, inside the paper's flat 6–8 range. No retune.

**Below high because:** no compute-matched benchmark ablation of 32K vs 65K at our scale and regime. The magnitude
is first-principles from our own measurements. MoE makes "tokens per parameter" ambiguous.

## 2. Digit groups instead of single digits — 1.04×, low-medium

**Mechanism.** Single digits spend one position per digit, and our math pool is the least compressed (3.05
bytes/token). Grouping cuts positions on numbers 2–3×. Right alignment keeps place values aligned, the property
that makes single digits good at arithmetic.

**Evidence, verified:**
- nanochat dev/LOG.md, 2026-01-13, "Number Token Split Pattern", d12 (768 wide, our width), vocab 32K, val bpb:
  `\p{N}{1,1}` 0.969, `\p{N}{1,2}` **0.965**, `\p{N}{1,3}` 0.972. Its conclusion: "{1,2} is optimal for vocab size
  32K. Grouping 3 digits wastes tokens on rare 3-digit combinations". Single seed.
- TokEval (Meister, EPFL, COLM 2026, arXiv 2608.18062). nanochat architecture at 1.27B (682M in weight matrices) and
  596M, ~128K vocabulary, tokenizer the only variable. Seed SD of val BPB is 0.00109.
  - Table 12 (1.27B, val BPB): GPT-4o regex (left-aligned 3-digit) NFC 0.7133; right-aligned NFC 0.7138; "clean"
    regex NFC 0.7159. "Clean … treats each digit as its own pretoken" (§A.1), but also drops camelCase and
    contraction rules.
  - Table 13 (596M): 0.8064 / 0.8065 / 0.8165.
  - Table 18 (1.27B math+code models, ~20B tokens): GSM8K 0.208 (GPT-4o NFC), **0.224** (right-aligned NFC), 0.177
    (clean NFC). The non-NFC pair is 0.198 vs **0.234**.
- HF "From Digits to Decisions" (2024; 1.45B Llama-style, ~120B tokens of web plus math). On arithmetic,
  "Single-digit tokenization outperforms all other tested tokenizers", e.g. 3-digit operands: single 0.26, R2L
  0.11, L2R 0.07. And "Three-digit R2L tokenization has better performance over standard three-digit L2R".

**Normalized.** Grouping vs single digits: −0.004 bpb (nanochat) and −0.0026 BPB (TokEval 1.27B, confounded).
At ~0.04–0.05 BPB per compute doubling at these scales (TokEval's 596M → 1.27B gives 0.043), that is ≈1.04–1.06×.
Right- vs left-aligned: a BPB tie, and better GSM8K.

**Verdict.** Use `\p{N}{1,2}` if row 1 is adopted (nanochat measured it at our width and 32K). Use right-aligned
3-digit groups at 65K (the HF blog's pre-split `\d{1,3}(?=(\d{3})*\b)` ahead of the main regex). Arcee hit
catastrophic regex backtracking on long digit runs with the lookahead form and replaced it with a capped
multi-stage split (Trinity §2.1.1).

**Below high because:** single-seed or confounded comparisons, and the arithmetic-accuracy evidence favours single
digits. GSM8K and MATH enter our suite as bits per byte, where grouping helps.

## 3. Punctuation never absorbs newlines — 1.0× on the suite, low-medium

Our clause ` ?[^\s\p{L}\p{N}]+[\r\n]*` lets tokens like `):\n` form.
- Meister's code-tokenizer post (2026-09-07; same 1.27B models). Two tokenizers "differ only in one clause … the
  trailing `[\r\n/]*` is gone", trained on the same corpus. Mean MBPP pass@1 rose 0.086 → 0.230 over three seeds
  each (ranges 0.018–0.167 vs 0.220–0.246, no overlap). Evaluation used token healing at the prompt boundary.
  - Across 58 tokenizers, the count of vocabulary entries containing a line break correlates with MBPP at Spearman
    ρ = −0.719.
- TokEval §F.3: a MinGram pair differing only in whether merges cross line breaks scored MBPP 0.016 vs 0.216.

**Normalized.** Our suite scores HumanEval as bits per byte, not pass@k, and no BPB change was reported for the
pair. So ~1.0× on the METRIC, and a large effect on code generation, which post-training RLVR depends on.

**Cost.** One regex edit, in the same retokenization.

**Below high because:** one group, one scale; MBPP's seed SD is 0.064 (TokEval).

## 4. Scaffold-token removal (Scaffold-BPE) — 1.3×, low

**Claim** (Lian et al., arXiv 2404.17808, AAAI 2025). BPE keeps intermediate merges that rarely occur on their own
("the 32K vocabulary contains about 6.07% of scaffold tokens", §3). Scaffold-BPE keeps them only as merge
scaffolding and demolishes them at encode time. Setup: Pile, 100B tokens, "an equal amount of training tokens",
single-digit splitting, models of 468M, 1.2B and 6.7B, 0/5-shot average over BoolQ, HellaSwag, OBQA, PIQA, SIQA,
StoryCloze and Winogrande.
- Table 1 averages, recomputed from the per-task numbers: 468M 50.81 → 52.06 (+1.25); 1.2B 53.37 → 54.49 (+1.12);
  6.7B 58.80 → 60.03 (+1.23).
- Table 3 (468M setup): 64K 51.43 → 52.19 (+0.76); 128K 51.43 → 52.56 (+1.13).

**Normalized.** BPE gains 2.56 points from 468M to 1.2B at equal tokens (2.56× compute). So +0.76 at 64K is
≈2.56^(0.76/2.56) ≈ **1.32×**, and +1.25 at 32K is ≈1.58×. Take the 32K figure if row 1 is adopted.

**First principles.** Scaffold tokens are rare by definition. Freeing ~6% of slots should change loss by little,
and nothing in the mechanism explains a 1.3× compute equivalent.
- Several per-task gains are at single-run noise (OBQA n = 500, SE ≈ 2; BoolQ's centered score swung 0.305
  between two of our own runs, research/11).
- "p-values less than 0.01" comes from an unspecified t-test.
- PickyBPE (Chizhov et al., EMNLP 2024, an independent group) removes junk intermediate tokens and finds "equal or
  better" translation quality. That supports the mechanism, not the size.

**Cost.** Not in HF `tokenizers`. It needs the authors' trainer plus an encode-time demolition step: moderate.

**Below high because:** a single unreplicated claim with no BPB cross-check.

## 5. Superword tokenizers — 0.95×, medium (don't adopt)

**Evidence, verified:**
- SuperBPE (Liu et al., arXiv 2503.13423, COLM 2025), at 8B (8.12B parameters), 200k vocabulary, 17.2e21 FLOPs.
  Context shortened to equal bytes; steps raised to equal FLOPs (Table 2). Table 1: average **+4.0** over 30 tasks
  (39.8 → 43.8), MMLU 36.5 → 44.7.
  - "The largest gains are on multiple choice tasks … +9.7%" (§3.2).
  - But "All evaluations are based on decoding from the model and scoring the generation" (§A.4): multiple-choice
    letter generation at a scale where that format emerges. CORE is cloze likelihood.
  - BPB is slightly worse: 0.7465 BPE vs 0.7482 SuperBPE (§4.1).
  - Smaller scales are BPB only, "since our downstream evaluations are too noisy" (§4.3). Parameter-matched SuperBPE
    wins only "in the under-trained regime" (≈20 tokens/parameter, §B.4.3) and loses when over-trained.
- TokEval (independent, same ~128K vocabulary, same token budget, so SuperBPE reads more text):
  - val BPB at 1.27B: 0.7131 BPE vs 0.7236 SuperBPE (+0.0105, ~10 seed SDs; every SuperBPE variant 0.7236–0.7296).
  - 596M: 0.8067 vs 0.8098 (+0.0031).
  - Math+code at 1.27B: GSM8K 0.198 vs 0.180, MBPP 0.174 vs 0.068, HumanEval 0.165 vs 0.159 (Table 18).
- Compute-Optimal Tokenization, Table 2: at each budget's optimal size, SuperBPE (T = 6.16, V = 200k) is worse than
  Llama-3 BPE at every budget from 1e19 to 2e21: +0.0047 BPB at 1e19 up to +0.0103 at 2e21.
  - Confound: SuperBPE's larger head costs it FLOPs at small budgets.
  - The latent law places the optimum compression at ~4.2 B/token at our budget. Superwords push to ~5.5–6.
- Arcee Trinity Large (arXiv 2602.17004, §2.1.2): "~29% fewer tokens" on English, "we were unable to reproduce a
  corresponding improvement in downstream model performance at our experimental scale."
- Weak or confounded positives:
  - Length-MAX (arXiv 2511.20849, Table 3): 75.2k vs 92.3k steps "to reach a validation loss of 2.0" at GPT-2 124M,
    loss units undefined (per-token loss is not comparable across tokenizers).
  - SupraTok (arXiv 2508.11857): its own limitations note that "entropy-driven filtering removes 35% of training
    data".
  - nanovitok (GitHub, Vietnamese, 10–50M): equal bpc at 21% less compute at d6, +0.30% bpc at d10.
- BoundlessBPE is the same model family: r regular merges and s supermerges "will produce the exact same model" as
  two-phase SuperBPE (Faster Superword Tokenization, arXiv 2604.05192).

**Normalized.** TokEval's deficits at 0.043 BPB per doubling are 0.95× (596M) and 0.84× (1.27B). COT gives ≈0.93×
at 1e19. Both shrink toward smaller compute, so ≈0.95× at ours.

**Interactions that add risk.** Prompt-boundary tokens in CORE and HumanEval scoring. Bag semantics in token
superposition. MoME and Engram rows become phrase-level.

**Below high because:** downstream evidence conflicts (SuperBPE's 8B generation-format gains against Arcee's null
and TokEval's losses).

## 6. Flat byte-level model — 0.13×, high (don't adopt)

- *The Efficiency Gap in Byte Modeling* (Cornell/Google, arXiv 2605.12928). Compute-matched sweep, 48M–1.23B,
  budgets 6e18–2e21, SlimPajama. For autoregressive models, "at BPB= 1.0, the gap is ≈ 7.9× (2.3e20 for byte vs.
  2.9e19 for BPE)", shrinking to 2.3× at BPB 0.8 (§5.1). Projected parity is at ≈1.3e22 FLOPs.
  - Compute-matched downstream average (Table 1): byte 180M 41.71 vs BPE 717M 46.23.
- H-Net paper, Table 2, at GPT-3-Large FLOPs: LlamaByte 0.859 bpb vs BPE Transformer 0.756; MambaByte 0.845.
- Breaking the Token Ceiling (Meta, arXiv 2609.12303, §5.1): "Token-1B models start best, outperforming all of the
  byte curves at lower compute budgets."
- **Normalized:** ≤ 1/7.9 at 2.9e19, and worse at our 1.55e18, where the gap is wider.
- **Mechanism:** ~4.2× the positions per byte of text.

## 7. Hierarchical byte models — 0.9×, low-medium (don't adopt)

- H-Net (CMU/Cartesia, arXiv 2507.07955), Table 2, data- and FLOP-matched at ~100B tokens.
  - GPT-3 Large: 2-stage H-Net 0.743 bpb (average 55.5) vs BPE Transformer 0.756 (53.3).
  - XL: 2-stage H-Net 0.715 (58.2) vs Transformer 0.730 (55.5). The training-curve figure marks the 2-stage model
    overtaking the BPE Transformer at "30B training bytes", so it starts behind.
  - Smallest language-model budget ≈ 4.6e20 FLOPs (760M × 100B tokens × 6), ~300× ours. No wall-clock comparison.
- BLT (Meta, arXiv 2412.09871, §5.1): "BLT models either match or outperform their bpe counterparts" at
  compute-optimal 1B–8B (FLOP-matched). It surpasses BPE only past the crossover, "150B" bytes for the ~450M class
  (Table 2). Its limitations section: "may yet not be at parity with tokenizer-based models in terms of wall-clock
  time".
- Proxy compression (arXiv 2602.04289, ICML 2026): models "eventually match or surpass tokenizer approaches" as
  scale increases.
- Compute-Optimal Tokenization: BLT's optimal patch size at our budget is ~4.2 bytes, which BPE already reaches. No
  compression headroom to exploit.
- **Normalized:** ~parity per FLOP at best at our budget. Our 5090 stack (FLA, MoME and Engram keyed on token ids,
  token superposition, the CORE scorer) would be rebuilt. 0.9× in wall-clock.
- **Below high because:** no runs at our compute; the H-Net result is positive at larger scale.

## Checked and dropped

- **UnigramLM or MinGram instead of BPE.** TokEval: Unigram's val BPB is +0.020 at 1.27B (0.7338 vs 0.7131) and
  +0.034 at 596M (≈0.7×), with lower GSM8K. MinGram ties BPE (0.7129). Parity-aware BPE is worse on val BPB
  (0.7255).
- **Retraining the tokenizer on Chrysalis 6's exact mix.** TokEval shows a badly mismatched tokenizer costs
  0.012–0.024 BPB (English-only or code-heavy tokenizer on a balanced model). Ours is roughly matched, so ≈1.0×. Do
  it anyway in the same retokenization (the decay leans to PDFs, math and code; the tokenizer saw 60% web vs 75%
  now).
- **Frontier-size vocabularies (131K–262K).** Larger vocabularies win at equal bytes (arXiv 2508.15390: 85M and
  450M, 24K → 196K), but they buy it with more head compute. At 768 wide, 131K costs ~0.85× (row 1's arithmetic).
- **Vocabulary curriculum** (arXiv 2502.17910): single author, character-level BPC only.
- **BPE-dropout or StochasTok:** a multi-epoch regularizer, and we read no source twice.
- **Efficiency Gap's vocabulary sweep** (Llama-2 32K best at 180M): it is for masked diffusion, not autoregressive
  models. Not used.
- **Singh & Strouse 2402.14903:** inference-time comma formatting on frontier models. Background only; not verified
  for training.

## Interactions for the lead

- **One retokenization serves rows 1–4.** The tokenizer is retrained on the Chrysalis 6 mix with V = 32,768,
  `\p{N}{1,2}` (or right-aligned 3-digit groups at 65K), no newline in the punctuation clause, and, if taken,
  Scaffold-BPE. Then every pool is re-encoded on the box, before the smoke test.
- **Lane 10 (cross-tokenizer distillation, claimed there).** If a teacher's BPE is truncated by merge rank to 32K
  (its regex and merge order kept), every teacher token is a fixed concatenation of ours. Teacher logits then
  marginalize exactly onto our tokens, with no 150K+ head. Truncation equals training at the smaller size (Trinity
  §2.1.2). The cost is compression versus a tokenizer trained on our mix, which is unmeasured.
- **Lane 13:** row 1 overlaps the FP8 head, Cut Cross-Entropy and sampled-softmax rows; see row 1.

## Sources

- Scaling Laws with Vocabulary: https://arxiv.org/abs/2407.13623
- Compute Optimal Tokenization: https://arxiv.org/abs/2605.01188
- TokEval: https://arxiv.org/abs/2608.18062
- Meister, code tokenizer ablations: https://cimeister.github.io/blog/code_tokenizer_ablations
- nanochat log and commit: https://github.com/karpathy/nanochat/blob/master/dev/LOG.md,
  https://github.com/karpathy/nanochat/commit/ccf4b7f9bf
- MoME: https://arxiv.org/abs/2609.15126
- Over-Tokenized Transformer: https://arxiv.org/abs/2501.16975
- Scaffold-BPE: https://arxiv.org/abs/2404.17808
- PickyBPE: https://arxiv.org/abs/2409.04599
- SuperBPE: https://arxiv.org/abs/2503.13423
- Faster Superword Tokenization: https://arxiv.org/abs/2604.05192
- Arcee Trinity Large: https://arxiv.org/abs/2602.17004
- Length-MAX: https://arxiv.org/abs/2511.20849
- SupraTok: https://arxiv.org/abs/2508.11857
- nanovitok: https://github.com/geminitt/nanovitok
- The Efficiency Gap in Byte Modeling: https://arxiv.org/abs/2605.12928
- Breaking the Token Ceiling: https://arxiv.org/abs/2609.12303
- H-Net: https://arxiv.org/abs/2507.07955
- BLT: https://arxiv.org/abs/2412.09871
- Proxy Compression: https://arxiv.org/abs/2602.04289
- Exploiting Vocabulary Frequency Imbalance: https://arxiv.org/abs/2508.15390
- Vocabulary curriculum: https://arxiv.org/abs/2502.17910
- HF number tokenization blog: https://huggingface.co/spaces/huggingface/number-tokenization-blog
