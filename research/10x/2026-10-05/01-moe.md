# 01-moe: MoE design (2026-10-05)

| Lever | Expected | Confidence | Evidence |
|---|---|---|---|
| Finer, sparser experts (128 experts × 256 wide, top-6 + 2 shared); an alternative to the next row, not stackable with it | 1.07× | medium-high | Ant Group's law gives 1.34× per FLOP (2507.17702 Eq. 13, Table 2). Its finer-expert half is worth 1.04–1.10× per FLOP but runs 24–31% slower (Marin #4899, #9288). Its sparser half is the next row |
| Sparser experts at today's width (64 experts × 512 wide, top-3 + 1 shared, so 2× routed experts); replaces the row above | 1.10× | high | Marin at d768 and 1.7e18 FLOPs: 1.18× per FLOP, 1.136× wall-clock (#5387); on H100, 1.27× per FLOP and 1.13× wall-clock (#9288). Ant's law: 1.185×. Kimi K2: ~1.2× per doubling (2507.20534 §2.3). Downstream results follow the loss: Abnar 2501.12370; Nakamura 2508.18672 |
| Routed-output scale: multiply the renormalized top-k weights by 2.5 | 1.03× | medium | Marin #5797: 1.035× at d512 and 1.036× at d768 against scale 1, which is what we run. Production configs use 1.5–2.8: DeepSeek V4-Flash 1.5, DeepSeek V3 and V4-Pro 2.5, Kimi K2 2.827, GLM-4.5 2.5 |
| Alternate dense and MoE FFN layers, keeping active and total parameters equal | 1.06× | medium | Marin #6885: 1.028× / 1.090× / 1.147× wall-clock at d512 / d768 / d1024, with loss within ±0.01. Marin #6443: quality a wash. Ant App. D: layer arrangement leaves the multiplier near 1 |
| Zero-compute experts | 1.0× | low | MoE++ 2410.07348 (its baseline drops tokens; benchmark averages swing with BoolQ). LongCat-Flash 2509.01322 Fig. 3a (loss curve only). Marin #5409 (null experts): +0.006 loss at d768, and slower |

0 raised, 3 added, 2 lowered. Rows 1 and 2 are alternatives; take row 2. Rows 2, 3 and 4 stack, with one caveat at row 3.

How the multipliers were converted. Each source's per-FLOP gain is divided by the step-time cost of the change on our 5090. Marin's "effective speedup" already combines both: its loss→compute law from the isoFLOP optima times its measured TPS ratio. I re-derived its 1.136× from the loss delta to check this. Our step costs are first-principles estimates anchored on this repo's measurements:
- research/12: forward plus backward takes 116.9 ms per 16k-token micro-batch at 12 layers. A step is 16 micro-batches plus a 90.2 ms optimizer step.
- results/2026-09-30_moe_fp8: an MoE layer takes 2.0× the time of a dense FFN with the same FLOPs.

They are estimates, not measurements.

---

## Row 1 (locked): finer, sparser experts. 1.33× lowered to 1.07×

**The change.** Today: 32 experts × 512 wide, top-3 + 1 shared. In Ant's notation that is A = (3+1)/(32+1) = 12.1% and G = 2·768/512 = 3. The locked config is 128 × 256, top-6 + 2 shared: A = 8/130 = 6.15%, G = 6. Active FLOPs stay the same and routed parameters double. It bundles two changes: sparsity (A halves) and granularity (G doubles).

**Primary source: Ant Group, "Towards Greater Leverage" (arXiv 2507.17702 v4).**
- The law, §4.2.2 Eq. 13: "EL(A,G,C) = Â^{α+γ(log G)²+β log G}", "where α=a+d log C". Table 2: "a 1.23 | d −7.61e-2 | γ 1.67e-2 | β −1.17e-1 | A_start 1.63e-2 | A_max 5.28e+16".
- **The log bases are not stated.** Reading log₁₀ for C and log₂ for G reproduces both of the paper's own worked numbers. One is "an MoE model with a 3.1% activation ratio and an expert granularity of 12 will achieve over 7x computational efficiency under a 1e22 FLOPs compute budget" (§1): I get 7.24×. The other is the optimum "around 12" (§4.1.2): I get 11.3. Other bases miss both.
- **At C = 1.55e18:**

  | Config | EL | vs today |
  |---|---|---|
  | Today | 1.805 | 1.00× |
  | Locked config | 2.414 | 1.337× |
  | Sparsity alone (row 2) | | 1.185× |
  | Granularity on top of that | | 1.127× |

- **What was held equal.** FLOPs per token and compute are fixed. Each configuration gets its fitted optimal LR and batch, and "we train each model on over three times its optimal number of tokens" (§4.1). The setup is AdamW with a softmax top-k router, aux loss 0.01 and z-loss 0.001 (App. B). The metric is training loss, not benchmarks. Budgets run from 1e18 to 3e20 FLOPs at d_model 384–1280 (App. F, Tables 7–8).
- **The source's own caveat:** "our analysis quantifies computational cost exclusively in terms of theoretical FLOPs" (§6.2).

**Independent checks of the per-FLOP gain.**
- **The sparsity half is confirmed.** Marin #5387 (d768, 1.70e18 FLOPs, our width and compute) measured 1.18× per FLOP. Kimi K2 measured about 1.2× per doubling. Details under row 2.
- **The granularity half is smaller at our scale than the law says:**
  - **Marin #4899**, "2x expert granularity (E=128, K=8, half expert dim)": "Despite small macro_loss improvements (−0.015 at d512, −0.006 at d1024), throughput drops ~28–31%, giving effective speedup well below 1.0 at both scales". The measured speedups were 0.740 and 0.756. Per FLOP the change is worth 1.076× and 1.044×.
  - **Marin #9288** (8×H100, d768, 2.3e18 FLOPs, data-matched), hold-one-out: "halve_granularity (top-4/192 2×) | … | 2.8854 | +0.0130 | 1.10 | **0.84**". The verdict: "fine granularity is *not* worth it on wall-clock at this scale."
  - **SonicMoE**, App. G.1, Table 5, at our width: d=768, 12 layers, 20B tokens, 8/64 activated (App. I, Table 10).

    | Size | (E, K, n) | PPL | 11-task average |
    |---|---|---|---|
    | 0.5B, 12 layers, 20B tokens | (16, 2, 1024) | 16.23 | 49.7 |
    | | (64, 8, 256) | 16.01 | 49.8 |
    | | (256, 32, 64) | 16.13 | 50.3 |
    | 1.4B, 18 layers, 50B tokens | (32, 2, 1024) | 13.38 | 52.0 |
    | | (128, 8, 256) | 13.32 | 52.1 |
    | | (512, 32, 64) | 13.50 | 52.6 |

    Each cell is a single run. Going 4× finer is worth about 1.10× and 1.03× (my conversion, using the dense iso-FLOP and iso-param rows of the same table as the loss slope). Benchmarks stay flat.
  - **2506.02890** (fine-grained MoE up to 56B): at 11B total and 50B tokens, "adding granularity (2xFLOPS-G8) does not yield a similarly significant improvement over the standard configuration (2xFLOPS-G1)". The gains appear at 56B with 300B tokens: "The benefit was particularly noticeable with longer training." We train short.
  - **OLMoE §4.1.2:** going from 32 to 64 experts (G 2→4) "improves downstream metrics by a smaller amount of 1–2%".
  - **Supporting the direction.** DeepSeekMoE §4.4 (2B total, 100B tokens): "the continuous refinement of expert segmentation granularity corresponds to a continuous enhancement in overall model performance". Zhao et al. (2509.23678; 446 runs): "the optimal number of activated experts is around 7". The locked config's 8 active experts sits at that optimum.
- **Net per FLOP for granularity at our scale: 1.04–1.13×.** Marin and SonicMoE sit at the low end, Ant at the high end.

**Wall-clock on our 5090 (estimate).**
- **The repo's own measurement** (results/2026-09-30_moe_fp8/report.txt) is of a single MoE layer at d512 with 16k tokens:
  - "512 16384 2.32 ms" for the MoE layer, against "1.15 ms" for a dense FP8 MLP with the same active compute.
  - Before that round's work: "routed experts 1.30, shared expert 0.47, routing 0.29, Quantile Balancing 0.23 ms".
- **What the locked config changes:**
  - Assignments per token double (k = 6). Sort, gather, scatter and the token-major [n·k, d] combine all double.
  - The QB quantile solve and the router scale with E (4×).
  - Expert GEMMs keep their FLOPs but shrink: the down projection's K becomes 256, with about 768 rows per expert per 16k micro-batch.
- **SonicMoE §1 says the same:** "Though more granular and sparser MoEs increase model quality per FLOP, they suffer from hardware inefficiency due to: (1) larger activation memory footprint … (2) lower arithmetic intensity and increased IO cost due to granular experts and (3) wasted computations due to tile quantization effects".
- **My estimate:**
  - Forward plus backward: +10–20%.
  - Optimizer: +1%. Newton–Schulz FLOPs scale as E·f²·d, which is unchanged; elementwise work doubles.
  - Step time: +12–25%. Marin measured −24% throughput on H100 and −28–31% on TPU for this change.
- **Net: 1.18 × (1.04–1.13) / (1.12–1.25) ≈ 1.02–1.14. Central 1.07×.**

**Benchmarks.** OLMoE: 8→32 experts gave about +10% on HellaSwag and MMLU; 32→64 gave +1–2%. DeepSeekMoE: up, at 2B total. 2506.02890: up at 56B. SonicMoE at d768: flat.

**Cost.**
- Config: `moe_experts=128, moe_topk=6, moe_shared=2`, giving f = 2048/8 = 256. QB's 8-bit sort keys hold up to 256 experts.
- Memory: about +5 GB of expert state (415M parameters at ~12 bytes each), plus ~0.8 GB of k-proportional activations. That makes a ~27 GB peak, against 21.1 GB today and 31.4 GB available.
- The Mac's Metal MoE kernels "route up to 32 experts" (kernels/metal.py, `moe_fits`; `moe_route_pack` asserts E ≤ 32). Scoring and the playground need new kernels.

**What keeps it below high.** Our kernel's cost at width 256 and k = 6 is unmeasured. The granularity gain at short horizons is contested. A fine-grained kernel could recover the speed: SonicMoE's README lists "Blackwell consumer (SM120, e.g. RTX 5090)". That belongs to the kernels lane.

**Overlaps.**
- Conflicts with 08-schedules' expert-width growth (SPARKLING), which widens experts.
- With 05-memory: both add sparse capacity.

## Row 2 (new): sparser experts at today's width, 64 × 512, top-3 + 1 shared. 1.10×

**The change.** Same k, same expert width, same kernel path. A goes from 12.1% to 6.15% (G = 3), and routed parameters double. This is the half of row 1 that pays on wall-clock.

**Evidence, verbatim.**
- **Marin #5387** (2026-05-04; pick 4, shared expert = d, QB, Muon(H) recipe; "Speedup" means wall-clock):
  - The d768 rows: "e64 baseline | d768 | 3.4339 | 274,431 | 1.000", "e128 | d768 | 3.4059 | 264,680 | 1.136", "**e256** | **d768** | **3.3851** | 241,107 | **1.170**".
  - Other widths: d512 1.026 / 0.994, d1024 1.144 / 1.252, d1280 1.201.
  - "The quality gain from more experts grows faster than the TPS penalty at larger scale."
  - My re-derivation: d768 runs at 1.70e18 FLOPs. Marin's law L = 1.6 + 95.18·C^−0.0941 gives a slope of 0.172 nats per e-fold of compute there. So −0.028 nats is 1.177× per FLOP, times the 0.9645 TPS ratio, which gives 1.136. The per-FLOP gain of 2× experts is 1.10 / 1.18 / 1.18 / 1.24 at d512 / d768 / d1024 / d1280, so it grows with scale.
- **Marin #9288** (8×H100, d768, 2.3e18 FLOPs, 3.63B tokens): "halve_sparsity (top-8/192) | 3.1911 | +0.0353 | 1.24 | 1.16 | 2.9062 | +0.0339 | 1.27 | 1.13". That is Sc (per FLOP) 1.27 and Sw (wall-clock) 1.13 at d768.
- **Open Athena / Marin blog** (2026-06-03): "1.4× (1.3×) Increasing expert sparsity by raising total experts from 64 to 256." Also: "256 experts gives up to a 1.38× theoretical speedup; the gain grows with compute."
- **Ant's law: 1.185×** at our compute. §4.1.1: "Across all tested FLOPs budgets (from 1e18 to 3e20), loss monotonically decreases with activation ratio … the lowest tested ratio of 0.8% consistently yields the minimum loss."
- **Kimi K2** (2507.20534, §2.3 "Sparsity Scaling Law", with Muon): "achieving the same validation loss of 1.5, sparsity 48 reduces FLOPs by 1.69×, 1.39×, and 1.15× compared to sparsity levels 8, 16, and 32". That is about 1.2× per doubling.
- **Joint MoE scaling laws** (Ludziejewski et al., 2502.05172, Table 3; "over 280 experiments with up to 2.7B active parameters"):
  - With N_act = 195M (their count includes embeddings) and D = 1.9B, going from E = 8 to 16 lowers loss by 0.022. That is worth 1.13× more tokens. At D = 5B it is worth 1.24×.
  - Their Observation 3 (§3): "For a fixed model size (N_act), as the number of training tokens increases, the benefit of an MoE grows."
  - Our short run sits at the low end of this range.
- **Abnar et al.** (Apple, 2501.12370, 3e19–1e21 FLOPs):
  - §8: "under fixed total training compute budget increasing sparsity in MoEs leads to smaller FLOPs per example, higher number of parameters, and lower pretraining loss simultaneously".
  - §6: "For most downstream tasks, models with similar pretraining perplexity have similar downstream task performance regardless of sparsity."
  - Their reading-comprehension caveat concerns fewer *active* parameters at matched perplexity. Our active count doesn't change.
- **Nakamura et al.** (Science Tokyo / NII, 2508.18672):
  - Figure 5 caption: "At fixed active parameter counts, higher sparsity (lower density) consistently improves performance, but at larger active parameter counts, GSM8K and GSM-Plus shift their optima back toward dense models".
  - §3.3: "At lower FLOPs, increasing sparsity still reduces loss and improves accuracy". At 94M active we are in the low-FLOP regime.

**What was held equal.** Active FLOPs per token, data, and the rest of the recipe. Marin's d768 cells are compute-optimal at 1.7e18 FLOPs. Ours is 1.55e18, also at a compute-optimal geometry.

**Mechanism at our scale.**
- Twice the parameters at the same FLOPs: more knowledge capacity. Research/10 notes that knowledge tracks total parameters.
- Each expert now sees 3/64 of tokens: about 89M tokens for 1.18M parameters, roughly 75 tokens per parameter. Ant's 1e18-FLOP runs at 0.8–1.2% activation had about 60 and still improved monotonically.
- QB keeps balance. Today's maximum load is about 1.3× (Chrysalis 4 rerun log, median after step 500).

**Wall-clock (estimate).**
- Forward plus backward: +2–3%. The QB solve and router scale with E. Rows per expert halve to about 768 per micro-batch, so waste in the 128-row tiles rises from ~4% to ~8% of the routed GEMMs.
- Optimizer: +3–4%. Ten bf16 Newton–Schulz iterations on today's 32 × 3 expert matrices per layer come to about 1.1e13 FLOPs per step, roughly 55–75 ms of the 90 ms step. Twice the experts doubles that. Elementwise work doubles too.
- Total: +5–8%. Marin measured −3.6% TPS on TPU, and Sw/Sc = 0.89 on H100.
- **Net: 1.13–1.18 per FLOP divided by 1.05–1.08 ≈ 1.05–1.12. Expected 1.10×.**
- If the Triton Newton–Schulz (`optim.TRITON_NS`, 2.7× faster, off pending the user's call) is turned on, the cost falls to about +3–5%.

**Cost.**
- One config value, `moe_experts=64`.
- Memory: about +5 GB, for a ~26 GB peak.
- The Metal E ≤ 32 limit needs lifting (route and decode kernels).
- Checkpoints grow from 0.72B to ~1.14B parameters.

**Not better: 4× experts (128 × 512).** Ant's law gives 1.37× per FLOP. Marin's e256 measured 1.33× per FLOP and 1.17× wall-clock on TPU. Here it would also need two things:
- **bf16 master weights for the experts, to fit in memory.** Marin #6486 found a +0.006 loss cost at d512, a cooldown-numerics effect that "closes entirely" with a nonzero end LR.
- **About 4× the Newton–Schulz cost**, roughly +11% step time.

That nets about 1.10–1.14×, no better than 2×.

**Risks that don't lower the rating.**
- Total tokens per non-embedding parameter falls from ~4 to ~2. Nakamura saw reasoning peak near 20 tokens per total parameter, but only for larger active sizes. At small active sizes, sparsity still helped GSM8K. No source has data at 2.
- MoME's share of sparse parameters drops from ~26% to ~15%. Engram's optimum at iso-parameters was 20–25%. Expert and memory gains may overlap partly.

**Confidence: high.** The gain is measured by four or more groups (Ant, Marin, Moonshot, Apple, Ludziejewski et al.) across three or more scales. Abnar and Nakamura cover benchmarks. Marin measured the per-FLOP and wall-clock result at our exact width and compute, on two hardware stacks.

## Row 3 (new): routed-output scale, ×2.5 on the renormalized top-k weights. 1.03×

**Ours today.** `w = scores.gather(1, idx); w = w / w.sum(-1, keepdim=True)` (chrysalis/model.py, `MoE.forward`): the weights sum to 1, with no scale. In Marin's terms that is X = 1.

**Marin #5797** (2026-05-18; sigmoid router, 256 experts top-4, QB, shared expert = d): "renorm sigmoid combine weights to fixed sum X".

| Width (FLOPs) | X = 1.0 | X = 2.5 | Other X |
|---|---|---|---|
| d512 (2.19e17) | 3.6446, eq-TPS 0.990 | 3.6380, 1.025 | |
| d768 (1.70e18) | 3.3017, 1.015 | **3.2959, 1.052** | 3.0: 3.2975; 4.0: 3.2969 |
| d1024 (9.00e18) | not run | −0.0048 vs the raw-sigmoid baseline, 1.036 | |

- "X=1.0 (forced probability simplex) is essentially neutral".
- "Keeping X=2.5. Very small difference from varying X 2-4."
- **Against X = 1, which is our setting: 1.035× (d512) and 1.036× (d768).** Each cell is a single seed, but the X curve is smooth.
- Scaling without renormalizing (#5782) was weaker: d768 −0.0018 at 2×.

**Practice** (Hugging Face `config.json`): each of these renormalizes its top-k weights and has one shared expert.

| Model | Scoring | Top-k | Routed scale |
|---|---|---|---|
| DeepSeek-V4-Flash | `sqrtsoftplus` (our router) | 6 | 1.5 |
| DeepSeek-V4-Pro | `sqrtsoftplus` | 6 | 2.5 |
| DeepSeek-V3 | sigmoid | 8 | 2.5 |
| Kimi K2 | sigmoid | 8 | 2.827 |
| GLM-4.5 | | 8 | 2.5 |

Qwen3, which has no shared expert, renormalizes without a scale. We copied √softplus from DeepSeek V4 but not its routed scale.

**Mechanism.**
- Renormalized weights make the routed output a convex mix of k expert outputs. For weakly correlated experts, that mix has about 1/√k the norm of one expert, while the shared expert enters at full weight.
- X scales the routed path's output and its gradient. Under Muon's fixed-RMS updates, that sets the routed path's effective step size.
- Zero FLOPs.

**Cost.** One line in `MoE.forward` plus the Metal path. Choose X = 2.5: it is Marin's optimum at d768 and DeepSeek V4-Pro's value. Interpolating to k = 3 is unmeasured. The user ruled out screens, so pick it rather than sweep.

**Below high.**
- No benchmarks.
- Only one group ran the ablation.
- Our router (√softplus, k = 3, shared expert as wide as one routed expert) differs from Marin's (sigmoid, k = 4, shared expert = d).

**Interaction with row 4.** Row 4's MoE layers have no shared expert, and Qwen3 uses X = 1 without one. If both rows land, X's optimum for those layers is unmeasured.

## Row 4 (new): alternate dense and MoE FFN layers at equal active and total parameters. 1.06×

**Marin #6885** (July baseline; single-host TPU, EP = 1).
- Config: "Dense layers (even index): a single GLU FFN of width `intermediate_dim = 3 · D`." "MoE layers (odd index): **512 experts, top-6**, each expert width `D/2`. **No shared expert**." Also: "active params match exactly; total within ~0.4%".
- Results (effective speedup = loss-equivalent compute × TPS ratio):

  | Width (FLOPs) | Loss | TPS | Effective speedup |
  |---|---|---|---|
  | d512 (3.82e17) | 3.5667 → 3.5760 (+0.0094) | 352,609 → 381,337 | 1.028 |
  | d768 (2.81e18) | 3.2272 → 3.2270 (−0.0002) | 249,954 → 272,193 | **1.090** |
  | d1024 (1.16e19) | 3.0234 → 3.0246 (+0.0012) | 159,636 → 184,761 | 1.147 |

**Marin #6443** (May recipe): "Quality is a wash: marginally worse at d512, marginally better at d768, both within eval noise". The deltas were +0.0048 and −0.0094; its throughput comparison was confounded by different hardware.

**Ant, App. D:** dense layers leave the "efficiency leverage … close to 1".

**Practice.** Switch and GShard put MoE in every other layer, and Llama 4 Maverick interleaves dense and MoE layers.

**For our GPU (estimate).**
- The proposed layout: 6 dense layers (d_ff 2048, FP8, since 768×2048 is above the FP8 threshold) and 6 MoE layers. Each MoE layer gets 2× the experts, top-4 routed and no shared expert. That replaces today's 11 MoE layers (bf16 experts at 768 wide) and 1 dense layer.
- An MoE layer costs about 2× a dense FFN of equal FLOPs (repo measurement), so swapping 5 of them saves about 8 ms of a 117 ms micro-batch.
- The optimizer is unchanged, since the expert parameter total stays the same.
- Expected ≈ 1.06×.

**Cost.** A per-layer FFN pattern (`Block` already switches between `MoE` and `MLP`). The depth growth must keep the pattern; groups of 4 layers keep [dense, MoE, dense, MoE]. The Metal path has dense MLPs already.

**Composes with row 2.** Marin ran it on a 256→512-expert base at equal totals. With row 2 the MoE layers would hold 128 experts each, about the same memory.

**Below high.**
- No benchmarks; one group.
- +0.009 loss at d512.
- Our speed gain is estimated, not measured.

## Row 5 (locked): zero-compute experts. 1.05× lowered to 1.0×; drop it

**MoE++ (2410.07348, ICLR 2025).**
- Abstract: "MoE++ achieves better performance while delivering 1.1∼2.1× expert forward throughput compared to a vanilla MoE model of the same size". In its footnote, expert throughput counts only the FFN and zero-computation experts.
- Table 3, 100B tokens each, τ = 0.75:

  | Model | Expert forward (ms) | Benchmark average |
  |---|---|---|
  | 0.6B/8E | 535.3 → 427.6 (+25.2%) | 44.3 → 45.6 |
  | 1B/16E | 610.9 → 500.3 (+22.1%) | 45.3 → 46.1 |
  | 2B/32E | 683.4 → 561.0 (+21.8%) | 45.9 → 47.3 |
  | 7B/16E | 1859 → 1455 (+27.8%) | 52.3 → 53.1 |

- The baseline is top-2 with token dropping: "Once an expert reaches capacity, any additional tokens assigned to that expert are dropped out" (§3.3).
- MoE++ also adds gating residuals, a second change mixed into the result.
- BoolQ swings carry much of the averages. For example, 1B at τ = 1.0 has BoolQ 41.2 → 52.2.

**LongCat-Flash (2509.01322), Fig. 3a caption:** "The baseline (top-k=8, blue) activates fixed 6B parameters per token, while the zero-expert variant (top-k=12, orange) dynamically activates 4.2B-7.0B parameters … The consistent loss reduction demonstrates the efficacy". The text gives no number; the scale is ~6B active.

**Failed replication at our width: Marin #5409**, "Null experts (16 no-op experts in router, pick 5 from 80)", with QB over all 80. Average FFN compute matches the baseline.
- Loss: d512 3.8113 → 3.8086. d768 3.4338 → **3.4400 (+0.0062)**.
- Both slower.
- "Closing as no conclusive speedup … the gain shrinks with scale".

**For us.**
- The routed expert GEMMs are about 19% of a micro-batch (~22 of 117 ms, estimated). Cutting them by a quarter would save 4–5% of step time if quality held.
- Marin's equal-compute test shows dynamic allocation buys no quality at d768. So cutting compute costs about what it saves.

## Checked, no row

- **Default MoE** (2504.12463, Table 2; 1.96B parameters, 160B tokens). Coarse 8c1: average 46.9 → 47.9. Fine-grained 32c4: 49.4 → 49.5 (+0.3%). Our MoE is fine-grained.
- **ReMoE** (2412.14711) failed in an independent replication: "ReMoE Fails to Converge … the loss never recovered. We invested over 1000 GPU hours" (2504.12463 §4.4). SparseMixer did worse than top-k in the same study.
- **LatentMoE** (2601.18089). NVIDIA's gains come at 16B-2BA and 95B-8BA (MMLU-Pro 29.26 → 34.91 at 95B). Marin at d512–d1024 on one host, with a latent RMSNorm: "loss-neutral on both MLA and GQA stacks. Its value is purely the EP-scale communication win" (#6822, #6885; effective 0.96–1.03). Per-expert latents gained −0.011 loss but ran at 0.62–0.65× wall-clock (#9320). This confirms research/11.
- **More active experts at iso-FLOPs:** "k4e256 dominates — same loss as k5/k6 with best TPS" (Marin #5371).
- **Shared expert: keep one.**
  - Removing it: 0.906 / 0.895 (Marin #4768). Halving it: 0.951 / 0.973.
  - DeepSeekMoE: "1, 2, and 4 shared experts achieve a Pile loss of 1.808, 1.806, and 1.811".
  - Ant: S = 16.7% is best up to 1e20 FLOPs. Zhao: 13–31% is fine. Today's 25% is in range.
- **First layer as MoE.** Ant App. D: "when the compute budget is 1×10^18 FLOPs, the optimal dense proportion is zero", but leverage stays "close to 1".
- **Router tweaks at d768**, all within noise (Marin):
  - Router orthogonality loss: at most 1.016 (#5501).
  - Expert floor: at most 1.002 (#5477).
  - z-loss on selected experts: 1.019 (#5491).
  - Learnable λ on a frozen router: 0.55–0.59 (#5512).
  - Gated latent router input: +0.005 (#9110).
  - These agree with "routing topology does not determine asymptotic perplexity" (2604.14419, 76–84M parameters).
- **Per-expert LR ∝ √sparsity** (Marin #5799): shrinking the expert LR gave 0.921 / 0.838; a mid ratio gave 1.095 / 1.008. Inconclusive.
- **Cross-layer expert tying:** +0.029 loss at d768 (Marin #8032).
- **Token rounding** (SonicMoE §5). At ~768–1536 rows per expert, 128-row tile padding is 4–8% of the routed GEMMs, about 1% of a step. Kernels lane.
- **Chain-of-Experts** (2506.18945): a single 544M setting on math data. It doubles sequential routing per layer.
- **SeqTopK** (2511.06494): applied to pretrained models only, and not causal.
- **φ-Balancing** (2605.15403): no comparison with QB. Our balance is already at ~1.3× maximum load.

## Outside this lane, not researched (pointers for the lead)

Marin measured these at d512–d1280 (Open Athena blog; #9288):
- partial key offset: 1.19–1.24× per FLOP;
- full MHA instead of 4:1 GQA: 1.10–1.18× wall-clock;
- MuonH: 1.29–1.41× per FLOP;
- SConv: Sc 1.23 / 1.11.

## Sources

- **Scaling laws for sparsity and granularity**
  - Ant Group, scaling laws: https://arxiv.org/abs/2507.17702 (HTML v4). Ling 2.0: https://arxiv.org/abs/2510.22115
  - Kimi K2: https://arxiv.org/abs/2507.20534
  - Abnar: https://arxiv.org/abs/2501.12370
  - Joint MoE laws: https://arxiv.org/abs/2502.05172
  - Krajewski 2024: https://arxiv.org/abs/2402.07871
  - Zhao: https://arxiv.org/abs/2509.23678
  - Nakamura: https://arxiv.org/abs/2508.18672
- **Granularity and architecture comparisons**
  - OLMoE: https://arxiv.org/abs/2409.02060
  - DeepSeekMoE: https://arxiv.org/abs/2401.06066
  - Fine-grained MoE at 56B: https://arxiv.org/abs/2506.02890
  - SonicMoE: https://arxiv.org/abs/2512.14080 and https://github.com/Dao-AILab/sonic-moe
- **Marin**
  - Open Athena blog: https://www.openathena.ai/blog/pretraining-speedup/
  - Issues: https://github.com/marin-community/marin/issues/ 5387, 9288, 4899, 5797, 5782, 6885, 6443, 5409, 4768, 5371, 5501, 5477, 5491, 5512, 5799, 6822, 9320, 6486, 8032, 9110
- **Zero-compute experts**
  - MoE++: https://arxiv.org/abs/2410.07348
  - LongCat-Flash: https://arxiv.org/abs/2509.01322
- **Routing methods and other checked items**
  - Default MoE: https://arxiv.org/abs/2504.12463
  - ReMoE: https://arxiv.org/abs/2412.14711
  - LatentMoE: https://arxiv.org/abs/2601.18089
  - Routing topology: https://arxiv.org/abs/2604.14419
  - Chain-of-Experts: https://arxiv.org/abs/2506.18945
  - SeqTopK: https://arxiv.org/abs/2511.06494
  - φ-Balancing: https://arxiv.org/abs/2605.15403
- **Model configs**, `huggingface.co/<repo>/raw/main/config.json` for deepseek-ai/DeepSeek-V3, DeepSeek-V4-Flash, DeepSeek-V4-Pro, moonshotai/Kimi-K2-Instruct, zai-org/GLM-4.5, Qwen/Qwen3-30B-A3B.
- **This repo**
  - results/2026-09-30_moe_fp8/report.txt
  - research/12-lossless-speedups.md
  - results/2026-10-02_chrysalis-4-rerun/log.jsonl
  - chrysalis/model.py (`MoE`)
  - chrysalis/optim.py (Newton–Schulz)
  - kernels/metal.py (`moe_fits`)
