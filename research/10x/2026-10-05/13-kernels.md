# 13-kernels: kernels on the RTX 5090 for Chrysalis 6 (2026-10-05)

| Lever | Expected | Confidence | Evidence |
|---|---|---|---|
| Sampled-softmax LM head through the stable phase, full softmax in the decay | 1.13× | low | modded-nanogpt record #92 (ANVIL2 README ablation; track_1_short/sampled_softmax.py) |
| FP8 LM head: the fused head's three GEMMs in FP8 (MXFP8 or tensorwise) | 1.07× | low | modded-nanogpt track 1 #19 vs track 2 #7; torchao MXFP8 MoE blog (2026-03-12); 2405.18710 §4.1; 2506.08027; results/2026-09-30_0358 gemm_bench |
| MXFP8 experts at 768 wide: routed + shared expert on sm_120's block-scaled MMA | 1.06× | medium-high | 2506.08027; torchao MXFP8 MoE blog; 2412.19437 §3.3; Puro-2B 2608.27370 §3.2; results/2026-09-30_moe_fp8; Triton #7550 / PR #7918; pytorch/ao #4932 |
| CUDA graphs for the micro-batch and the optimizer step, plus host cleanup (GC frozen, no per-step host sync) | 1.05× | low-medium | modded-nanogpt #92 ablation; Megatron-Core MoE 2603.07685 §4.3.6; research/12 profile vs the Chrysalis 4 rerun log |
| Train only on 575–600 W hosts (reject 500 W caps) | 1.04× | medium-high | results/2026-09-30_0358 vs 2026-10-01_1538 gemm_bench; zenn.dev power-limit sweep (2026-08-29) |
| FlashQLA Gated DeltaNet kernels on sm_120 | 1.02× | low-medium | FlashQLA README + benchmark/benchmark_results_5090.txt; kernels/gdn.py |

Rows raised 0, added 6, lowered 0 (the lane started empty).

**Stacked:** about 1.35× on Chrysalis 4's wall-clock. The two head rows overlap. Sampled softmax and an FP8 head
together give 1.14–1.19×, not 1.13 × 1.07. With the sampled softmax in place, an FP8 head only pays if its quality
cost stays under ~2% (see its row).

## Where a step goes today (12 layers, the basis for every multiplier)

These figures are measured (research/12):
- One 16k-token micro-batch: 116.9 ms forward + backward.
- Optimizer step: 90.2 ms. Host enqueue: 74.8 ms per micro-batch.
- The real 12-layer step in the Chrysalis 4 rerun log: 2.233 s, against 16 × 116.9 + 90.2 = 1.961 s implied by the
  profile. That leaves 12% of the step unexplained by the GPU kernels.
- Startup to the first step: 170 s. The whole run: 14,401 s.

The split below is my estimate: FLOPs divided by measured rates. bench/profile_step.py at rung B with a per-GEMM
breakdown would confirm it in minutes.

| Part of one micro-batch | ms (est.) | Basis |
|---|---|---|
| LM head GEMMs, BF16 cuBLAS (3 × 2·16384·768·65536 = 4.95 TFLOP) | ~23.6 | cuBLAS BF16 at lm-head shapes, 218–227 TFLOPS (gemm_bench) |
| LM head softcap-CE kernel | ~3.0 | kernels/linear_ce.py: "0.74 ms per 4096 rows at rung B" |
| MoE: 11 layers, BF16 experts (5.11 TFLOP routed + shared) plus routing | ~30–38 | 3.28 ms/layer measured at 1024×8k (same FLOPs as 768×16k), less the 10-02 MoE work |
| FP8 projection GEMMs | ~9 | research/11: "the layers that are FP8 today spend 9.1 ms of a 156 ms micro-batch in GEMMs" |
| Gated DeltaNet core, 9 layers | 9.2 | kernels/gdn.py: "1.158 -> 1.023 ms" per layer |
| Everything else (attention, norms, AttnRes, MoME, convs, casts, elementwise) | ~35–43 | remainder |

At 768 wide, half of the GEMM FLOPs still run in BF16:
- the head (33% of FLOPs);
- the routed experts, because `to_fp8` turns on expert FP8 only from 1024 wide;
- the shared expert, because 768×512 is under `FP8_MIN_ELEMS`.

On this card BF16 runs at half rate (FP32 accumulate), and FP8 through the block-scaled instruction runs at up to
4× BF16. So FP8 coverage, the head and host overhead are where the lane's multipliers are.

---

## 1. Sampled-softmax LM head through the stable phase — 1.13×, low

**What.** Each micro-batch's cross-entropy normalizes over a candidate set C of P classes instead of all 65,536:
- every target in the micro-batch (and every bag label during superposition);
- plus negatives from a fixed stride sweep of the vocabulary.

The head then computes `h @ W[C].T`: all three GEMMs and the CE kernel shrink by V/P. The decay runs the full
softmax, and P ramps up near the end of the stable phase.

**Source quotes (modded-nanogpt, record #92 "ANVIL2", 2026-08-30, 8×H100, 124M):**
- Per-mechanism removal table, README: "| CE stack (sampled softmax + prefix-CE + fused kernel) | +8.80 | -2.4 | 2 | **+8.40** |"
  (wall Δ s, val Δ millinats, legs, net s at "implied rate r*=164 ms/millinat").
- The certified run: "| **this PR** | **18** | **39.914 ± 0.120 s** | **3.27731 ± 0.00099** |".
- README: "**This biases the training gradient. Validation is always the full 50,304-way softmax**".
- track_1_short/sampled_softmax.py docstring: "With P = 10k-25k those three GEMMs and the CE kernel shrink by 2-5x. The
  loss is biased (the normalizer misses the non-candidate mass), which is why the count ramps up through the last main
  stage and the run finishes on the full softmax."
- The same docstring gives the schedule: P = 10,240 → 14,336 → 24,576, then the full softmax for the last ~7% of
  steps. Candidates must "cover the microbatch's distinct targets (~11k at batch 24)".

**Held equal.** The same trainer, data, steps and hardware; only the CE stack was reverted to record #89's full
softmax. The metric is FineWeb val CE (full softmax), 2 legs, interleaved with 7 anchor runs. Removing it costs 8.80 s
of a ~48.7 s run, so it saves 18% of wall-clock at +2.4 millinats of val, about 0.4 s at their exchange rate (~1%).

**For Chrysalis.** The head is ~26.6 ms of a micro-batch (~23% at 12 layers, ~26% at 8 layers).
- Distinct targets per 16k-token micro-batch: ~4.5–5k. That is extrapolated from "~11k at batch 24" (~74k tokens),
  scaling as n^0.6. So P ≈ 8,192, or ≈ 18,432 in the bag phase (8 labels per position).
- Head time falls to ~4 ms (~8 ms in bags). Saved: bags 23,152 micro-batches × 19 ms, 8 layers 34,752 × 22.8 ms,
  12-layer stable 28,944 × 22.8 ms, decay 0.
- That is ~1.83 ks of 14.4 ks, or 1.146×. Less ~1% for quality: 1.13×.

Our full-softmax decay is 25% of steps against their 7%, so the recovery window is longer.

**Mechanism.** Early in training the model cannot use the full vocabulary's resolution (sampled_softmax.py). The
bias is that the normalizer misses the non-candidate mass. The stride sweep visits every row as a negative about every
1.4 steps here, and the full-softmax decay removes the bias where the final calibration is set. CORE scores likelihoods
under the full softmax, as modded-nanogpt's validation does.

**Cost.**
- Compute: a P × 768 row gather and an index-add into the fp32 head gradient, both negligible.
- Memory: −0.45 GB (the 4096 × V logits buffer becomes 4096 × P).
- Engineering, moderate:
  - a numpy candidate builder on the loader thread (bitmap plus stride sweep, as modded-nanogpt's CandidateBuilder);
  - targets remapped to candidate positions;
  - K1 run with V → P;
  - S-label bags kept inside C;
  - a P schedule;
  - one test that P = V reproduces today's loss bitwise.

**Overlaps.**
- The FP8 head row: once the head is sampled, FP8 only matters in the decay.
- 06-tokenizer's output-vocabulary row: a larger output vocabulary costs nothing extra in the stable phase.
- 14-speedruns' prefix-token loss: prefix targets outside C are dropped, as modded-nanogpt does.
- No interaction with MoME, NITP, depth growth or the softcap.

**Below high because:**
- one group and one scale (124M);
- val loss only, no benchmarks;
- n=2 removal legs, mixed with a kernel change and a fixed-max-LSE trick.

No independent modern replication turned up. The older sampled-softmax literature (e.g. 1512.04906) predates
current LMs.

## 2. FP8 LM head — 1.07×, low

**What.** K1's three `torch.mm` calls (logits, grad_h, grad_w) become FP8 GEMMs, with K1's structure kept:
- MXFP8 through cuBLASLt (TN-only on sm_120, so W is quantized in both layouts once per step), or tensorwise;
- the CE kernel writes the logit gradient in FP8, with a static bound |g| ≤ 1/n;
- the weight gradient stays accumulated in fp32.

**Speed.** gemm_bench at the lm-head shape: "C lm-head 16384 1024 65536 | 218 441 441 401 | 2.03" (500 W box) and
"227 493 493 418 | 2.17" (575 W box), so FP8/BF16 is 2.03–2.17×. The head GEMMs go ~23.6 → ~11.2 ms, saving 12.4 ms
on all 115,808 micro-batches: 1.436 ks of 14.4 ks, or 1.11×.

**Quality: the evidence conflicts, mostly negative.**
- **Positive, 124M.** modded-nanogpt track 1 row 19: "FP8 head, offset logits, lr decay to 0.1 instead of 0.0", 3.4 →
  3.142 min (three changes together). Every later track-1 record kept the FP8 head (static scales, softcap).
- **Negative replication, 350M (1024 wide), same project.** Track 2 record 7 README: "1. remove FP8 lm head,
  6710→6450 steps, ~0 wall clock change". The FP8 head cost 4% more steps to the same val loss. The current
  train_gpt_medium.py has "self.use_fp8 = False # turn off fp8 for now -> requires tuning of scales which hasnt been
  done on medium track".
- **Negative, independent.**
  - torchao's MXFP8 MoE training (Llama4 Scout, GB200) excludes the output layer: "output embedding projection is too
    sensitive to low precision, adversely impacts convergence".
  - 2405.18710 §4.1 (GPT-2 124M, MS-AMP simulation): "The differences are much greater when the LM head is included
    in the quantization, indicating that parts of the model are highly sensitive".
  - NVIDIA's MXFP8 recipe (2506.08027): "The input embedding layer and the final output-projection layer are also in
    BF16 or FP16".
  - DeepSeek-V3 (§3.3) and Puro-2B also keep the head in BF16.

**Held equal (track 2 #7).** The same model, data and target loss (2.92). Steps were cut to the BF16 head's
requirement, and wall-clock came out equal.

**Expected.** 1.11× speed × ~0.96 quality (track 2's 4% steps, the closest-width measurement) = 1.07×. Our head is
33% of FLOPs against ~15% in a 350M model, so the speed side is larger here than where it broke even. The softcap (15)
bounds the logits, and MXFP8's 1×32 scales are finer than modded-nanogpt's static tensorwise scales. Both could make
the quality cost smaller, but neither has been tested.

**Cost.**
- Memory −0.15 GB (FP8 logit gradient, W in two FP8 layouts).
- Engineering moderate: scaled_mm calls, the CE kernel writing FP8 in two layouts, a test against the BF16 head.

**Overlaps.** With row 1 in place it adds ~1.03×, decay phase only. It only pays if its quality cost is under ~2%.

**Below high because:** three groups found the head precision-sensitive, the one positive result is a single scale,
and there are no benchmarks.

## 3. MXFP8 experts at 768 wide (routed + shared) — 1.06×, medium-high

**What.** K6 is rewritten on `tl.dot_scaled` with MXFP8 operands (E4M3 data, E8M0 scale per 1×32 block).
- That makes Triton emit sm_120's `mma.sync … kind::mxf8f6f4.block_scale`. Plain FP8 `tl.dot`, which K6's FP8 path
  uses today, runs at half that rate.
- Quantization is fused into the dispatch gather, the SwiGLU output and the combine backward.
- The shared expert is folded in as an always-on 33rd group.
- The already-FP8 projections move from tensorwise to MXFP8 under the same recipe (same speed, finer scales).

**Speed evidence.**
- 5090 raw MMA, from aidxhxr/5090-blackwell-kernels (single repo, updated 2026-10-02):
  - "The plain e4m3 mma.sync with fp32 accumulate measures 517 TFLOPS, twice bf16";
  - "a raw mma.sync loop gives 1014 TFLOPS for kind::mxf8f6f4.block_scale with unit scales".
- pytorch/ao #4932 (2026-09-22): "sm_120 silicon executes block-scaled MMA fine: the TN MXFP8 GEMM runs at 3.2x bf16
  on an RTX 5060 Ti".
- Triton issue #7550, "tl.dot_scaled actually using fp16 mma on the 5090 RTX", is closed by the native sm_120
  block-scale lowering (PR #7918).
- CUTLASS ships sm_120 example 87c (FP8 grouped GEMM, groupwise scales) as the per-arch fallback.
- Ours, results/2026-09-30_moe_fp8: "1024 8192 3.28 ms 2.83 ms" (BF16 vs plain-rate tensorwise FP8, per layer, same
  FLOPs as 768×16k): "from 1024 it saves 14-17% of MoE time".
- torchao on B200 (Llama4 Scout): the MXFP8 grouped GEMM is "~1.8x faster than compiled bf16 … 1.43x faster MOE layer
  and 1.2x faster e2e training … when we use MXFP8 for the shared expert linear layers as well, we reach 1.3x e2e
  training speedup".

**Quality evidence.**
- NVIDIA, 2506.08027:
  - 8B on 15T tokens: "There is less than 0.50% difference between MXFP8 and BF16 validation perplexity values
    throughout the pre-training run";
  - 16B MoE with 2.5B active on 1T tokens: "The final loss of the MXFP8-trained MoE model is within 0.1% of
    BF16-training";
  - "Downstream task evaluation scores match between MXFP8 and BF16 sessions" (MMLU 5-shot, 9 reasoning tasks);
  - E4M3 for gradients too.
- torchao: "equivalent convergence to bfloat16" (Scout, 3k steps); Llama3-70B MXFP8 is "equal to slightly better".
- DeepSeek-V3 §3.3, fine-grained FP8 experts: "the relative loss error of our FP8-training model remains consistently
  below 0.25%".
- Puro-2B §3.2, on RTX 5090s through TE's native MXFP8 path: "blockwise FP8 increases validation loss by
  0.0031–0.0039 relative to BF16 across the five tested model sizes … 98.0% BF16-equivalent compute retention".
- Ours, at 512 wide with tensorwise scaling: "FP8 costs +0.007 nats at the end (~1.5% compute)".

**For Chrysalis.**
- The expert GEMMs are 5.11 TFLOP per micro-batch, ~26–32 ms in BF16.
- At ~2× (cuBLASLt-class FP8 at our shapes is 2.0–2.9×), less ~0.25 ms/layer of fused quantization, the saving is
  ~0.85 ms per MoE layer.
- 11 layers in the 12-layer phases and 7 in the 8-layer phases: ~0.89 ks of 14.4 ks, or 1.066×.
- Less ≤1% for quality: 1.06×.

**Cost.**
- Memory roughly neutral: FP8 weight copies in two layouts replace the bf16 copies, and the FP8 activation stash
  saves ~0.5–1 GB.
- Engineering is the largest in this lane: K6 forward, dgrad and wgrad (scales along tokens for wgrad), 1×32
  quantize kernels both ways, sm_120 scale layout, and a numerics test against the BF16 K6.
- Portability: `tl.dot_scaled` also lowers natively on sm_100. sm_90 has no MX, so it keeps blockwise `tl.dot`
  (RECIPE.md §Kernels: Triton first).

**Overlaps.**
- 01-moe's finer experts (128 × 256, top-6 + 2 shared): smaller tiles and 6 token copies make quantize-before-expansion
  mandatory. The block-scaled rate is what keeps the finer MoE affordable.
- research/11's NVFP4 note implied a smaller expert share ("~1.05–1.08× at best" for FP4 experts). The FLOP count
  above (experts are 34% of micro-batch FLOPs) contradicts it; the rung-B profile settles it.

**Below high because:** the speed at our grouped shapes on sm_120 rests on one measurement of a weaker kernel (plain
rate, tensorwise, with a permuted copy). The quality evidence is high on its own.

## 4. CUDA graphs plus host cleanup — 1.05×, low-medium

**What.**
- Capture each micro-batch's forward + backward, and the optimizer step, as CUDA graphs: one per phase (bags,
  8 layers, 12 layers), recaptured after the depth growth.
- Pad cu_seqlens to a fixed maximum document count, and fix FLA's grids (or use FlashQLA).
- Feed static input buffers from the loader.
- Move clip_grads' host sync to a device-side skip.
- `gc.freeze(); gc.disable()` around the loop, as ANVIL2 does.

**Source quotes.**
- modded-nanogpt #92 removal table: "| fwd/bwd CUDA-graph runners | +2.99 | +0.0 | 2 | **+2.99** |" and "| optimizer
  tail graphs (tgr) | +0.84 | +0.5 | 3 | **+0.92** |". That is 7.5% + 2.1% of a 40 s run, at equal val.
- ANVIL2 README: "automatic Python garbage collection is frozen and disabled for the timed loop".
- Megatron-Core MoE report (2603.07685, §4.3.6):
  - "In MoE training, CPU overhead often becomes the dominant performance bottleneck."
  - "we achieve 10% end-to-end speedup with about 7 GB extra memory on DeepSeek-V3 GB200 training."

**Held equal.** Identical kernels, so the numerics are bitwise identical by construction. Both sources run far
smaller per-GPU work per step than ours (33 ms steps; GB200 under heavy parallelism).

**For Chrysalis.** The host is 1.56× faster than the GPU per micro-batch (74.8 vs 116.9 ms), so steady-state
starvation should be rare. But the real step is 12% slower than the profile implies (2.233 vs 1.961 s).
- Candidates for the gap: loader-thread GIL contention, Python GC, per-step syncs, launch gaps between ~thousands of
  small kernels, and real varlen packs.
- Graphs remove all but the last. Estimate 1.05× (range 1.02–1.10).
- K6 and Quantile Balancing are already sync-free (device tile map), which is the hard part in Megatron's account.

**Cost.**
- Memory: +1–3 GB of graph pools (11 GB of headroom today).
- Engineering high: the static-shape varlen path, FLA grid padding, capture per phase, the optimizer graph, and
  Triton and TunableOp tuning before capture.

First step: an nsys timeline of three real steps on the box shows the GPU-idle share, which is this row's ceiling.

**Below high because:** no measurement in a GPU-bound single-GPU regime like ours, and the mechanism's size here is
unmeasured.

## 5. Train on 575–600 W hosts — 1.04×, medium-high

**Source data.**
- Ours, gemm_bench:
  - 575 W box: "sustained bf16 8192^3 for 20 s: first 215, last 213, min 213 TFLOPS" at "2550 MHz … 575.00 W";
  - 500 W box: "first 201, last 199, min 198 TFLOPS" at "2370 MHz … 500.00 W".
  - That is +7% on sustained GEMMs. research/12: "The rented 5090 is capped at 500 W (600 W default); clocks sag
    under sustained load."
- zenn.dev sweep (2026-08-29, one card), 575 W vs 500 W:
  - Unsloth SFT 5,202 vs 5,003 tokens/s (96.2%);
  - ConvNeXt training 97.5%;
  - SDXL 97.1%.

**Held equal.** zenn: same card and workload, only the power limit changed. Ours: same benchmark on two hosts (a
confounded comparison).

**Mechanism.** The power cap sets the SM clock. Our step is about half GEMM-bound, so +3–5% end-to-end at
identical numerics.

**Cost.** None in compute or memory. Check `nvidia-smi -q -d POWER` on each rental and reject capped hosts.

**Below high because:** no end-to-end Chrysalis measurement at both limits.

## 6. FlashQLA Gated DeltaNet kernels — 1.02×, low-medium

**Source.** FlashQLA (QwenLM, MIT license):
- README: "achieving **2-3× forward speedup** and **2× backward speedup** over the FLA Triton kernel".
- "[2026-09] … v0.1.3 — adds … the SM120 backward path".

benchmark/benchmark_results_5090.txt (torch 2.12.1, FLA 0.5.2, our versions):
- Forward, 16–32k tokens: 1.6–2.8× (e.g. h 4/16 "8192x4": FLA 1.397 ms vs 0.587 ms).
- Backward, hk4_hv8 at 8k tokens: "8k_4seq … 0.618ms 0.831ms 1.34x" but "8k_8seq … 0.587ms 0.613ms 1.05x".
- Backward, hk8_hv16: "8k_8seq … 1.776ms 1.089ms 0.61x", a regression with many sequences.

FLA 0.5.2's FlashQLA backend gates it out of sm_120: "FlashQLA requires NVIDIA SM90 or SM100". It has to be called
directly.

**For Chrysalis.** Our tuned FLA takes 1.023 ms per layer forward + backward (6 heads, 16k packed tokens).
- Assumptions: forward ~2× faster; backward 1.0–1.25×, because our packs carry many documents.
- That is ~0.17–0.3 ms per layer over 9 (or 6) GDN layers: 1.01–1.02×.

**Cost.**
- Engineering low: pip install, a direct call, bench/fla_gradcheck.py against the fp32 reference, an A/B on real packs.
- Numerics are a reformulation ("without sacrificing numerical precision"), not bitwise.

**Below high because:**
- vendor benchmarks only;
- the SM120 backward is a week old;
- the many-document case can regress.

---

## Checked, not added

- **Gram Newton–Schulz** (Dao-AILab, 2026): "40-50% reduction in the runtime of the orthogonalization step". It is
  "mathematically identical" up to rounding, but needs restarts and fp16, and its kernels are CuTeDSL for Hopper and
  Blackwell datacenter parts only. Newton–Schulz is ~60 of our 90 ms optimizer step (~3% of a step), so ~1.01×.
  Below the bar.
- **8-bit attention for training** (SageAttention3, 2505.11594): "8-bit attention achieves lossless performance in
  fine-tuning tasks but exhibits slower convergence in pretraining tasks". Attention is ~4% of our step. Dropped.
- **Cut Cross-Entropy gradient filtering** (2411.09009): no pretraining-from-scratch experiments. The filter relies on
  "less than 0.02% of elements are non-zero" in trained models, which is false early in pretraining. Row 1 covers the
  same cost. Dropped.
- **2:4 activation sparsity** (2503.16672): "up to 1.3x faster Feed Forward Network (FFNs)". It requires squared-ReLU
  (14-speedruns' ReLU² row) and competes with FP8 for the same GEMMs. Only revisit if ReLU² lands.
- **NVFP4:** no new evidence that overturns the brief's ruling.
- **FP8 for attention K/V projections:** too small to net a gain (torchao excludes Wk/Wv for this reason).
- **Smaller items, each ≤1.5%:**
  - shipping compile/autotune caches (startup 170 s plus ~15 s at growth, ~1.3% of a run);
  - Inductor coordinate-descent tuning;
  - a fused GDN prologue (conv, L2 norm, gates);
  - removing the remaining tensorwise amax passes, which MXFP8 in row 3 does anyway.
- **Bigger micro-batches** (11 GB free): a measurement, not a lever. They amortize host and launch overhead if row 4
  is not built.
- **Overlapping two micro-batches on one GPU** (NanoFlow-style, transferred from serving): no training evidence found.

## Sources

- modded-nanogpt: README record tables (track 1 #19, #67, #89–#92; track 2 #7);
  records/track_1_short/2026-08-30_ANVIL2/README.md; track_1_short/sampled_softmax.py; train_gpt_medium.py;
  records/track_2_medium/2025-04-16_Record7/README.md — https://github.com/KellerJordan/modded-nanogpt
- Recipes for Pre-training LLMs with MXFP8 — https://arxiv.org/abs/2506.08027
- MXFP8 MoE training, Llama4 Scout (2026-03-12) — https://pytorch.org/blog/mxfp8-training-for-moes-1-3x-training-speedup-vs-bf16-for-llama4-scout-on-gb200-cluster-using-torchao-and-torchtitan/
- MXFP8 at 2K scale (2025-09-03) — https://pytorch.org/blog/accelerating-2k-scale-pre-training-up-to-1-28x-with-torchao-mxfp8-and-torchtitan-on-crusoe-b200-cluster/
- DeepSeek-V3 §3.3 — https://arxiv.org/abs/2412.19437
- Puro-2B — https://arxiv.org/abs/2608.27370
- To FP8 and Back Again — https://arxiv.org/abs/2405.18710
- Megatron-Core MoE report §4.3.6 — https://arxiv.org/abs/2603.07685
- RTX 5090 raw MMA rates — https://github.com/aidxhxr/5090-blackwell-kernels
- sm_120 MXFP8 cuBLAS layout — https://github.com/pytorch/ao/issues/4932, https://github.com/pytorch/pytorch/issues/198126
- Triton native sm_120 dot_scaled — https://github.com/triton-lang/triton/issues/7550 (PR #7918)
- CUTLASS sm_120 grouped groupwise FP8 — https://github.com/NVIDIA/cutlass/tree/main/examples/87_blackwell_geforce_gemm_blockwise
- RTX 5090 power-limit sweep — https://zenn.dev/holy_fox/articles/572083c130ce46
- FlashQLA — https://github.com/QwenLM/FlashQLA (benchmark/benchmark_results_5090.txt); FLA 0.5.2 backend gate in
  fla_core-0.5.2 fla/ops/gated_delta_rule/backends/flash_qla.py
- Gram Newton–Schulz — https://tridao.me/blog/2026/gram-newton-schulz/
- SageAttention3 — https://arxiv.org/abs/2505.11594; Cut Cross-Entropy — https://arxiv.org/abs/2411.09009; 2:4
  activation sparsity — https://arxiv.org/abs/2503.16672
- Ours: research/11, research/12, kernels/linear_ce.py, kernels/gdn.py, kernels/grouped_gemm.py, chrysalis/model.py
  (`to_fp8`, `FP8_MIN_ELEMS`), results/2026-09-30_moe_fp8, results/2026-09-30_0358 and 2026-10-01_1538 gemm_bench,
  results/2026-10-02_chrysalis-4-rerun/log.jsonl
