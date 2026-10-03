# 12. Lossless speedups, checkpoint scoring on the Mac, and the pretraining eval suite (2026-10-02)

Chrysalis 4's architecture was locked on 2026-10-02 (RECIPE.md, top). This round made it faster and leaner without
changing what it learns, moved checkpoint scoring off the training GPU, and replaced CORE-only scoring with a suite.

## Result

The same recipe as Chrysalis 4 (seed, data, schedule), rerun on the new code as `chrysalis-4-rerun`
(results/2026-10-02_chrysalis-4-rerun):

| | Chrysalis 4 | Rerun, new code |
|---|---|---|
| Wall-clock, the full 7,238 steps | 5.12 GPU-hours | **4.00 GPU-hours** (−22%) |
| Final validation loss | 2.0264 | **2.0260** |
| … without code | 2.1656 | 2.1651 |
| CORE, standard (CUDA, 500 per task) | 0.1537 | 0.1623 |
| CORE answer loss | 2.7869 | 2.7789 |

Part of the wall-clock gain is the scorer leaving the box (it took ~3% of a run and forced MoE recompute, 2.6%).

Throughput by phase, paired 160-step runs from the same seed (bags 0–31, 8 layers to 79, 12 layers, decay from 120):

| Phase | Before | After | |
|---|---|---|---|
| Bags | 131.7k positions/s | 155.9k | +18.3% |
| 8 layers | 133.7k | 162.0k | +21.2% |
| 12 layers | 94.5k | 117.7k | +24.6% |
| Decay | 94.2k | 117.1k | +24.3% |

One 12-layer micro-batch (`bench/profile_step.py`, interleaved A/B): forward and backward 157.4 → 116.9 ms, optimizer
step 202.3 → 90.2 ms, host enqueue 106.4 → 74.8 ms. Peak memory in 12-layer training 25.2 → 21.1 GB.

## What changed (all numerics-equivalent)

- **MoE** (kernels/grouped_gemm.py): tokens read and written by index (no expert-sorted copy), expert weight gradients
  accumulated in place, reordered launch grids, 8-bit sort keys. Outputs and weight gradients bitwise equal to the
  copy-based version; the input gradient within 9.5e-7.
- **Attention Residuals** (kernels/depth_attn.py): each call hands its sources to the next, so their gradients sum
  inside the kernel; a persistent backward; per-query outputs. Within fp32 rounding of the reference.
- **Embedding, LM head, MoME tables:** gradients added straight into `.grad` (sorted indices for the embedding,
  atomics for MoME as Inductor's scatter already was). LM head: one reused logits buffer, the first chunk writes, an
  even launch grid for the loss kernel (bitwise).
- **Gated DeltaNet:** wider autotuning for FLA's two state kernels, which sized the 5090 as a small-memory GPU
  (kernels/gdn.py; bitwise, −1.15 ms per micro-batch).
- **Dense GEMMs:** cuBLAS algorithms chosen per shape by TunableOp, accepting only bitwise-equal ones; FP8 weight
  copies made once per optimizer step (bitwise equal to torchao; refreshed by an optimizer hook, since fused AdamW
  doesn't bump version counters); output gates beside qkv (kernels/fp8.py, `tune_gemms`).
- **Optimizer and loop:** Muon's momentum and update as Triton kernels, Newton–Schulz's elementwise work fused around
  the same cuBLAS matmuls, small gradients added with one foreach, clipping without the ×1.0 pass, FLA's chunk indices
  built by the loader (no host sync). All bitwise. The Triton Newton–Schulz (`optim.TRITON_NS`) is not bitwise (another
  summation order, closer to float64) and stays off pending the user's call.
- **Memory:** the growth step kept the old AdamW and graph alive through its first step (2.5 GB). Opt-in
  `recompute_depth` (−1.2 GB, +2.1% time) lets 768×20 fit.

## How "lossless" was checked

- **Op level:** every changed op against its PyTorch reference, bitwise or within fp32 rounding (tests/).
- **End to end, short horizons:** two baseline runs from the same seed are bitwise for 3 steps and drift by 1e-3 by
  step 10, then chaotically (0.1–0.4 by step 100), so long paired runs can't certify anything. Compared instead: steps
  0–10 from scratch, and 8 steps from shared checkpoints before growth (step 80) and before decay (step 120), each
  next to the baseline against itself. The new code stayed inside that noise (e.g. growth: 6.5e-4 vs a 1.4e-3 floor)
  and its mean offset was within one standard deviation of zero in every window (no systematic bias).
- **At scale:** the full rerun above.

## Checkpoint scoring on the Mac

The box keeps every 1,000-step checkpoint (rental/keep.sh); eval/follow.py copies each to the Mac, scores it and sends
the scores back to the dashboard. The training GPU no longer shares anything.

Mac CORE (500 per task, one Chrysalis 4 checkpoint): ~2 h 20 min → 230 s, in 4.6 GB (it once reached 43.7 GB and
crashed the window server). Fused Metal kernels reproduce PyTorch's MPS ops bitwise; agreement with the CUDA scorer:
CORE −0.0007, answer loss −0.0001, 33 of 9,345 examples differ (the earlier Mac scorer: 29), worst task Winogrande −6.

## The eval suite (`eval/core.py suite`, version `2026-10-02b`)

Likelihood only, nothing generated: CORE's 22 tasks, MMLU (1,000 questions: the likeliest answer text per byte, and
bits per byte of the right one), bits per byte of 500 GSM8K and 500 MATH reference solutions and HumanEval's 164, and
passkey retrieval at 1K/2K/4K tokens.

- **Few-shot examples fixed per task and cached once** (Seq.prefix: each layer's keys and values, the DeltaNet state
  and convolution tail), so every question continues the cache instead of re-reading ten demonstrations: CORE's
  tokens 5.70M → 1.57M. Fixed examples read higher than the standard's per-question draws (0.1787 vs 0.1529 on
  Chrysalis 4's final checkpoint), so the standard CORE stays the anchor for final checkpoints (eval/core.py on CUDA).
- **Sized by signal:** each task's signal against its binomial noise over Chrysalis 4's checkpoints set its examples
  (CORE_N): strong tasks keep SNR ≥ 3 with 100–250; flat or backwards-moving ones (Winogrande, LSAT, BoolQ, COPA)
  gain nothing from more. CORE's standard error ~0.0095.
- **Time per checkpoint on the Mac:** ~60 s (8 layers) to ~80 s (12 layers), from 154 s for the first version.
- **Engram (Chrysalis 1)** looks back along each document too (tree_taps, shared with Gated DeltaNet's convolution),
  so it shares prompts and continues the cache like the rest: 352 s → 90 s per checkpoint. Step 2,000 against the
  slow path: CORE −0.0009, answer loss +0.0008, 4 of ~5,000 answers flipped, everything else identical.

## Open

- Memory within 1.85 GB and no UI lag need small packs, which the MoE makes slow on MPS: `torch._grouped_mm` reads its
  offsets on the host (11 syncs per pack), and below 2K tokens the MoE runs every expert densely. A grouped matmul that
  takes device offsets comes first; then the embedding and MoME tables memory-mapped and gathered per pack.
- The CUDA scorer has no prompt cache yet (FLA takes initial states; attention would need the cached keys).
- `moe_bf16_copies=False` (−0.83 GB, +1.9% time) is built but not merged.
- The rented 5090 is capped at 500 W (600 W default); clocks sag under sustained load.
