# Chrysalis 4: what Chrysalis 3 taught us, and the next run (2026-10-02)

## Chrysalis 3, the result

Chrysalis 3 was Chrysalis 2's recipe plus token superposition: bags of 8 tokens for the first 30% of steps. It used
the same 1.9B positions and 1.55e18 FLOPs, and took 4.95 GPU-hours. Data: results/2026-10-02_chrysalis-3/.

| at step 7,238 | Chrysalis 1 | Chrysalis 2 | Chrysalis 3 |
|---|---|---|---|
| validation loss | 2.1407 | **2.1015** | 2.1042 |
| CORE | 0.1303 | **0.1486** | 0.1336 |
| CORE answer loss | 2.894 | 2.884 | **2.862** |

- **Loss: a tie.** Chrysalis 3 finished 0.003 behind, inside the ±0.014 paired noise; its compute multiplier was
  0.99×. The gap was +0.416 at step 2,250, right after the bag phase. It shrank to +0.033 by 3,750 and +0.013 by
  5,000, and reached about zero during the decay.
- **CORE: −0.015, almost all one task.** BoolQ fell 0.305 (centered) and CommonsenseQA 0.125. The other 20 tasks
  average +0.005. BoolQ is a yes/no task whose small-model scores swing on answer bias. CORE answer loss, which is
  smooth, came out better (2.862 against 2.884).
- **By source,** the bag model was better on code (−0.018), FinePhrase (−0.015) and Ultra-FineWeb styles (−0.013).
  It was worse on FinePDFs (+0.056) and Nemotron specialized (+0.015).

## Why superposition didn't pay here

The superposition paper ([arXiv 2605.06546](https://arxiv.org/abs/2605.06546)) found 1.8× less compute at 3B and
2.6× at 10B-A1B (equal loss), and 0.07 lower loss at 270M and 600M (equal FLOPs). It used bags of 6 for 30% of
steps; we used 8 for 30%. Its sweep finds bag sizes 6–8 equivalent, and 20–40% of training the best range. So our
settings were inside its recommended range. Three things in our setup weren't in its runs:

1. **The bag phase skipped our MoME memory.** chrysalis/model.py ran MoME only on single tokens. Chrysalis 3's
   memory tables sat untrained for the first 2,171 steps, then started from scratch at the switch. MoME is one of
   the levers that made Chrysalis 2 (1.36×/1.07×/1.10× in its screens). So Chrysalis 3 wasn't quite "Chrysalis 2
   plus superposition".
2. **The bags re-read our data.** Each source's prepared pool held 0.4–0.6B tokens, sized for Chrysalis 2, which read
   each source 0.4–0.75 times. Bags of 8 for 30% of steps read 3.1× the positions' worth of text. So Chrysalis 3 read
   Essential-Web HQ 2.41 times, DCLM 2.25, FinePDFs 1.57, and every source but Nemotron at least once. The paper's
   premise is more text per FLOP; we gave it the same text again. FinePDFs, the source the decay leans on most (20%),
   came out worst.
3. **Recovery took most of the rest of the run.** After the switch the paper's models rejoin the baseline in a small
   slice of a 20,000+ step run (8× our batch). Ours took ~2,800 of the remaining 5,067 steps. Either the recovery
   costs a roughly fixed amount of training, which longer runs absorb, or our architecture recovers slowly. Gated
   DeltaNet, Attention Residuals and depth growth were all untested in the paper.

What it says about the future: superposition matched a recipe that took 12% less compute than Chrysalis 1, while
handicapped by points 1 and 2. That's a reason to fix it and keep it, not a measured win.

## Fixes made for Chrysalis 4

- **MoME trains through the bag phase.** A bag reads the mean of its tokens' memory rows, the same way its input is
  the mean of their embeddings (chrysalis/model.py, MoME.forward). The slot choice and gates depend only on the
  hidden state, so a bag's read is exactly the mean of its tokens' reads. Every token in a bag gets a gradient.
  Test: tests/test_model.py::test_mome_bags.
- **Bigger data pools.** prep/data.py gained `--out` to build a bigger pool beside the live one. Sizes for bags of
  8 over 30% of 7,238 steps, with ~15% to spare: Essential-Web HQ 1.7B, DCLM 1.35B, FinePDFs 0.75B, FinePhrase and
  Ultra-FineWeb styles 0.7B each, Ultra-FineWeb Q&A 0.67B, code 0.57B, math 0.52B. No source is read more than once.

## Screens (one hour of GPU time)

Each arm changes one thing against Chrysalis 2's recipe: MoME, depth growth to 12 layers at 50%, LR 0.004
(experiments/screen_c4.sh). Arms are paired with the baseline: same seed and data order. They run at 384 and 512 wide
on the 5-tokens-per-parameter schedules of the earlier screens (204 and 492 steps), including the decay.

| arm | change | prior evidence |
|---|---|---|
| emb | input embedding at 10× LR (0.04), no weight decay | nanochat and modded-nanogpt train embeddings at 0.2–0.6. At our 0.004 with weight decay 0.1, a rarely seen token's row shrinks ~18× over a run |
| mome | one memory row per token (65,536) at the MoME paper's table LR (0.2, 50× the base) | MoME paper ([arXiv 2609.15126](https://arxiv.org/abs/2609.15126)): CORE +0.014 at 135M, +0.030 at 350M at those settings. We ran 32,768 shared rows at 0.02 |
| decay | learning-rate decay over the last 50% instead of 25% | nanochat's largest "free win" was a longer warmdown (0.2 → 0.4; it now uses 0.65); modded-nanogpt longer cooldowns won at 124M and 350M |
| wd | weight decay 0.25 instead of 0.1 | nanochat's Muon sweep: optimal weight decay ∝ 1/width², 5–14× our per-step decay at width 768 |

**Decision rules, written before any result.** Paired noise at 384 wide is 0.014 in final validation loss; the
3-seed noise floor for CORE is 0.027.
- An arm goes into Chrysalis 4 if its final validation loss is lower than the baseline's at every size it ran, by
  more than the paired noise at one or more of them, and its CORE is no lower than the baseline's minus 0.027 at
  any size.
- Schedule arms (decay, wd) are judged on final validation loss and CORE, not on the compute multiplier.
- Superposition itself can't be judged by a 204-step screen: its bag phase would be 61 steps, and its recovery
  took ~2,800 steps at full scale. Its evidence is Chrysalis 3 at full scale, plus the two fixes above.

## What the research turned up (2026-10-02, five research agents; primary sources)

**Adopt if the screens agree.** Each of these has evidence at several scales, and the code is in:
- **MoME at its paper's settings** ([arXiv 2609.15126](https://arxiv.org/abs/2609.15126)): one row per vocabulary entry and a table LR of 0.2.
  - We ran 32,768 shared rows (two tokens per row) at 0.02.
  - The paper reports CORE gains at 135M and 350M, and beats value embeddings up to 0.6B.
- **MoE balancing over the whole batch.** Our Quantile Balancing solved on each 16k-token micro-batch: 4 sequences, re-set 16 times per step. That's the worst setting in Qwen's balancing study ([arXiv 2501.11873](https://arxiv.org/abs/2501.11873)).
  - Qwen measured at 3.4B, 15B and 43B total, 120B tokens. At 0.6B active, bias balancing improved PPL from 8.52 to 8.08, plus MMLU +1.4 and GSM8k +1.8 (balance size 4 → 512 sequences).
  - DeepSeek-V3 reports batch-level balancing at −0.005 loss (1B, 3B). Kimi K3 solves once per step over the global batch.
  - Now `moe_global_balance`: one solve per optimizer step over every micro-batch's sampled scores.
- **A longer decay.** Fantastic Optimizers ([arXiv 2509.02046](https://arxiv.org/abs/2509.02046)), Muon at 130M–520M with linear decay:
  - 20% decay costs +0.05 against 80–100%, 40% costs +0.016–0.028, and 60% costs +0.004–0.013.
  - D2Z ([arXiv 2502.15938](https://arxiv.org/abs/2502.15938)), nanochat and modded-nanogpt agree. Our 25% 1−√ decay is worth roughly a 35–40% linear one.
- **A higher embedding LR.** Every tuned Muon hybrid runs the embedding 40–175× above the head; we run them equal (0.004).
  - Our N(0,1) embedding also had weight decay, so a rare token's row shrank ~18× over a run.

**Doesn't pay here:**
- **NVFP4.** On this RTX 5090, FP4 GEMMs run (cuBLASLt through `F.scaled_mm`, Triton `tl.dot_scaled`), but no training path works. torchao's NVFP4 training fails: the 5090 has no hardware stochastic rounding.
  - Measured at our shapes, the layers that are FP8 today spend 9.1 ms of a 156 ms micro-batch in GEMMs, so the end-to-end ceiling is 1.03×. Adding the experts would reach ~1.05–1.08× at best.
  - A loss gap above ~0.012 would cancel it, and there's no evidence at our scale. Probe scripts: /root/nvfp4-probe on the box.
- **Muon variants.** NorMuon, Polar Express, Muon+, MuonEq and AdaMuon are all ≤1.02× in independent replications, or unreplicated (Muon²).
- **Batch size.** 262k sits between the optimal and critical batch under every scaling law checked.
- **KDA or GDN-2 instead of Gated DeltaNet:** no controlled multi-scale win.
- **LatentMoE.** Its gain is finer experts in disguise, and it saves cross-GPU traffic we don't have.

**For Chrysalis 5** (promising, but more than tonight's work or screen budget):
- **Short causal convolutions** at the MoE output and attention keys: Marin, −0.029 loss at d768 (1.13× net of speed); Canon on GDN at 1.3–8B.
- **More rephrased data from step 0, chosen by format** (math, table, FAQ; 50–60% synthetic): the FinePhrase study measured gains at 0.5–6.2B over 9 seeds.
- **Finer experts at the same parameters** (64 × 256 wide, top-6): 1.06–1.10× per FLOP (Ant Group's law, Marin), if our kernel holds speed at width 256.
- **Weight decay 0.2–0.3 for Muon** (Power Lines, Fantastic Optimizers). AdamW β2 0.95 → 0.99.

## Screen results

The first try of round 1 ran out of GPU memory at the depth growth, because a test I ran alongside took 2.9 GB. It
was rerun with nothing else on the card. At 384 wide, final values (step 203), paired with the baseline:

| 384 wide | val loss | Δ | CORE | answer loss | knowledge / reading / reasoning answer loss |
|---|---|---|---|---|---|
| baseline | 3.3492 | | 0.0363 | 4.909 | 7.87 / 5.48 / 1.94 |
| MoME at the paper's settings | **3.1965** | **−0.153** | 0.0382 | **4.649** | 7.56 / 4.85 / 1.80 |
| balancing once per step | 3.3451 | −0.004 | 0.0485 | 4.823 | 7.71 / 5.24 / 1.88 |

- **MoME at the paper's settings passes**, by 10× the paired noise, and it's better on every slice.
- **Once-per-step balancing doesn't qualify under the rule.** It's better everywhere: answer loss −0.086, beyond
  its paired noise of 0.035, and CORE +0.012. But its validation gain is inside the noise. Its published gains come
  from much longer runs (Qwen at 120B tokens), so it gets a longer screen for Chrysalis 5.
- **The embedding at 10× LR:** only the first, crashed try reached step 100, where it was 0.02 worse. It wasn't rerun.
- **A 50% decay fails clearly:** val 3.4737, +0.125 against the baseline. CORE is 0.0398 (noise) and answer loss is
  5.001, worse. In our recipe a 50% decay starts at the depth growth (50%), so the new layers never train at peak
  LR. The literature's decay gains come from runs without depth growth. The decay stays at 25%.

## Chrysalis 4

Chrysalis 4 is Chrysalis 2's recipe, the same model, 7,238 steps and 1.9B positions, with three changes. Every
other setting (mixes, LR, batch, decay, depth growth) is unchanged, so it compares straight against Chrysalis 2 and 3
at equal compute.

1. **MoME at the paper's settings:** `mome_rows=65536` (one row per token) and `--table-lr 0.2`. It passed the
   384-wide screen by 10× the noise; the 512-wide result is below.
2. **Token superposition, fixed:**
   - bags of 8 for the first **20%** of steps (1,448), not 30%;
   - MoME trains through the bags (the default now).
   The paper is flat in the bag-phase share from 10% to 40% at bags of 8 (270M and 600M). 20% leaves 2,171 steps at
   peak LR between the switch and the depth growth, where Chrysalis 3's recovery was slow (its gap reached 0.03
   about 1,300 steps after the switch). It also lowers the text read to 2.4× the positions. Short screens can't
   judge superposition, since they only see the drop just after the switch. The judgment is this run against
   Chrysalis 2 and 3.
3. **Bigger data pools.** No source is read more than once: with bags of 8 over 20% of steps, every source is
   read 0.64–0.67 times (Nemotron specialized 0.12). The validation sets are the same files, token for token, so validation compares directly with Chrysalis 2
   and 3.

**Left out, with reasons above:**
- the 50% decay (worse);
- balancing once per step (positive, but inside the noise);
- the embedding LR (untested after the crash);
- NVFP4 (≤3% faster, unproven quality).

**Screen at 512 wide** (492 steps, paired):

| 512 wide | val loss | Δ | CORE | answer loss | knowledge / reading / reasoning answer loss |
|---|---|---|---|---|---|
| baseline | 2.7495 | | 0.0685 | 4.122 | 6.88 / 4.05 / 1.76 |
| MoME at the paper's settings | **2.7105** | **−0.039** | 0.0605 | **4.035** | 6.75 / 3.89 / 1.77 |

MoME at the paper's settings passes at both sizes: −0.153 at 384 wide and −0.039 at 512, beyond the paired noise
each time, and CORE within noise. The gain shrinks with size; part of that is that the baseline at 384 and 512 had
16,384 rows (4× fewer), against Chrysalis 2's 32,768 (2× fewer). So expect a smaller gain at 768 wide. Screening
took 63 minutes of GPU time in all.

**Memory.** A 40-step dry run at full size (bags, switch, growth, decay switch) peaked at 25.2 GB after growth,
against Chrysalis 3's 23.3. The scorer that shares the card peaks at 5.3 GB allocated on a Chrysalis 4 checkpoint
(halving its packed batch saves only 0.3 GB). Together that is ~32 GB on a 31.4 GB card at the first score after
growth. Recomputing the expert activations in the backward pass (`moe_recompute=1`) brings the peak to 23.5 GB, for
about 3% speed (83–92k against 86–95k tokens/s). The math is unchanged.

**Launched 2026-10-02 04:13 MDT:**

    rental/launch.sh chrysalis-4 --rung B --set engram_rows=0,mome_rows=65536,moe_recompute=1 --steps 7238 \
      --lr 0.004 --table-lr 0.2 --tst-frac 0.2 --tst-bag 8 --grow-at 0.5 --mix <Chrysalis 3's> --decay-mix <Chrysalis 3's>

**To beat (equal compute):**

| | val | CORE | CORE answer loss |
|---|---|---|---|
| Chrysalis 2 | 2.1015 | 0.1486 | 2.884 |
| Chrysalis 3 | 2.1042 | 0.1336 | 2.862 |

## Chrysalis 4, the result (finished 2026-10-02 09:20 MDT)

| at step 7,238 | val loss | val without code | CORE | CORE answer loss | GPU-hours |
|---|---|---|---|---|---|
| Chrysalis 1 | 2.1407 | | 0.1303 | 2.894 | 5.86 |
| Chrysalis 2 | 2.1015 | 2.1859 | 0.1486 | 2.884 | 4.95 |
| Chrysalis 3 | 2.1042 | 2.1912 | 0.1336 | 2.862 | 4.95 |
| **Chrysalis 4** | **2.0264** | **2.1656** | **0.1537** | **2.787** | 5.12 |

It's a straight upgrade on Chrysalis 2 and 3, at equal compute:

- **Validation is lower by 0.075 against Chrysalis 2.**
  - **It's lower on 7 of 9 sources.** Only Nemotron specialized (+0.036) is worse; FinePDFs is unchanged.
  - **Code carries most of it,** at −0.51: 0.58 lower right after the bag phase, about 0.5 lower from then on.
  - **That's not a leak:** none of the 13,312 code validation documents appear in any training shard. Chrysalis 3
    read even more code (repeated) and gained only 0.018, so it isn't data volume either.
  - **The likely cause is the token-indexed memory,** trained at 10× the LR through the bag phase, on templated
    synthetic code. Code was also MoME's largest per-source gain in the screens.
  - **Without code, validation is 0.020 lower,** beyond the noise.
- **Compute multiplier against Chrysalis 2 over the stable phase:** 1.10–1.47× with code, **1.07–1.17×** without it.
  Its final loss is below anything Chrysalis 2 reached.
- **CORE is 0.1537 against 0.1486,** +0.005, inside the noise but now clearly above GPT-3 Small's estimated 0.148.
  - Better: SQuAD +0.078, ARC-Easy, COPA, PIQA and Wikidata QA (+0.036–0.040).
  - Worse: BoolQ −0.079, Winograd −0.073, CommonsenseQA −0.050.
  - 14 tasks better, 7 worse.
- **CORE answer loss is 2.787 against 2.884,** the largest gap between any two runs so far.
- **Superposition works this time.** The bag phase ended at step 1,447. By step 2,000 Chrysalis 4 was already
  0.031 *ahead* of Chrysalis 2, and 0.07–0.10 ahead from step 2,500 to the decay. Chrysalis 3 at the same point
  was still 0.4 behind and needed ~2,800 steps to draw even. The memory training through the bags and the shorter
  bag phase removed the slow recovery.
- **GPU-hours are +3.4%,** for recomputing the expert activations (memory headroom for the scorer).

What this doesn't separate: superposition, the memory settings and the bigger pools all changed together. The
screens attribute −0.04 at 512 wide to the memory settings alone. A Chrysalis 4 without bags would isolate
superposition's share at full scale.

## After the run: the 3.4% GPU-hours, removed

Chrysalis 4 took 5.12 GPU-hours against Chrysalis 2's 4.95, about 3% slower per step in every phase. Two causes,
measured at full size:

| per step | positions/s | memory |
|---|---|---|
| 12 layers | 94.4k | 22.7 GB |
| 12 layers, expert recompute | 92.0k (−2.6%) | 21.0 GB |
| bags, MoME reading the bag | 93.3k (−1.4%) | 22.7 GB |
| bags, MoME skipped (Chrysalis 3) | 94.7k | 20.6 GB |

- **Expert recompute (−2.6%) is gone.** Only the scorer sharing the card needed it. The scorer held the experts' fp32
  weights, which only training reads; its expert kernels compute from the bf16 copies. Loading each checkpoint on
  the CPU and dropping those weights (`MoE.drop_masters`, `eval/core.load`) takes it from 5.32 to 3.66 GB. Scores on
  the same checkpoint are identical to every digit. Trainer plus scorer then fits with Chrysalis 3's margin, so
  Chrysalis 4's recipe runs at Chrysalis 2's speed.
- **MoME during the bags costs 1.4% of the bag phase, about 0.3% of a run.** It's the fix that made superposition
  pay off. A fused `embedding_bag` version was no faster (92.0k), so the plain masked mean stays.
- **Open: a grown model holds 2.5 GB more than a fresh 12-layer one** (25.2 against 22.7 GB). It is steady-state
  memory, not leftovers from the growth: freeing the old model properly and resetting the peak counter didn't change
  it.
