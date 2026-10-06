| Lever | Expected | Confidence | Evidence |
|---|---|---|---|
| Value residual (into the Gated DeltaNet layers; MoME already covers the attention layers) | 1.03× | medium | ResFormer 2410.17897 v5 T2–T4; modded-nanogpt records #9, #14; ExoFormer 2601.08131 T1; Tencent 2605.20798 T2; Marin #4986; RWKV-7 2503.14456 §4 |
| Peri-LN | 0.9× (drop) | medium | 2502.02732 T1, T5, T6, T8, T9; Tencent 2605.20798 T2–T3; Pangu Ultra 2504.07866 T5; OLMo 2 2501.00656 Fig. 7; Marin #4993, #5938, #961; Chrysalis 4 rerun log |
| AttnRes pseudo-query LR at 0.1× the AdamW LR (all queries incl. the final one; key gain frozen or 0.1×, no decay) | 1.07× | low-medium | Marin #9438 (d512 query-LR sweep; KMA hybrid check); Kimi 2603.15031 §5; chrysalis/optim.py |
| Dual Attention Residuals (two residual streams, cross-stream depth keys) in place of single-stream Block AttnRes | 1.2× | low-medium | DAR 2607.18730 T1–T5 (0.1B–1B dense, 7B-A1.4B MoE) |
| Additive AttnRes routing over block deltas (Delta Block) in place of replacement routing | 1.05× | low | Delta AttnRes 2605.18855 T1 (the 768×12 cell) |
| Exogenous Q/K/gate anchors (ExoFormer) on the mixers | 1.05× | low | ExoFormer 2601.08131 T1, App. C |

# 04-residual: residual stream, normalization, depth structure (2026-10-05)

Research only: papers, repos, issue threads and our own code and logs were read; nothing was run.

## How the target is wired today (read from the code)

- `chrysalis/model.py`: Block AttnRes with one block per transformer layer (`per_block = 12 // 8 = 1`, Kimi's S=2). Sources are the
  embedding plus each layer's mixer+MLP sum. Routing replaces the stream: each sublayer input is a softmax mix of sources,
  scored by `q · RMSNorm(source)` with no 1/√d (`kernels/reference.py depth_attn`). Pseudo-queries start at zero.
- `chrysalis/optim.py build()`: every `DepthAttn.query` sits in the AdamW `no_decay` group at the full LR (0.004). The key gain
  `w` sits in the decay group.
- Pre-norm GatedNorm before every sublayer; zero-centred RMSNorm with weight decay; QK-norm; sigmoid output gates. Output
  projections and the head start at zero.
- GDN layers already RMS-normalize their output per head before the gate and W_o.
- MoME adds token-indexed memory to V in every full-attention layer: 3 of the 12 mixers after the growth.
- Overhead of the depth-attention path: `recompute_depth` costs +2.1% time for one extra K7 forward (research/12). So K7
  forward plus backward is about 6% of a step.
- Scale conversion: Chrysalis 4 over Chrysalis 2 was 0.020 nats ≈ 1.12× in the stable phase (research/11), which is about
  0.18 nats per e-fold of compute at our scale. Each source's loss deltas are converted with that source's own calibration
  where it gives one.

---

## 1. Value residual: 1.07× → 1.03×, low-medium → medium

**For the target.** In ResFormer, V1 is a projection of the normalized token embedding. In effect it is a rank-limited,
token-indexed value table. MoME is a larger, gated version of the same thing, and it already sits on all three attention
layers, so V1 adds nothing there. The 9 GDN mixers have no token-identity path into their values. The lever for
Chrysalis 6 is therefore: mix the RMS-normed v of GDN layer 0 (after conv and SiLU) into the later GDN layers' v with
learnable λ (Learnable-ResFormer form; ExoFormer finds the anchor must be normalized).

**Evidence (numbers as published):**
- **ResFormer, 2410.17897 v5 (June 2025; ACL 2025).**
  - Setup: Llama-like pre-norm, AdamW, 20B SlimPajama tokens, ~2M-token batches, 10k steps, 82M–468M.
  - Abstract: equal validation loss with 16.11% fewer parameters and 20.3% less data. The headline has grown across
    versions: v3 said 10.4% / 13.6%, v4 13.3% / 15.4%.
  - Table 2 (468M / 20B tokens): average accuracy 40.6 → 42.3 (Learnable ResFormer); Wiki PPL 24.8 → 23.7.
  - Tables 3–4 (82M, 8 layers): loss 2.739 → 2.705 with learnable 0.5/0.5. A hidden-state skip to H0 with λ initialized
    at 0 reached only 2.722, and value is the only path that helped (Table 6: query 2.742, key 2.746, attention 2.757,
    value 2.712).
  - The 1.6B / 200B-token run is shown only as a figure (Fig. 2, right).
  - Held equal: parameters, tokens, steps; FLOPs about equal. That gives 1.25× in data at 468M.
- **modded-nanogpt record #9** (records/track_1_short/2024-11-06_ShortcutsTweaks logs; 124M, Muon, 3,200 steps × 524k
  tokens).
  - Validation loss: 3.3274 shortened baseline → 3.3151 with value residual at fixed 0.5 → 3.3065 with learnable λ.
  - Step time: 141.98 → 145.01 → 145.98 ms.
  - The record's own 4,578-step run (3.2762) gives a slope of about 0.143 nats per e-fold of steps. That makes value
    residual 1.09× in steps (1.16× learnable), about 1.07× / 1.12× in wall-clock.
- **modded-nanogpt record #14** (2024-12-04_ValueEmbed log code): V1 was replaced by token value embeddings in the same
  λ-mix (`vi = vte(idx)`). The current code keeps value embeddings (`VALUE_EMBED_LAYERS = (1, 2, 8, 10)`) plus a MUDD
  V-stream and has no V1 path.
- **ExoFormer, 2601.08131, Table 1.**
  - Setup: ~450M, 32 layers (29 with gated attention, parameter-matched), Muon (Polar Express) with cautious weight decay,
    QK-norm, zero-init projections, 262,144-token batches, 10B tokens.
  - PPL / average accuracy: base 14.79 / 48.14; gated attention 14.64 / 48.80; ResFormer 14.32 / 49.65; gated attention
    plus value residual ("naive combination") 14.25 / 49.09.
  - So on a gated Muon stack, value residual is worth −0.027 nats but only +0.29 accuracy. The authors report training
    instability from the unnormalized anchor (§4.2, Fig. 2a).
- **Tencent, 2605.20798, Table 2** (1.2B, 23B tokens, AdamW, CLIMB-12, σ_base 0.00208): Value-Residual CLIMB-avg 0.4846,
  Δ +0.002, z +0.81. That is inside the noise band (§4.2). It was not run at 3B.
- **Marin #4986** (d512/d768 MoE with GatedNorm, AdamH, 2.19e17 / 1.70e18 FLOPs, single seeds).
  - Token value embeddings at d768: 3.4339 → 3.4204 (effective speedup 1.042) and 3.4229 (1.048).
  - d512 regressed: 0.938 and 0.972. It failed their gate.
  - At d768 this is about 1.08× in compute before the 3–5% throughput cost.
- **RWKV-7, 2503.14456 §4:** adopts value residual in a generalized delta-rule model and reports a lower final loss. There
  are no numbers; Table 19 ablates other components only.

**Multiplier for the target.** The measured gains (1.07–1.33×) all come from stacks without token-indexed value tables.
Wherever a table was present (speedrun #14 onward), the V1 path was dropped. With MoME the attention share is about 1.0×.
For the GDN share, Marin's value embeddings on half the layers (≈1.08× compute at d768) bound what token-identity values
add at our width in an MoE. V1 is a weaker, rank-limited source, and AttnRes already feeds the embedding to every input.
**1.03×**, net of about 1% cost.

**Mechanism.**
- Deep layers dilute token-level information. ResFormer finds the value path is the one place where restoring it helps.
- In a delta-rule layer, v is what gets written into the state under key k. A token-identity component in v supports
  copy and induction recall, which the GDN state otherwise has to rebuild.

**Cost.** One [16k × 768] bf16 anchor per micro-batch (25 MB) and a fused lerp per GDN layer. No new GEMM, so FP8 is
untouched. λ goes to AdamW. Token superposition is fine: V1 comes from the bag-mean embedding, as MoME does. The growth
copies λ.

**Overlaps.**
- 05-memory's MoME on linear-attention values, and its token-indexed per-layer embeddings, are stronger versions of the
  same path. If either lands, this row drops to about 1.0×.
- The ExoFormer row (§6).
- The AttnRes embedding source overlaps partly. ResFormer T4: the value path beats a hidden-state path carrying the same
  information.

**What keeps it below high.** No measurement exists on delta-rule/GDN layers or alongside MoME or AttnRes. Tencent's null
at 1.2B suggests the gain shrinks with scale even without value tables.

---

## 2. Peri-LN: 1.05× → 0.9× (drop), low-medium → medium

**For the target.** RMSNorm each mixer's and MLP/MoE's output before it joins the block sum, which is an AttnRes source.
Optionally also normalize the embedding.

**Evidence.**
- **2502.02732 (NAVER/KAIST, ICML 2025).**
  - Setup: Llama-3 style, DCLM, 30B tokens, 8,192 context, AdamW, weight decay 0.033, init std 0.02, 5 seeds.
  - Table 1, Pre-LN → Peri-LN (average / C4 loss):
    - 400M: 49.69 / 3.43 → 51.57 / 3.34
    - 1.5B: 53.71 / 3.29 → 56.55 / 3.18
    - 3.2B: 56.69 / 3.20 → 58.56 / 3.11
  - Diverged Pre-LN seeds were excluded from those averages.
  - Table 8 (400M) with Xavier init: Pre-LN 3.03 → 2.95 and Peri-LN 2.93 → 2.91 (average 51.25 vs 52.04). The gap
    shrinks from 0.10 to 0.04 loss.
  - Table 9, He init: 2.965 vs 2.929.
  - Table 6 (1.5B): Peri-LN 2.722, plus QK-norm 2.711. There is no Pre-LN + QK-norm arm.
  - Table 5: pre+post norm on the main path scored 3.01, against 2.91 for Peri-LN.
- **Tencent, 2605.20798.**
  - Sandwich norm (B.14: x + RMSNorm(f(RMSNorm(x))), i.e. Peri-LN) at 1.2B: CLIMB 0.4880, +0.005, z 2.45, not significant
    under Bonferroni.
  - At 3B (iso-token, single seed): +0.0099.
  - QK-norm alone: +0.005 (z 2.51) at 1.2B and +0.0139 at 3B. On a Llama-2 baseline the two are worth about the same, and
    no arm combines them.
- **Pangu Ultra, 2504.07866, Table 5** (13B, 300B tokens).
  - Pre-LN EN-basic / ZH-basic / LAMBADA / WPLC = 0.42 / 0.52 / 0.675 / 0.194; depth-scaled sandwich = 0.45 / 0.54 / 0.693
    / 0.224.
  - The Pre-LN run had large loss spikes (§5.4.1). Output-norm gains are initialized at c/√L.
- **OLMo 2, 2501.00656 §3.3.2, Fig. 7:** output norm plus QK-norm cut the gradient spike score from 0.108 to 0.069. This is
  stability only; there are no loss or benchmark numbers.
- **Marin #4993** (April 2026). Closest analog: d512/d768 MoE with GatedNorm pre-norms, AdamH, 2.19e17 / 1.70e18 FLOPs (ours
  is 1.55e18), single seeds.
  - Change: RMSNorm + GatedNorm on the MoE output before the residual add.
  - Paloma macro: 3.8104 → 3.8355 (d512) and 3.4339 → 3.4522 (d768).
  - Tokens/s: 405,630 → 378,400 and 273,532 → 253,841.
  - Effective speedup **0.827 / 0.835**: failed.
- **Marin #5938** (May 2026, MuonH recipe): post-residual GatedNorm (the pre+post placement) at d512 scored 3.6539 against
  3.6427 (effective 0.906).
- **Marin #961** (2025): Gemma-style pre+post norm, with and without embedding norm, gave slightly lower eval loss and was
  judged not effective. The numbers are only in W&B.
- **Target log** (`results/2026-10-02_chrysalis-4-rerun/log.jsonl`): after step 500 the peak grad norm is 0.68 (step
  2,610), typically 0.1–0.3, with zero skipped steps.

**Normalized.**
- The positive results come from Pre-LN AdamW baselines that spike or diverge (NAVER, Pangu) or lack QK-norm (Tencent,
  NAVER). Peri-LN's own ablation closes more than half its gap with a better init.
- The only test on a GatedNorm MoE at our width and budget lost quality (+0.018) and 7% throughput: 0.835× wall-clock,
  about 0.9× on quality alone.
- **0.9×: don't pull it.**

**Mechanism for the target.**
- Peri-LN works by bounding down-projection gradients under massive activations (its Prop. 3.1) and by keeping
  residual-path variance growth linear. Chrysalis already has that from other parts:
  - AttnRes makes every input a convex mix and bounds per-block magnitudes (Kimi Fig. 5b).
  - Muon's update ignores gradient magnitude.
  - GatedNorm, QK-norm, sigmoid gates and the GDN output norm bound outputs.
  - Chrysalis 4 shows no spikes.
- What would be new: equal RMS across AttnRes sources (values are mixed raw), which removes magnitude as a signal. No
  evidence either way.

**Cost.**
- 24 extra norms per micro-batch: about 2–3% unfused. Marin's GatedNorm version cost 7%.
- It conflicts with zero-init output projections: the RMSNorm of a zero vector. Pangu's fix is to start the output-norm
  gain at c/√L.

**Related.** 2608.13156 finds post-norm beats pre-norm by 0.0328 CE under curriculum depth growth, but only for a 9-layer
distillation student; under joint training the gap is 0.0004. This growth × norm interaction is worth knowing for the
8→12 growth, but it is not Peri-LN and not with AttnRes.

**What keeps it below high.** The Marin runs are single-seed, loss-only, AdamH, on the MLP path only, and used GatedNorm,
which is heavier than plain RMSNorm. Nothing tests it with AttnRes or Muon.

---

## 3. AttnRes pseudo-query LR at 0.1× (new): 1.07×, low-medium

**What.** One more AdamW group: every `DepthAttn.query` (two per block plus `final_res`) at 0.1 × lr, with no weight decay.
Freeze `w`, or train it at 0.1× too. It costs nothing in compute.

**Evidence.**
- **Marin #9438, comment "Attention Residuals — full results" (2026-09-25).**
  - Setup: fast_track MoE at d512 (20.8M active, 483M total, 1.25B tokens, data-matched), one block per layer, zero-init
    query on Adam, parameter-free key norm. Baseline 3.1592 is a 4-seed mean with σ ≈ 0.004.
  - Final Paloma, Δ, ×compute by query LR:

    | Query LR | Final Paloma | Δ | ×compute |
    |---|---|---|---|
    | 1× | 3.1457 | −0.0135 | 1.09× |
    | 0.5× | 3.1368 | −0.0224 | 1.15× |
    | 0.3× | 3.1362 | −0.0230 | 1.15× |
    | **0.1×** | **3.1301** | **−0.0291** | **1.19×** |
    | 0.05× | 3.1340 | −0.0252 | 1.17× |
    | 0.01× | 3.1347 | −0.0245 | 1.16× |

  - The tuned 0.1× recipe then held at d768 (−0.0307, 1.25×), d1024 (−0.0280 / −0.0293, 1.26–1.28×) and d1280 (−0.0222,
    1.23×).
- **Marin KMA tuning** (KDA local + MLA global + AttnRes MoE at d512, 74 runs; noise: single-run gaps below about 0.006 are
  noise, 5-seed σ ≈ 0.003). 0.1× was confirmed: 0.3× scored +0.011 worse. A learnable key norm was about neutral.
- **Kimi 2603.15031 §5:** queries must start at zero to avoid training volatility. No query-LR setting is given.
- **Our setting.**
  - Marin's Adam LR from `experiments/grug/fast_track/heuristic.py` (0.087571 · tokens^−0.3461 · d^−0.3448 ·
    √tokens-per-batch) is about 5.2e-3 at d512 and 3.2e-3 at d768.
  - Chrysalis's 0.004 is therefore their "1×".

**Normalized.** Same architecture and data, throughput unchanged. From 1× to 0.1×: 1.19 / 1.09 = 1.09×. Allowing that our LR
is 0.8–1.25× of theirs: **1.07×**.

**Mechanism.**
- Depth logits are q · RMSNorm(src) with no 1/√d. At AdamW 0.004, routing can sharpen within a few hundred steps, before
  later blocks mature.
- The 8→12 growth adds sources mid-run.
- A slow query keeps the mix near the uniform average Kimi starts from and lets it specialize late. It is the same failure
  as a router that learns too fast in an MoE.
- With the growth, the copied queries keep their Adam state.

**Overlaps.** 07-optimizer's general per-module LR claim. The DAR and Delta rows below: their AttnRes baselines didn't
report this setting.

**What keeps it below high.** One group, a sweep at one width with single seeds (five of five lower LRs beat 1× by 2–4σ),
loss only, and a different optimizer recipe from ours.

---

## 4. Dual Attention Residuals (new): 1.2×, low-medium

**What.** Two residual trajectories. For stream j, depth weights come from the RMS-normed states of stream 1−j and the
values from stream j. The two retrieved states mix into an unchanged branch input, and the branch output goes back
through gated writes. Block form.

**Evidence (2607.18730, TeleAI; AdamW; 4,096 context; FineWeb-Edu; single seeds).**
- **Table 3** (20 tokens per parameter), validation loss:

  | Size | Baseline | AttnRes-Block | AttnRes-Full | DAR-Block | DAR-Full | mHC-4 |
  |---|---|---|---|---|---|---|
  | 0.1B | 3.577 | 3.572 | 3.541 | 3.504 | 3.515 | 3.531 |
  | 0.3B | 2.866 | 2.823 | 2.827 | 2.803 | 2.804 | 2.844 |
  | 0.5B | 2.796 | 2.754 | 2.708 | 2.674 | 2.653 | 2.764 |

- **1B** (50B tokens; Table 1): loss 2.716 / 2.704 / 2.684 for baseline / AttnRes / DAR; Paloma BPB 1.029 / 1.015 / 1.008.
  Table 2, 8-task zero-shot average: 54.53 / 55.20 / 55.63.
- **7B sparse MoE** (1.40B active, 31.46B tokens): 2.814 / 2.785 / 2.739.
- **Table 4** (0.5B, parameter-matched): AttnRes 2.708, plus value projection 2.757, SelfKV 2.678, FixedKV 2.690, CrossV
  2.664, DAR 2.653.
- **Table 5** (7B MoE, fused Triton): 114k / 104k / 94k tok/s, so DAR is 9.23% slower than AttnRes and uses 3.1 GiB more
  per GPU.

**Normalized.** Tokens and parameters are equal. DAR minus AttnRes-Block is −0.068, −0.020, −0.080, −0.020 (1B) and −0.046
(7B MoE). At a slope of about 0.10–0.16 nats per e-fold at these losses (Kimi's α = 0.057; Marin's α = 0.094 with
L∞ = 1.6), that is 1.13–1.66×, median about 1.33× gross. Net of about 8% throughput **≈ 1.2×**: our K7 path is about 6% of
a step and DAR roughly doubles its traffic; the paper measured 9%.

**Mechanism.** In single-stream AttnRes the same source both scores and supplies content. Table 4 shows the second stream
and the cross-addressing each add something. Only the residual path changes, so GDN, MoE and MoME are untouched. Memory
grows by about 13 × 25 MB per micro-batch.

**Cost.** A new K7 variant (two banks, cross keys, gated writes, online-softmax merges), and the growth must copy both
streams.

**What keeps it below high.**
- One group and single seeds.
- The per-size AttnRes numbers are erratic: AttnRes-Block at 0.1B is only −0.005 against baseline, while Marin and Kimi see
  about −0.02 to −0.03 at similar scales. That makes the size of the margin uncertain.
- AdamW only, no Muon, no linear-attention hybrid, and a small benchmark gain (+0.43).
- It is an alternative to the Delta row (§5). It overlaps §3 if their AttnRes was under-tuned.

---

## 5. Additive AttnRes routing over block deltas, "Delta Block" (new): 1.05×, low

**What.** Keep the standard residual stream h̃ and add a softmax mix over block deltas: h = h̃ + Σ α Δ_b. Today the target
replaces the stream: h = Σ α s.

**Evidence (2605.18855 Table 1;** 10k steps × 32 × 1,024 tokens ≈ 0.33B tokens, AdamW 6e-4, single runs).
- **220M at d=768, L=12** (our width and depth): validation loss 3.656 baseline, 3.622 AttnRes, 3.619 Full AttnRes,
  **3.613 Delta Block**, 3.606 Delta per-sublayer. Tok/s 289k / 294k / 285k / 306k / 246k.
- **533M (L=24):** 3.466 / 3.458 / 3.456 / 3.439 / 3.436.
- **1044M (L=36):** 3.391 / 3.458 / 3.508 / 3.374 / 3.372. Here replacement routing is worse than the baseline.
- **8B (Table 3):** PPL 17.43 baseline, 18.58 AttnRes, 16.00 Delta Block.

**Normalized.** At 768×12 the gain over AttnRes is 0.009. Their own size ladder at fixed tokens gives a slope of about 0.215
nats per e-fold, so ≈ 1.04×, and their Delta Block ran 4% faster than AttnRes. **1.05×.**

**Mechanism.** Replacement routing resets the stream at every block boundary. Additive routing keeps the identity path and
routes only the extra. At 12 layers there is little risk to remove, but additive routing makes the larger rungs and the
growth step safer: new sources join an intact stream.

**What keeps it below high.**
- One group, single seeds, 0.33B-token runs (about 1.5 tokens per parameter), AdamW.
- Their premise that AttnRes degrades with depth doesn't replicate in longer, tuned runs: Marin to d1280, Kimi to 54
  layers.
- It is an alternative to DAR.

---

## 6. Exogenous Q/K/gate anchors, ExoFormer (new): 1.05×, low

**What.** Dedicated anchor projections of the token embedding (Q/K/V/G), computed once and RMS-normed, then mixed into every
layer's q/k/v/gate with learned (or dynamic) coefficients. On the attention layers the V anchor overlaps MoME; the new
part is the Q/K/gate anchors, plus V for the GDN layers.

**Evidence (2601.08131 Table 1;** same setup as §1). PPL / average accuracy:
- Gated attention: 14.64 / 48.80
- Naive gate + value residual: 14.25 / 49.09
- Normalized first-layer QKVG anchors (E-NuResFormer): 14.15 / 49.68
- E-ExoFormer: 14.13 / 49.85
- Dynamic E-ExoFormer: 14.09 / 50.27; the paper puts this at about 1.5× fewer tokens than gated attention at matched
  loss.

App. C: +1.33% FLOPs at L=32, d=1024, with +8–15% measured latency unfused.

**Normalized.** Parameter-matched (453–457M), 10B tokens, Muon. Beyond the value path the gain is 0.007–0.011 nats
(14.25 → 14.09–14.15). By the paper's own calibration (0.038 nats ≈ 1.5× tokens) that is 1.08–1.13×. In the target only 3
of the 12 mixers are attention, the GDN q/k path (L2-normalized after the conv) is untested, and at L=12, d=768 the
anchors cost about 3% FLOPs. **1.05×.**

**What keeps it below high.** One group at one width; it overlaps MoME and the dynamic routing of AttnRes; no hybrid test.

---

## Context: the existing Block AttnRes (no row)

- **Independent replication at our width.**
  - Marin #5110, one block per layer at d512/d768: −0.027 / −0.028, effective 1.084 / 1.099.
  - With four sublayers per block (Marin's bs=4), effective at d512–d1280: 1.065 / 1.116 / 1.086 / 1.057.
  - Marin #9438, tuned: 1.19–1.28× compute at 0.94–0.98 throughput; it passed their two-stage acceptance gate.
  - In a KDA + MLA hybrid with KDA and MLA: 1.32× (d512) and 1.47× (d768).
  - Kimi: 1.25× at 194M–528M active.
- **Negative reports, all beyond our 12 layers.**
  - Tencent 2605.20798 at 1.2B / 3B (24 / 28 layers): CLIMB −0.061 / −0.067 and validation +0.33 nats. It initialized the
    pseudo-queries at N(0, 0.02²), where Kimi requires zero.
  - Delta 2605.18855: replacement routing at L ≥ 24–36 in 10k-step runs.
- Chrysalis already uses Marin's best block size: one block per layer. Marin found N=3 worse by 0.005.

## Considered, not added

- **Full AttnRes (every sublayer its own source).**
  - Marin #5113: −0.022 against −0.027 / −0.028 for one block per layer, and 9–14% slower (effective 1.012 / 0.978).
  - KMA: +0.005 worse over 2 seeds.
  - Kimi Fig. 6: S = 2 → 1 gave −0.009 at 436M.
  - Delta 768×12: −0.003.
- **Split AttnRes queries for q vs kv (MUDD-style multiway).**
  - Marin KMA: +0.001, 4–6% slower, 2 seeds each.
  - MUDD's multiway gain (Table 5, 405M: 11.09 → 10.83 PPL) and speedrun #81's trimmed MUDD (1480 → 1415 steps, 84.70 →
    81.91 s, Q/K channels dropped) were both on stacks without AttnRes.
- **Input-dependent AttnRes query:** Kimi Table 4, 1.737 → 1.731, but it needs a d×d projection per sublayer: about 14M
  parameters, roughly 15% of our 94M active.
- **Hyper-Connections, mHC, iHC, Frac-Connections, VWN, AltUp.**
  - Kimi: mHC 1.747 against Block AttnRes 1.746 and Full 1.737 (Table 4); Table 2 likewise.
  - Marin #7409 iHC: 1.0515× / 1.0205× wall-clock against a plain residual, which is less than AttnRes.
  - VWN 2511.11238 is measured against a plain residual and coupled to MTP, which we ruled out (at r=8, 0.8B active:
    Δ 0.035, +4.16 points).
  - Nothing shows any of these adding to AttnRes.
- **Residual-stream widening with latent modules.** Marin #9317 at 2×: FLOP efficiency 0.99–1.03×. The wall-clock gain came
  from H100 MFU on a 16k vocabulary; with our 65k vocabulary the head's FLOPs double.
- **LAuReL 2411.07501.** Single runs at 1B: HellaSwag 64.84 → 65.06, MMLU 25.72 → 25.89. Its learned-weight and
  previous-activation variants are what AttnRes already does.
- **CompleteP 2505.01618** (12–34% gains, mainly for deep, narrow shapes). Fig. 4 puts the optimal width-to-depth ratio
  below about 60 up to 1.5B; ours is 64. AttnRes replaces residual sums, and our HPs were tuned at this shape. 07 claims
  Complete^d.
- **nGPT, and Training nGPT 2608.01284.**
  - Validation loss is 2.6–3.4% lower at 6 hybrid-MoE scales, about 2× fewer tokens at 30B, with 6% overhead. But the
    baseline is AdamW.
  - nanochat's Hyperball/MuonH on Muon was worse at d12 (LOG 2026-01-29).
  - It replaces the whole stack. Weight-norm control belongs to the 07 and 14 lanes.
- **DyT / Derf.** nanochat 2026-05-05 at d12: worse, and about 10% slower. 2604.01563: Derf is worse with Muon than with
  AdamW (gap +0.31 → +0.97 nats).
- **Other norm placements.**
  - LayerScale: Tencent z −4.42.
  - HybridNorm: +0.007 at 1.2B, but it diverged at 3B in 3 of 3 seeds.
  - Keel 2601.19895 targets 64–1,024 layers.
  - 1/√l norm scaling: nanochat 2026-03-24, no help.
- **Skips and simple depth wiring.**
  - x0 / U-Net skips: AttnRes already includes the embedding as a source. Marin #4806: x0 skip gave 1.04–1.12× on a plain
    residual.
  - Backout, mimetic init and parallel residual lanes are claimed by 14; learnable multipliers by 15.
- **Mixture-of-Depths 2404.02258.** Its abstract reports matching the baseline at equal training FLOPs and wall-clock; the
  gain is in sampling. Skipping MLPs is 01's zero-compute experts.
- **Depth-to-width.** Fixed by the target. For the record:
  - Kimi Fig. 7 puts the AttnRes optimum at d/L_b ≈ 45, against 60 for the baseline.
  - Marin #5002 at d768: one fewer layer gave 1.068 effective on a plain residual.
  - nanochat: an aspect ratio of 64 beat 128 at 1e18 FLOPs.

## Sources

- 2410.17897 (v3, v4, v5)
- 2502.02732
- 2605.20798
- 2601.08131
- 2503.14456
- 2504.07866
- 2501.00656
- 2603.15031
- 2607.18730
- 2605.18855
- 2502.12170
- 2511.11238
- 2411.07501
- 2505.01618
- 2608.01284
- 2604.01563
- 2608.13156
- 2601.19895
- 2404.02258
- github.com/KellerJordan/modded-nanogpt: README, records #9, #14, #73, #77, #81, `track_1_short/model/gpt.py`
- github.com/karpathy/nanochat: `dev/LOG.md`
- github.com/marin-community/marin: issues #961, #4806, #4986, #4993, #5002, #5110, #5113, #5938, #7409, #8860, #9295,
  #9317, #9438; `experiments/grug/fast_track/heuristic.py`, `experiments/grug/moe/README.md`
- Our own files: `chrysalis/model.py`, `chrysalis/optim.py`, `kernels/reference.py`, research/11, research/12,
  `results/2026-10-02_chrysalis-4-rerun/log.jsonl`
