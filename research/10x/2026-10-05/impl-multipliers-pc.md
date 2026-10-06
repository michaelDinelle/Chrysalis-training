# Learnable multipliers and the PC layer: implementation details (2026-10-05)

**What I read in full:**
- TII, *Learnable Multipliers* (arXiv 2601.04890 v1).
- EPFL, *Improving Neural Network Training by Decoupling the Magnitude and Direction of Weight Vectors* (arXiv 2606.25971 v2, 17 Jul 2026), called "MD Decoupling" below.
- *PC Layer* (arXiv 2606.06470 v1) and its released code, github.com/Empath-aln/PC-layer:
  - `torchtitan/pc_layer/pc_layer.py`
  - `train.py`
  - `torchtitan/optimizers/muon.py`
  - `train_configs/Muon_pc_{271M,1B}.toml`

**What I spot-read:**
- EPFL's Megatron fork (branch `gainz`, `megatron/core/optimizer/master.py`).
- The Falcon-H1-Tiny post.

**Conventions:**
- All three papers are CC BY 4.0.
- Prose is paraphrased with exact pointers, not quoted.
- Every equation, coefficient, hyperparameter and table number is exact.
- **[not stated]**: the source is silent. **[mine]**: my derivation or call.

## Verdict

1. **Multipliers: TII's form, on top of our Muon with cautious decay.**
   - Form: W̄ = diag(r)·W·diag(c), with r and c set to 1 at init and trained by AdamW.
   - **Weight decay on the multipliers is 2×10⁻³, not zero (§4.1).**
   - The multipliers stay out of the gradient-clipping norm (§4.3).
   - Muon keeps W and its decay; W is not normalized.
   - Placement as TII ran it: row and column multipliers on every weight-decayed matrix, the embedding included and the LM head excluded. I also exclude the router [mine]. Table in §1.9.
2. **PC layer.**
   - Formula: PC(W) = sg[s(W)]·g₂(W/s(W)), with g₂(σ) = 2.083σ − 1.643σ³ + 0.560σ⁵ and s(W) = uᵀWv + 10⁻⁷. u and v come from 10 warm-started power iterations once per optimizer step.
   - Applied to: attention W_o, GDN W_o, and every MLP, shared-expert and routed-expert up and down matrix. Not to qkv.
   - Its learnable scalar γ is TII's scalar multiplier, so drop γ wherever r and c exist.
3. **Once per step, exactly.**
   - Both maps depend only on parameters and per-step buffers, never on the batch.
   - So build W_eff = diag(r)·PC(W)·diag(c) once per optimizer step, straight into the existing FP8 and bf16 weight caches.
   - The kernels keep adding each micro-batch's weight gradient into W.grad, which now holds ∂L/∂W_eff.
   - Pull that back through the map once, before clipping. This is exact (§3.1).
   - For PC it is mandatory: per micro-batch it would be 16× the work.
4. **Corrections to our current notes.**
   - The locked row says "no decay" for the multipliers. TII used 2×10⁻³.
   - The PC paper's 0.24% overhead assumes one evaluation per 2.62M-token step. Its released code evaluates PC on every micro-batch, on every GPU.
   - At rung B, once per step, PC is ≈6×10¹² FLOPs per optimizer step. That is ≈9% of the routed experts' own matmul FLOPs and ≈0.3× our Newton–Schulz pass over the same matrices (§2.8).
   - Our zero-initialized output projections need a power-iteration guard.
   - The experts' cache key must include the global optimizer-step counter.

---

## 1. Learnable multipliers (TII 2601.04890)

### 1.1 Parameterization (§2, Eqs. 2–4)

- **Layer:** y_i = Σ_j W̄_ij x_j, where i indexes outputs and j inputs.
- **Scalar (Eq. 2):** W̄_ij = s·W_ij, with s ∈ ℝ.
- **Vector (Eq. 3):** W̄_ij = r_i·W_ij·c_j, with r ∈ ℝ^{d_out} (one per row) and c ∈ ℝ^{d_in} (one per column). That is, W̄ = diag(r)·W·diag(c).
- **Gradients (Eq. 4),** with Ḡ = ∂L/∂W̄:
  - ∂L/∂W_ij = r_i c_j Ḡ_ij
  - ∂L/∂r_i = Σ_j W_ij c_j Ḡ_ij
  - ∂L/∂c_j = Σ_i r_i W_ij Ḡ_ij
  - ∂L/∂s = Σ_ij W_ij Ḡ_ij
- **Why multipliers escape the noise–decay trap (§2):** each multiplier's gradient sums a whole row or column of Ḡ, which averages the noise. They behave like RMSNorm gains, not like matrices.
- **Use linear multipliers, not log-scale ones** (s → eˢ). The log form gave at most a slight gain and caused stability trouble (§2, §4.1).
- **Two implementations (§2, "Implementation"):**
  - (a) Put the reparameterization in the forward and let autograd handle it. Throughput drops by at most a couple of percent.
  - (b) Use W̄ in the forward and backward, and update W and the multipliers at the optimizer level with Eq. 4. This is our once-per-step scheme (§3).
- **Inference:** the multipliers merge into W̄, so inference has no overhead.

### 1.2 Initialization

- **TII (§5.1, §5.2):**
  - The NONE, LR and LRWD configurations start every multiplier at 1.
  - In FULL, Falcon-H1's tuned µP forward multipliers are the initial values. Table 2's 200 GT run uses FULL.
  - §5.1: with learnable multipliers, tuned initialization and tuned decay multipliers stop mattering. Tuned LR multipliers still matter.
  - So we initialize at 1.
- **EPFL:** gains also start at 1 (§4.1.3). Under softplus that means a raw value of log(e − 1) ≈ 0.5413 [mine: arithmetic].

### 1.3 Optimizer, learning rate, decay, clipping

- **Decay:** λ_lrm = 2×10⁻³ on all multipliers. This is TII's fix for symmetry drift (§1.5 below). It uses the decoupled AdamW form θ ← θ − ηλθ (§1).
- **Learning rate:** [not stated] for the main runs.
  - App. A: per-group LR multipliers are tuned as in Falcon-H1, and the global LR is swept on a √2 grid for each configuration.
  - App. B (MLP experiment only): scalar multipliers use a fixed η = 10⁻² and no decay.
- **Which optimizer runs the multipliers in the Muon runs:** [not stated].
  - Muon cannot orthogonalize a vector, so an Adam-type rule is implied [mine].
  - The Falcon-H1-Tiny post doesn't say either, and I found no TII code.
- **Clipping (§4.3, Fig. 6):**
  - With global clipping at 1, the multipliers' large early gradients dominated the norm and over-clipped every parameter.
  - Computing the norm without the multipliers gave a clearly lower loss.
- **EPFL, for comparison:**
  - Gains use Adam: β (0.9, 0.99) and ε 10⁻⁸ in the dense runs (App. B.1).
  - The gains' LR equals the matrix LR in the dense runs and is fixed at 10⁻³ in the MoE runs.
  - The loss is flat across more than a 10× range of gains LR under softplus (App. D, Fig. 14).
  - Their optimizer code defaults `gains_weight_decay = 0.0` (`GainsMasterOptimizer` in `master.py`).
- **For us [mine]:**
  - One AdamW group for the multipliers: our AdamW base LR and schedule, our betas and ε, decay 2×10⁻³.
  - Make them zero-centred like our RMSNorm gains (r = 1 + ρ, decay applied to ρ), so the decay pulls toward identity.
  - This adapts TII's fix. TII's plain decay presumably pulls toward 0. Both decays fix the symmetry at the same balanced point.

### 1.4 Muon

- **What Muon sees:** Muon updates W using Eq. 4's gradient, r_i c_j Ḡ_ij. So the multipliers rescale Ḡ's rows and columns before orthogonalization.
- **W itself:** W keeps its weight decay and is not normalized. By design it stays in the noise–decay equilibrium, and the multipliers carry the scale (§1, §2).
- **Muon evidence:**
  - Table 2.
  - Fig. 7: the tiering of results holds under both Adam and Muon.
  - App. B: Adam and Muon behave almost identically in the MLP experiment.

### 1.5 Drift and its fix (§4.1, Fig. 4)

- **Two symmetries:**
  - **Multiplicative:** two factors that enter only as a product, (a, b) ↦ (sa, b/s). Example: Q and K multipliers. In Fig. 4a the product holds steady while the ratio drifts.
  - **Normalization:** a quantity used only through c/‖c‖. Example: residual block outputs before the final RMSNorm. Its norm can grow without bound (Fig. 4b).
- **What went wrong:**
  - In bf16, drift along these directions raises quantization error.
  - When TII first added multipliers, drift caused large activations, then divergence or NaN.
- **Fixes TII weighed:**
  - **Manual rescaling along the symmetries:** rejected, because it needs architecture-specific engineering.
  - **Removing multipliers from symmetric pairs** (the App. C placement): measured worse. App. C calls it slightly worse; §4.1 calls the drop a surprise.
  - **Light decay, λ_lrm = 2×10⁻³:** adopted. It suppresses both kinds of drift (Fig. 4).
- **Decay is needed anyway:** App. C notes that no placement fixes the residual normalization symmetry.

### 1.6 Placement rules (App. C)

**As run: decay-based handling.**
- Row and column multipliers on every matrix layer; λ_lrm holds the symmetries.
- The LM head is left unchanged (C.1, §4.4).
- App. C's intro explains the choice: the symmetry-free placement scored slightly worse.
- [mine] The paper doesn't list exceptions beyond the head. Its phrase "both row and column" suggests post-norm matrices also got column multipliers, beside the RMSNorm gains.

**Symmetry-free reference (C.2):**
- **Norm gains:**
  - An RMSNorm gain already acts as the column multiplier of the matrix after it (§2; Eq. 5), so that matrix gets no column multipliers.
  - Untested by TII: dropping the RMSNorm gains and putting column multipliers on W_gate and W_up instead.
- **Gated MLP (Eq. 6):**
  - W_down: row and column. W_up: none. W_gate: row only.
  - Why W_up gets none: SiLU(gate)·up is linear in up, so W_up's rows and W_down's columns form a symmetry (§2).
- **Attention (Eq. 7, with no QK-norm and no output gate):**
  - W_out: row and column. W_V and W_K: none. W_Q: row only.
  - Why Q and not K: under GQA a query multiplier gives a per-head attention scale, a key multiplier only a per-group one.
  - Why W_out columns and not W_V rows: the same per-head versus per-group reason.
- **Mamba2 (Eqs. 8–12):**
  - W_X, W_B, W_C: none. Their causal depthwise conv1d already acts as a more expressive row multiplier.
  - W_Z and W_dt: row only. Their outputs feed a nonlinearity that has no parameter of its own to learn the scale.
  - W_out: row only if the internal RMSNorm is present; row and column without it.
- **Embedding (C.1):** both multipliers. Removing them gave suboptimal performance. The text says "vector and column"; with Eq. 3's convention that means a per-channel r and a per-token c [mine: reading].
- **Projector, i.e. the LM head (C.1, §4.4):** none.
  - The final RMSNorm gain is already its column multiplier.
  - Row multipliers degraded performance. Per-logit scales let the model fit the marginal token distribution without changing its features (the lazy regime).
  - Removing the final-norm gains in favour of a swept fixed scalar didn't help either.
- **Outside App. C:** QK-norm, output gates, MoE, routers, low-rank gates, PolyNorm, GDN and depth attention aren't covered; Falcon-H1-0.5B has none of them. §1.9 applies App. C's two symmetry principles to them [mine].

### 1.7 Results

**Table 2** (Falcon-H1-0.5B architecture, 200 GT ≈ 20× Chinchilla, FULL tuned-µP baselines):
- Training: ×32 exponential LR decay from 160 GT to 200 GT.
- Scoring: each number is averaged over checkpoints from 40 further GT at the minimum LR.

| Optimizer | HellaSwag | ARC-C | MMLU | MMLU-Pro | BBH | GSM8K | MATH lvl5 | Avg |
|---|---|---|---|---|---|---|---|---|
| Adam | 48.91 | 38.70 | 44.18 | 18.26 | 9.70 | 48.35 | 7.52 | 30.80 |
| Adam+LRM | 49.89 | 38.73 | 45.33 | 19.92 | 12.03 | 49.10 | 9.07 | 32.01 (+1.21) |
| Muon | 50.31 | 39.04 | 47.98 | 18.96 | 10.13 | 48.02 | 8.69 | 31.88 |
| Muon+LRM | 50.56 | 39.39 | 47.96 | 19.32 | 13.52 | 50.63 | 9.49 | 32.98 (+1.10) |

- **§5.1 (30 GT runs: 25 GT constant, then 5 GT exponential decay ×8):**
  - Learnable multipliers improve every parent configuration.
  - The gap grows through the constant-LR stage and shrinks slightly during decay (Fig. 7; loss values appear only in the figure).
- **§4.2 (width scaling):**
  - At fixed η and λ, matrix norms stay constant across widths.
  - Learned multipliers scale slightly slower than µP's d⁻¹ (projector, SSM dt) and d⁻² (QK).
- **Setup (App. A):** warmup 0.1 GT; global decay 0.1 times the tuned per-group multipliers; z-loss 10⁻⁴; clipping at 1; batch-size ramp.

### 1.8 EPFL MD Decoupling, for comparison

- **Form (Eq. 1):** W = diag(γ_row)·Ŵ·diag(γ_col), with Ŵ held on a fixed Frobenius sphere.
  - The radius is the initialization norm: √max(d_out, d_in) for std 1/√d init.
  - Embedding and LM-head rows are kept at unit L2.
  - Router rows are normalized along the expert axis (MoE).
- **Optimizer step (Alg. 2, App. A).** The model holds the fused W, and each step:
  1. Recover Ŵ = diag(γr)⁻¹·W·diag(γc)⁻¹.
  2. Gain gradients: g_row = rowsum((Ŵ⊙G)·diag(γc)) and g_col = colsum(diag(γr)·(Ŵ⊙G)), chained through softplus.
  3. Direction gradient: G_Ŵ = diag(γr)·G·diag(γc).
  4. Take the Muon or Adam step on Ŵ.
  5. Project back: Ŵ ← c_F·Ŵ/‖Ŵ‖.
  6. Take an Adam step on the gains.
  7. Reassemble W.
- **Compared with TII:**
  - Muon again sees the chain-rule gradient (G_Ŵ).
  - Different: W sits on a sphere, with no weight decay and no warmup.
  - Muon's output is scaled by √max(d_out/d_in, d_in/d_out) ("shape up") instead of by RMS matching.
- **Gains (§4.1.3, App. H, App. I):**
  - Softplus parameterization, γ = log(1 + e^γ̂) (Eq. 2), gave a small edge.
  - The direct and exponential forms also train stably, once a bug was fixed.
  - Among scalar, row, column and row-plus-column gains, row plus column was best (Fig. 6).
  - A rank-4 gain, 1 + ABᵀ, was worse than row plus column (App. H).
  - Learned gains spread from about 0.1 to 5–7 on qkv (which feeds QK-norm), fc1 and fc2 (App. I).
- **MoE results** (DeepSeekMoE-style: 64 experts + 1 shared, top-2, 270M–810M active, 7.5–44B tokens):
  - Compute to reach L = 2.635, relative to AdamW (App. B.2): MuonMD 2.01× less (CI 1.94–2.11), Muon 1.55× less (CI 1.49–1.63). So MuonMD ≈ 1.30× Muon [mine: ratio].
  - Table 3 (6.7B total / 810M active, 44B tokens), average score: AdamW 45.2, Muon 47.6, MuonMD 48.7. MMLU sits near chance.
  - Table 4: MuonMD runs 0.5–1.9% slower than Muon.
  - Base LRs: AdamW 2.4×10⁻³, Muon 5×10⁻³, MuonMD 10⁻²; gains 10⁻³; no clipping for Muon or MuonMD.
- **Fit for us:**
  - MD replaces weight decay with the sphere, so it can't stack with our locked decay row. TII's form can.
  - The gains parameterization is the same, so §1.9's placement holds for either.

### 1.9 Our recipe, matrix by matrix

Shapes are at rung B. "App. C" is the symmetry-free placement, with the reason; rows marked [mine] apply its principles where App. C has no matching rule.

| Matrix | Trained by | App. C (symmetry-free) and why | Multipliers | PC |
|---|---|---|---|---|
| Embedding `embed` 65536×768 | AdamW, own LR, no decay | Row (per channel) and column (per token): removing them hurt (C.1). Ours has no decay, unlike TII's, so the per-token column has the weakest support | Both | No |
| Attention `qkv`, Q rows | Muon, per head | Row only: per-head logit scale under GQA (Eq. 7). QK-norm isn't in App. C; it normalizes away each head's common scale, leaving only the within-head profile [mine] | Both | No (§6.2) |
| Attention `qkv`, K rows | Muon, per head | None: Q·K product symmetry (§4.1) | Both | No |
| Attention `qkv`, V rows | Muon, per head | None: attention and the sigmoid output gate are linear in V, so V rows × `o` columns is an exact symmetry [mine] | Both | No |
| Attention `qkv`, columns | Muon, per head | None: GatedNorm's gain (1 + w) is the column multiplier (C.2) | Both | No |
| Attention `o` 768×768 | Muon, zero-init | Row and column: per-head output scale, no symmetry | Both | Yes (the paper's W_O) |
| Gate projections: attention `gate` and GDN `gate` (768×768), GDN `a` and `b` (6×768), MoME `gate` and `mix` | AdamW, decay 0.1 | Row only: each feeds a sigmoid or softplus with no parameter of its own to set the input scale (Mamba2 W_Z, W_dt). Columns: none (pre-norm gain) | Both | No |
| GDN `qkv` 2304×768 | Muon, per head | None: the depthwise short conv already acts as a row multiplier and is linear per channel, an exact symmetry (Mamba2 W_X, W_B, W_C). q and k are also L2-normalized per head | Both | No |
| GDN `o` 768×768 | Muon, zero-init | Row only: the internal `onorm` gain is the column multiplier (Mamba2 W_out). Ours is shared across heads (128 wide), so per-head columns aren't fully redundant | Both | Yes (by analogy; untested) |
| Routed expert up `w_gu` 32×768×768 (PolyNorm) | Muon, per expert | Row, like W_gate: it feeds a nonlinearity with no per-channel parameters. PolyNorm's per-power RMS norm removes only the common factor. The SwiGLU "W_up: none" rule doesn't apply: it relies on up being linear into down [mine] | Both | Yes (FFN by analogy; MoE untested) |
| Routed expert down `w_down` 32×768×768 | Muon, per expert, zero-init | Row and column (W_down rule) | Both | Yes |
| Shared expert and layer-0 MLP `up`, `down` (PolyNorm) | Muon | As for the routed experts | Both | Yes (the paper's dense FFN) |
| Engram `wk`, `wv` 768×768 | Muon | No App. C analog. `wk`: none (its output is RMS-normalized and dotted with RMSNorm(h), a Q·K-like product). `wv`: row (writes into the residual) [mine] | Both | No |
| GatedNorm `down` 96×768, `up` 768×96 | AdamW, decay 0.1 | `up`: row (feeds the sigmoid gate). `down`: none; its rows meet `up`'s columns through SiLU, which is close to scale-symmetric (§4.2 makes the same point for the MLP gate) [mine] | Both | No |
| Router 32×768 | AdamW, decay 0.1 | No rule (TII has no MoE) | None [mine]: untested, and the score scale feeds the bias-based load balancer | No |
| LM head 65536×768 | AdamW, decay 0.1, zero-init | None: the final-norm gain is its column multiplier, and row multipliers degraded (§4.4) | None | No |
| Vectors and tables: norm gains, AttnRes queries and key gains, sinks, A_log, dt_bias, PolyNorm coefficients, conv kernels, Engram and MoME tables, NITP head (training only) | — | — | None | No |

- **Multipliers column:** follows TII's as-run result, row and column everywhere except the head (and the router, my call).
- **Where App. C says "none" but the verdict is "both":** the 2×10⁻³ decay is what holds the symmetry.
- **Expert shapes:** multipliers are per expert, r of shape [E, d_out] and c of shape [E, d_in].

---

## 2. PC layer (2606.06470)

### 2.1 Forward (Alg. 1; §3.1–3.3)

For each selected W ∈ ℝ^{n×m}:

1. s(W) ≈ ‖W‖₂, by streaming power iteration (§2.3).
2. W̃ = W / s(W).
3. g(W̃) = p(W̃W̃ᵀ)·W̃ = W̃·p(W̃ᵀW̃).
   - Prop. 1: the singular values map σ ↦ |g(σ)|, where g(σ) = σ·p(σ²).
4. PC(W) = γ·[s(W)]_stop-grad·g(W̃).
   - [s(W)]_stop-grad is the norm recovery; γ is the learnable scalar.

- **Gradient path (code):** s is computed as uᵀWv with W attached and u, v as buffers. So the gradient flows through s in step 2 but not through the recovery factor in step 4 (`W_norm.detach()`).
- **Gram choice (App. F.3):** use the smaller Gram matrix. Tall (n ≥ m): W̃·p(W̃ᵀW̃). Wide: p(W̃W̃ᵀ)·W̃. Evaluate p by Horner's rule.
- **Inference (Remark 1):** store PC(W) as the plain weight, so inference has no overhead.

### 2.2 Polynomials (§3.2, Table 1, App. F.1)

- **Target:** PL_b(σ) = min(σ/b, 1).
- **Fit:** weighted least squares (Eq. 2) on σ ∈ [0, 1.1], with w(σ) = σ^α ([not stated]: α's value).
  - The 0.1 above 1 is a margin for error in the norm estimate.
  - Samples: i.i.d. uniform, plus an anchor at σ = 1.
- **pc_level k** is the degree of p, so g has degree 2k + 1:
  - k = 1 (b = 0.8): g₁(σ) = 1.507σ − 0.507σ³
  - **k = 2 (b = 0.6): g₂(σ) = 2.083σ − 1.643σ³ + 0.560σ⁵**
  - k = 3 (b = 0.4): g₃(σ) = 2.909σ − 4.649σ³ + 4.023σ⁵ − 1.283σ⁷
  - k = 4 (b = 0.3): g₄(σ) = 3.625σ − 9.261σ³ + 14.097σ⁵ − 10.351σ⁷ + 2.890σ⁹
- **g₂'s shape** [mine: evaluated]:
  - Values: g₂(0.1) = 0.207, g₂(0.3) = 0.582, g₂(0.5) = 0.854, g₂(0.7) = 0.989, g₂(1.0) = 1.000, g₂(1.1) = 1.006.
  - Maximum ≈ 1.010 near σ = 0.85; slope at 0 is 2.083.
- **Outside [0, 1.1] it blows up:** g₂(1.3) = 1.18, g₂(1.5) = 1.83, g₂(2) = 8.94.
  - So s must not underestimate ‖W‖₂ by more than 10%.
  - The Rayleigh quotient uᵀWv with unit u and v never exceeds σ_max, so any estimation error is an underestimate [mine].

### 2.3 Spectral-norm estimate (App. F.2, Alg. 3; App. I; code)

- **Buffers:** each PC matrix keeps u ∈ ℝⁿ and v ∈ ℝᵐ. They start as random unit vectors and are saved in checkpoints (`persistent=True`).
- **Update:** once per optimizer step, run q = 10 iterations of v ← Wᵀu/‖Wᵀu‖, then u ← Wv/‖Wv‖ (the code divides by ‖·‖ + 10⁻⁷).
  - The code runs this after `optimizer.step()`, and once before the first step.
  - It runs under `no_grad`, on rank 0, and broadcasts the result.
- **Estimate:** s = uᵀWv + ε, with ε = 10⁻⁷ (`pc_norm_eps`).
- **Accuracy (App. I; 271M, AdamW, 22k steps):**
  - Early transient: maximum relative error below 0.08.
  - After about 3k steps: maximum below 4×10⁻³, median below 1.5×10⁻⁴.
  - W_O converges slowest.
- **Zero-init matrices** [mine, from the code]:
  - What breaks: at W = 0 the power iteration returns zero vectors. The code re-randomizes them, recomputes zeros, and then raises before the forward.
  - Why it matters to us: our attention `o`, GDN `o` and every down projection are zero-initialized.
  - Fix: keep the old u, v when ‖Wᵀu‖ = 0.
  - That is safe: PC(0) = 0, and the gradient there is finite (dPC = γ·2.083·dW at W = 0).

### 2.4 Norm recovery and γ (§3.3, §6.3–6.4)

**Table 4** (Llama-271M, AdamW): change in final validation loss against the 2.5944 baseline.

| | Without γ | With γ |
|---|---|---|
| Without norm recovery | +0.0447 | +0.0430 |
| With norm recovery | −0.0480 | −0.0547 |

- **What matters:** recovery decides whether PC helps at all. γ adds a further −0.0067 and removes the activation-RMS spikes seen at 1B (Fig. 10).
- **γ in the code:**
  - One scalar per PC matrix ("per block"), initialized to 1.0.
  - It is a 1-D parameter, so it goes to Muon's internal AdamW: LR = the base LR (1.5×10⁻³ at 1B, 4.243×10⁻³ at 271M), betas (0.9, 0.95), ε 10⁻⁸, **weight decay 0.1**. Every AdamW parameter decays in their Muon setup.
- **Scale invariance** [mine]:
  - The recovery factor is detached and s is differentiable inside W/s(W). So g(W/s(W)) is scale-invariant in W, and ⟨∂L/∂W, W⟩ = 0.
  - Consequence: no gradient ever moves ‖W‖. The effective scale is γ·‖W‖₂, with ‖W‖ set by Muon's step size and the decay.
  - So γ is exactly TII's scalar multiplier, sitting on a matrix held at its decay equilibrium.

### 2.5 Which weights (§3.3, §4.1, §6.2)

- **Default PC_blocks:** {W_O, W_gate, W_up, W_down} in every layer (dense Llama-2). Q, K and V are off.
- **Ablation (Fig. 8):**
  - **AdamW:** every variant helps. {ffn, W_O} cuts the loss by 5.47×10⁻². Adding (W_Q, W_K) is within 6.6×10⁻³ of it.
  - **Muon:** {ffn, W_O} ties for best, and some attention-side additions do worse than the plain Muon baseline.
- **Not tested:** MoE, GDN, embedding, head.

### 2.6 With Muon (§4.2, §6.1, App. H, App. J, App. K; code)

- **pc_level:** 2 under Muon, 4 under AdamW.
  - Under Muon the sweep isn't monotone: k = 2 is best and higher degrees are worse (Fig. 7b).
  - App. K.2's reason: Muon already shapes the weight spectrum implicitly.
- **Over-flattening hurts (App. J):** 8 composed degree-5 Polar Express polynomials (≈ matrix sign) do worse than the baseline under both optimizers.
- **What Muon sees:** the gradient of the raw W, through PC, by autograd. W is normalized only inside f, never as a parameter, and it keeps Muon's decay.
- **Muon configuration (App. H and code):**
  - Muon covers 2-D parameters with fewer than 10,000 rows, so the 32k-vocabulary embedding and head go to AdamW.
  - Momentum 0.95 with Nesterov; 5 Newton–Schulz steps ("simple" coefficients, in bf16).
  - Update scale 0.2·√max(n, m) (Moonlight-style RMS matching).
  - Decay p ← p·(1 − lr·0.1), with the unscaled lr.
  - Gradient clipping at 1.0 over the whole model, γ included.
- **Schedule:** cosine to 10% of peak after a 1% warmup.
  - The peak LR was tuned on the baseline only: Muon 4.243×10⁻³ at 271M, 1.5×10⁻³ at 1B (their Table 2).
  - PC reused it unchanged.
- **Setup:** sequence length 8192, 2.62M tokens per step. 271M: 57B tokens, micro-batching (8, 5). 1B: 160B tokens, micro-batching (4, 10).
- **Loss results:**
  - Muon final validation loss: −0.006 at 271M (1.07× token efficiency) and −0.012 at 1B (1.13×).
  - The Muon baseline at 271M is 2.4831.
- **Table 3** (1B, zero-shot):

| | LAMBADA | HellaSwag | Wino | PIQA | BoolQ | ARC-E | ARC-C | CSQA | OBQA | Avg |
|---|---|---|---|---|---|---|---|---|---|---|
| AdamW | 0.5026 | 0.5137 | 0.5438 | 0.7122 | 0.5645 | 0.4769 | 0.2645 | 0.2088 | 0.2980 | 0.4539 |
| AdamW + PC | 0.5366 | 0.5642 | 0.5627 | 0.7274 | 0.5554 | 0.5034 | 0.2807 | 0.2105 | 0.3300 | 0.4745 |
| Muon | 0.5717 | 0.6004 | 0.5809 | 0.7470 | 0.5550 | 0.5076 | 0.2892 | 0.1859 | 0.3540 | 0.4880 |
| Muon + PC | 0.5812 | 0.6071 | 0.5967 | 0.7486 | 0.5847 | 0.5370 | 0.2986 | 0.2048 | 0.3460 | 0.5005 |

- **Conditioning:**
  - Under AdamW (§5): the modified condition number of the FFN and W_O blocks falls from 17.3 to 7.7; the global measure from 42.4 to 25.0.
  - Under Muon, it is lower too (App. K.1; values only in Fig. 14).

### 2.7 Once per step or per forward? (code vs App. G)

- **What the code does:**
  - `PCLinear.forward` rebuilds PC(W) — Gram matrix, polynomial and autograd graph — on every forward.
  - That means every micro-batch (5 per step at 271M, 10 at 1B), on every GPU: FSDP gathers W and each rank computes PC.
  - Only the power iteration runs once per step.
- **What App. G's numbers assume:**
  - The 0.24% (Muon, k = 2) and 0.39% (AdamW, k = 4) figures divide one PC evaluation by the whole 2.62M-token step.
  - Their own bound per matrix is ((k+1)·s + 2q + 1)/B, for B tokens per evaluation, with s = min(n, m).
  - Per GPU per micro-batch at 1B, B = 4 × 8192 = 32,768. That gives up to ≈19% on W_O and ≈15% on the FFN matrices [mine].
- **What follows:**
  - The loss results stand, since the math is the same either way.
  - The headline overhead describes a once-per-step implementation the authors didn't ship. They report no wall-clock numbers.
- **Memory (App. G.2, 1B, per GPU):** +9.56% under AdamW (65.90 → 72.20 GiB) and +8.73% under Muon (64.08 → 69.67 GiB). The extra comes from autograd intermediates of the per-forward PC graph. Once per step, those intermediates exist only briefly at the end of the step [mine].

### 2.8 Our numbers, once per step (rung B, Chrysalis 6 geometry) [mine]

- **Per PC matrix per optimizer step,** forward plus backward (≈3× forward, App. G.1, k = 2):
  - 12·ℓ·s² + 6·s³ FLOPs, with s = min(n, m) and ℓ = max(n, m).
  - Plus 42·ℓ·s for the 10 power iterations.
- **Rung B:** d = 768, 12 layers, 32 experts (top-3, plus 1 shared). PolyNorm hidden width is 768 per expert and 3072 in layer 0. Each step is 262,144 tokens in 16 micro-batches.

| Matrices | Count | FLOPs per step |
|---|---|---|
| Routed experts | 11 × 32 × 2 = 704 | 704 × 8.2×10⁹ = 5.7×10¹² |
| Shared experts | 22 | 1.8×10¹¹ |
| Layer-0 MLP | 2 | 4.9×10¹⁰ |
| Attention and GDN `o` | 12 | 9.8×10¹⁰ |
| **Total** | | **≈6.1×10¹²** |

- **Against the routed experts' own matmuls:**
  - Each expert sees about 262,144·3/32 = 24,576 tokens per step.
  - Their matmuls total 704 × 6·768²·24,576 = 6.1×10¹³ FLOPs, so PC adds ≈9.4%.
  - The general rule (App. G with B = T): overhead on a matrix ≈ (k+1)·s/T, where T is the tokens it sees per step.
  - Examples: 3·768/24,576 = 9.4% for an expert; 3·768/262,144 = 0.9% for a dense matrix.
  - Finer experts lower it, since it scales with expert width over T.
- **Against our Newton–Schulz pass** (`NS_STEPS`: 8 + 2 iterations) over the same matrices: about 60·s³ versus PC's 18·s³ per square matrix. So PC ≈ 0.3× of it.
- **Per micro-batch instead:** ×16, i.e. ≈150% of the experts' matmuls. Once per step is required.
- **Memory:** only brief working space at step end (an s×s Gram matrix and polynomial intermediates for one chunk), plus u and v buffers of 2 × 768 floats per matrix.

### 2.9 PyTorch reference (batched over experts; W shaped [..., n, m])

```python
import torch

A2 = (2.083, -1.643, 0.560)  # pc_level 2: g(σ) = σ·(a0 + a1·σ² + a2·σ⁴), fitted to min(σ/0.6, 1) on [0, 1.1]

@torch.no_grad()
def power_iter(W, u, v, q=10, eps=1e-7):
    """App. F.2: warm-started, once per optimizer step (after the step, before W_eff is built)."""
    for _ in range(q):
        nv = (W.mT @ u[..., None])[..., 0]
        nv = nv / (nv.norm(dim=-1, keepdim=True) + eps)
        nu = (W @ nv[..., None])[..., 0]
        nu = nu / (nu.norm(dim=-1, keepdim=True) + eps)
        ok = nu.norm(dim=-1, keepdim=True) > 0.5   # W == 0 (zero-init): keep the old vectors
        u, v = torch.where(ok, nu, u), torch.where(ok, nv, v)
    return u, v

def pc(W, u, v, a=A2, eps=1e-7):
    """Alg. 1 lines 3-6 without γ: sg[s]·g(W/s), s = uᵀWv + eps; the gradient flows through s only in W/s."""
    s = (u[..., None, :] @ W @ v[..., :, None])[..., 0, 0] + eps
    X = W / s[..., None, None]
    tall = X.shape[-2] >= X.shape[-1]
    B = X.mT @ X if tall else X @ X.mT                       # the smaller Gram matrix
    I = torch.eye(B.shape[-1], dtype=B.dtype, device=B.device)
    P = a[0] * I + B @ (a[1] * I + a[2] * B)                # Horner
    return s.detach()[..., None, None] * (X @ P if tall else P @ X)
```

- **The paper's numerics:** it ran this in bf16 (FSDP's compute dtype).
- **Ours:** fp32 is fine at once per step. Keep s and W/s in fp32 regardless.

---

## 3. Composition and once-per-step effective weights

### 3.1 Accumulating ∂L/∂W_eff over micro-batches is exact (confirmed)

- **The math:** with θ = (W, r, c, γ) and buffers (u, v) fixed within a step, L_step = Σ_m L_m(f(θ)). Then ∂L_step/∂θ = J_f(θ)ᵀ·Σ_m ∂L_m/∂W_eff.
- **Why it's exact:**
  - A VJP is linear in its cotangent.
  - J_f depends only on θ, u and v, never on the batch.
  - Both maps qualify: f = diag(r)·W·diag(c) (Eq. 4 is the closed form), and PC with u, v frozen during the step.
- **Conditions:**
  1. Nothing changes θ, u or v between micro-batches.
     - The PC code updates u, v only after `optimizer.step()`.
     - Don't use torch's built-in `spectral_norm` parametrization: in training mode it updates u on every forward.
  2. The pull-back runs before anything reads ∂L/∂θ: clipping, MetaStep's shift.
  3. Ḡ accumulates in fp32. It already does: our `w.grad` is fp32, and the expert kernels add into it in place.
- **Precedent:** TII §2 ("Implementation") and EPFL §3.1 and App. B (the "fused weights" design) describe exactly this split for multipliers.

### 3.2 With our FP8 and bf16 weight caches

- **What changes and what doesn't:**
  - `kernels/fp8.py` `Linear.sync()` and `MoE.sync()` already build the e4m3 (or bf16) copies once per optimizer step. Only what they copy changes: f(W, r, c, u, v) instead of W.
  - The GEMMs, their backward and the in-place weight-gradient adds stay as they are. The gradient they write into W.grad is now ∂L/∂W_eff.
- **Cache keys:**
  - `MoE.sync()` keys on (w._version, w.data_ptr()). Fused AdamW doesn't bump version counters (see kernels/fp8.py's note), so multiplier updates would go unnoticed.
  - Key the expert caches on the global step counter `_steps`, as `Linear.sync()` does, or they go stale.
- **Step end:** after the last micro-batch and `SmallGrads.release()`, before `clip_grads`:

```python
def pull_back(W, r, c, u=None, v=None):
    """W.grad holds ∂L/∂W_eff summed over the step's micro-batches; W_eff = r ⊙ core ⊙ c, core = PC(W) or W."""
    G = W.grad
    with torch.enable_grad():
        Wl = W.detach().requires_grad_(u is not None)
        core = Wl if u is None else pc(Wl, u, v)
    r.grad = (G * core * c[..., None, :]).sum(-1).detach()   # Eq. 4 (zero-centred r = 1 + ρ: ρ.grad = r.grad)
    c.grad = (G * core * r[..., :, None]).sum(-2).detach()
    Gc = G * r[..., :, None] * c[..., None, :]
    if u is None:
        W.grad = Gc                     # Eq. 4: ∂L/∂W = r_i c_j Ḡ_ij
    else:
        core.backward(Gc)               # one VJP through the polynomial per step
        W.grad = Wl.grad
```

- **Batching:** do the experts in batches, chunked like Muon's `CHUNK`.
- **Clipping:** leave r and c out of the norm (TII §4.3). Also leave γ out wherever it remains [mine].
- **Layers without a cache:** either run f in the forward (TII's simpler variant) or give them a bf16 cache the same way. Both are exact.
- **Mac scoring and inference:**
  - Checkpoints carry W, r, c, u and v.
  - The Mac model must rebuild W_eff when it loads a checkpoint (it needs u and v to reproduce s exactly), or the box must export merged weights.
  - Both papers merge after training.

### 3.3 Multipliers and PC on the same matrix [mine; neither paper tested the pair]

- **Form:** W_eff = diag(r)·PC(W)·diag(c), with PC's γ dropped. γ and r form a multiplicative symmetry, and r covers what γ did.
- **What dropping γ loses:** little. Table 4 shows γ accounts for −0.0067 of PC's −0.0547.
- **Order:** keep the multipliers outside PC. Inside, the polynomial would squeeze the row and column scale spread the multipliers learn, because PC lifts small singular values and caps large ones.
- **Division of labour:** PC's recovery restores ‖W‖₂, the decay-equilibrium scale TII sets out to free. r and c free it, while PC conditions the direction.
- **Caveat:** the learned r and c re-widen W_eff's spectrum (EPFL saw gains from 0.1 to 7). So PC's conditioning claim then holds for PC(W), not for W_eff.
- **With EPFL's sphere instead of TII's form:** PC would act on the sphere's direction, where s(W) changes only with the spectrum's shape. Not tested.

### 3.4 Places in our training loop that touch this

- **MetaStep:**
  - What it does: reads W.grad after half the micro-batches, then moves W.
  - With PC, or for the multipliers' own gradients: pull back the first half at the original W before `shift()`, pull back the second half at the moved W before `restore()`, and add the two.
  - With multipliers alone, W's own pull-back is exact either way, because f is linear in W.
- **Zero-init `o` and down matrices under PC:** use the power-iteration guard (§2.3).
- **Lookahead and Muon-VS:** unaffected. W_eff is f of the weights as stored.

---

## Sources

- TII, Learnable Multipliers: https://arxiv.org/abs/2601.04890 (HTML v1 read in full; §2, §4.1–4.4, §5, App. A–C, Table 2, Figs. 4, 6, 7).
- EPFL, MD Decoupling: https://arxiv.org/abs/2606.25971 (v2 read in full; Eq. 1–2, Alg. 1–2, §4.1–4.2, App. B–D, G–I, Tables 3–4, Fig. 11).
  - Code: https://github.com/haeggee/Megatron-LM/tree/gainz, `megatron/core/optimizer/master.py` (`GainsMasterOptimizer`, `gains_weight_decay = 0.0`).
- PC Layer: https://arxiv.org/abs/2606.06470 (v1 read in full; Alg. 1–3, §3.2 Table 1, §4, §6, App. F–K, Tables 2–4, 6).
  - Code: https://github.com/Empath-aln/PC-layer: `torchtitan/pc_layer/pc_layer.py` (per-forward PC, detached recovery, differentiable s), `train.py` (`update_model_sn_state` after `optimizers.step()`), `torchtitan/optimizers/muon.py` (decay 0.1 on Muon and AdamW parameters, Moonlight scale), `train_configs/Muon_pc_1B.toml` (power_iter 10, pc_norm_eps 1e-7, pc_level 2, gamma_init_value 1.0, grad_accumulation_steps 10).
- Falcon-H1-Tiny post: https://tiiuae-tiny-h1-blogpost.hf.space/ (no multiplier hyperparameters given).
- **Not found** (paper read in full, the post checked, one code search): the multipliers' LR and optimizer in TII's main runs.
- **Our code read:**
  - `chrysalis/model.py`: Attention, LinearAttention, GatedNorm, MLP, MoE, polynorm, DepthAttn, Engram.
  - `chrysalis/optim.py`: build, Muon, MetaStep, SmallGrads, NS_STEPS.
  - `kernels/fp8.py`.
  - `train.py`: step loop, `--batch-tokens 262144`, `--micro-tokens 16384`.
