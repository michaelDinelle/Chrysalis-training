# Implementation specs A: seven levers, at the primary sources (2026-10-05)

Research only. Target read first: `chrysalis/model.py` (`MoME`, `Attention`, `LinearAttention`, `Engram`, `Block`, `Model`).

How to read this:
- Papers came from arXiv PDFs. Code was read through the GitHub API at the commits listed below.
- Equations, constants, shapes and table numbers are exact.
- Paper and issue prose is paraphrased rather than quoted at length (copyright), and every claim carries its location (section, equation, table, or file:line) so it can be checked in seconds.
- **Inference** marks my own reading wherever the source is silent.

| Source | Version read |
|---|---|
| MoME code, github.com/jojo23333/Mixutre-Of-Memory-Embedding (MIT) | `4f1e20d`, 2026-09-18 |
| ExoFormer code, github.com/jon123boss/ExoFormer (MIT) | `1f08c67`, 2026-01-28 |
| Marin, github.com/marin-community/marin | `main`, read 2026-10-05 |
| Canon code, github.com/facebookresearch/PhysicsLM4 (Apache-2.0) | `7580696`, 2026-08-21 |
| modded-nanogpt | PR #201, PR #214, follow-up commit `1ee5d10`; current trainer `4ea6b93`, 2026-09-28 |
| nanochat | `c8d93be` (engram-lite), `74554be` (revert), `dev/LOG.md` at HEAD |
| Nemotron-Flash-1B | Hugging Face repo files `modeling_nemotron_flash.py`, `config.json` |
| mamba_ssm; FLA | `e9594ce`; `8024667` |

## At a glance

| # | Lever | Form | Init | Optimizer in the source | Placement | Main pitfall |
|---|---|---|---|---|---|---|
| 1 | MoME c_grp = 2 | V/2 rows (frozen kNN token pairs) × 2M slots; top-2 per value head | table U(±√3/√d); router W, b = 0; γ gate W = 0 | table AdamW lr 0.2, β (0.8, 0.995), wd 0.001; router and γ-gate weights on Muon | value stream of every other layer (odd layers at d12) | c_grp = 4 hurt CORE; the shipped map came from a different model than the paper says |
| 2 | ExoFormer anchors | Ŝ = λ1 ⊙ RMSNorm(S_anc) + λ2 ⊙ S for Q, K, V, G; anchors = embedding × W_anc | λ = 0.5 (static); λ = 1.0 × σ(MLP) = 0.5 (dynamic) | anchor and mixer matrices on Muon; λ on AdamW, wd 0 | raw projections, before QK-norm and RoPE, every layer | anchor RMSNorm is required |
| 3 | KHA-MLP | Ṽᵢ = 2 (Vᵢ W_up ⊙ σ(Vᵢ W_gate)) W_down, all 128 × 128, shared by all heads of a layer | W_up = W_down = I, W_gate = 0 | the paper's global AdamW (wd 0.1); no own group | right after W_V, before SDPA; T^Q, T^K before QK-norm | gate-only form hurts (+0.063); on dense models Linear beat MLP |
| 4 | ShortConv / Canon | 4-tap depthwise causal conv, document-masked, no activation | Marin: identity (w₀ = 1); Canon: residual + Kaiming | Marin: plain Adam group, Adam LR, no WD | K (before QK-norm and RoPE); attention output; MoE output | V site weakest; K site removed under MLA absorption |
| 5 | Bigram hash table | row = (36313·xₜ ⊕ 27191·xₜ₋₁) mod (5V − 1); 5V rows | zeros; per-layer λ = 0.1 | modded: Adam lr 0.6, β (0.75, 0.95); nanochat: the embedding LR; record #360: β1 = 0 row-RMS Adam | added to the residual before every block | nanochat's gain vanished at d25 |
| 6 | Learned initial state | meta tokens (prepended) or a learned S₀ | meta tokens randn (std 1); Mamba2 option zeros | not stated | per sequence; per document is our variant | no published learned-S₀ result for GDN/DeltaNet |
| 7 | Mimetic V–O | per head: W_V block = √β I, W_O block = −√β I, + N(0, 0.01²), β = 0.05 | as stated | Muon (NorMuon) | MHA only | merged as plain uniform std 0.5/√d on Q, K, V and O; the sign doesn't matter |

---

## 1. MoME row grouping (c_grp)

**Sources.**
- arXiv 2609.15126v1 (Li, Sigal, Liao; 14 Sep 2026): §3.2–3.5, §4.2–4.3, Table 2, App. A.3–A.5 (Tables 9–11), A.7.2 (Table 13), A.9.1 (Table 17).
- MoME repository at `4f1e20d`: `nanochat/moe_ve_gpt.py`, `nanochat/gpt.py`, `scripts/base_train.py`, `configs/nanochat/d12_mome_c2_m24.sh`, `docs/training.md`, and the slot-map artifact `artifacts/slotmaps/t2_d24_dense_ve_6e19_20260425T075852Z_fixed_knn_table_slotmap_k2_step022412.json`.

**Equations (§3.2–3.5).**
- E_mem ∈ ℝ^{N×M×d_value}. Each memory layer has one table, shared by all H value heads (§3.5, "Multi-Head Memory").
- Row: n_t = f(x_t).
- Slot logits per value head i: ℓ_{t,i} = W_g^{(i)} h_t + b_g^{(i)} ∈ ℝ^M.
- Active set: A_{t,i} = TopK(ℓ_{t,i}, K).
- Weights (K > 1): s = σ(ℓ), α_{t,a} = s_{t,i,a} / Σ_{b∈A} s_{t,i,b}. K = 1 uses softmax instead.
- Read: m̃_{t,i} = Σ_{a∈A} α_{t,a} m_{n_t,a}.
- Injection: γ(h_t) = 2σ(W_γ h_t + b_γ) ∈ ℝ^H, and ṽ_{t,i} = v_{t,i} + γ_{t,i} m̃_{t,i}.
- The factor 2 makes γ = 1 when the gate logit starts at zero (§3.5).

**What grouping is (§3.4).**
- f : V → [N] with N ≤ V, f(x) = kNN(U^ref_x; U^ref, c_grp).
- U^ref is a lightly pretrained token-embedding matrix from a baseline run with f = id.
- The map is built offline and frozen for the whole run.
- Grouping divides the rows by c_grp and multiplies the slots per row by c_grp, so memory size stays fixed.
- c_grp is distinct from the active-slot count K (Table 7).

So c_grp = 2 means:
- Pairs of near-synonymous tokens share one row.
- Each row has 2× the slots.
- The per-head router picks 2 of 2M slots in context.
- Capacity per row grows, which mainly helps frequent tokens. Rare tokens share their rows.

**What the shipped c_grp = 2 map actually is** (inspected the JSON):
- **Shape.** V = 32,768 maps to 16,384 rows. `slot_size_histogram = {2: 16384}`: every row holds exactly 2 tokens, a perfect pairing rather than ragged clusters.
- **Source** (metadata):
  - `checkpoint_token_embedding_fixed_knn`, taken from the token embedding (`wte`, 1536-wide) of a **d24 dense value-embedding run at step 22,412**.
  - Frequencies were counted over 20M tokens.
- **Ordering.**
  - Row ids follow the first ("anchor") token's frequency, non-increasing over all 16,384 rows (I checked the whole file).
  - In every row the partner is no more frequent than its anchor.
  - Examples: row 0 = " the" + " The"; 1 = "," + "),"; 2 = "." + ")."; 3 = " of" + " Of"; 4 = " and" + " &"; 10 = " is" + " are".
  - 43 rows hold tokens never seen in the sample (byte tokens paired with special tokens).
- **Inference:** greedy pairing in descending frequency. Each unassigned token takes its nearest unassigned neighbour in U^ref. The builder script and the distance metric are not in the repository.
- **Lookup.** `slot_mapping=table` reads `slot_map[idx]` (`moe_ve_gpt.py` 427–442), and rows = ceil(V / c_grp) (`base_train.py` 870).
- **Discrepancy.**
  - §4.2 says the reference embedding came from a lightly trained d12 base run (~1B tokens, ~1e18 FLOPs).
  - The shipped map's metadata and `docs/training.md` ("Data and evaluation") say it came from the D24 run.
  - The paper does not test sensitivity to the reference model.

**Slots the gate reads.**
- K = 2 by default (§4.2; the "A2/M" naming).
- `--moe-ve-setting 0_2_24` means no shared slot, K = 2, M = 24 (`d12_mome_c2_m24.sh`).
- Selection: top-2 per value head by sigmoid score (`moe_ve_gpt.py` 480), renormalized over the pair with +1e-10 in the denominator (484).
- No load balancing: bias update `none`, balance LR 0, no auxiliary loss (config; `docs/training.md`, "Optimizer and routing").

**The 302M point at d12** (Tables 2, 10, 11; `base_train.py` 195–197):
- Backbone:
  - 12 layers, d_model 768, head dim 128, 6 heads, 6 KV heads (MHA).
  - V = 32,768; context 2048; untied embeddings.
  - 3e18 FLOPs ≈ 3.3B tokens; batch 524,288 tokens.
- Memory layers: the default alternating set with the last layer included, i.e. 0-based layers **1, 3, 5, 7, 9, 11** (6 layers).

| Memory | c_grp | Rows N | Slots M | Dim | Per layer | × 6 layers |
|---|---|---|---|---|---|---|
| 151M | 1 | 32,768 | 6 | 128 | 25.2M | 151M |
| 151M | 2 | 16,384 | 12 | 128 | 25.2M | 151M |
| 151M | 4 | 8,192 | 24 | 128 | 25.2M | 151M |
| 302M | 1 | 32,768 | 12 | 128 | 50.3M | 302M |
| **302M** | **2** | **16,384** | **24** | **128** | **50.3M** | **302M** (6 × 32,768 × 12 × 128 = 301,989,888) |
| 302M | 4 | 8,192 | 48 | 128 | 50.3M | 302M |

**Table 2 results** (3 seeds; val bpb / CORE):

| Run | Val bpb | CORE |
|---|---|---|
| Base | 0.8785 ± 0.0010 | 0.1447 ± 0.0064 |
| Bigram (N_hash × d_model, 151M) | 0.8636 ± 0.0009 | 0.1533 ± 0.0116 |
| VEmbedding (V × 6 × d_value, 151M) | 0.8633 ± 0.0006 | 0.1522 ± 0.0045 |
| MoME 151M, c = 1 / 2 / 4 | 0.8621 / 0.8611 / 0.8610 | 0.1571 / 0.1583 / 0.1554 |
| MoME 302M, c = 1 / 2 / 4 | 0.8569 / **0.8561** / 0.8565 | 0.1635 / **0.1664 ± 0.0059** / 0.1515 ± 0.0110 |

§4.3: c_grp = 2 has the highest CORE at both sizes and the lowest train and val bpb at 302M. At 151M, c_grp = 4 is marginally lowest on bpb.

**Initialization (code).**
- **Memory table:**
  - Uniform(−s, s) with s = √3 · d_model^{−1/2}, i.e. std d^{−½} = 0.0361 at 768 wide. This is the same as c_q, c_k, c_v (`gpt.py` 428, 448 → `moe_ve_gpt.py` 84–90).
  - Stored in bf16 on CUDA (`gpt.py` 472).
- **Router:**
  - W_g and b_g are zero (`moe_ve_gpt.py` 212–215).
  - Router math runs in fp32.
  - Router input is the parameter-free RMSNorm of the block input (`router_input=hidden`; `gpt.py` 771–773).
- **γ gate (code differs from the paper):**
  - Code: `Linear(32 → n_kv_head, bias=False)` on the **first 32 channels** of the normed attention input, zero-init, so γ = 1 (`gpt.py` 206–208, 225–226, 459).
  - Paper §3.5: W_γ h_t + b_γ on the full h_t.
- **Injection:** v ← v + γ ⊙ m̃ before RoPE, QK-norm and attention, on values only (`gpt.py` 222–226).

**Optimizer** (`d12_mome_c2_m24.sh`; `gpt.py` 586–707; Table 11; `docs/training.md`):
- **Memory tables:**
  - AdamW, lr 0.2 × (d/768)^{−½}, betas (0.8, 0.995), eps 1e-10.
  - Decoupled weight decay 0.001: p ← p·(1 − lr·wd) (`adamw.py` 28).
  - MobileLLM runs use table LR 0.1 (Table 11).
- **Router weight [H·M, d] and γ-gate weight [H, 32]:** being 2-D, they go to **Muon** with matrix LR 0.02, momentum 0.95, wd 0.2 (`gpt.py` 633, 700). The Muon WD is scaled by (12/depth)² and decays linearly to 0 over the run (`base_train.py` 946, 1157–1158).
- **Router bias:** AdamW at the matrix LR, wd 0.
- **Schedule:** no warmup; linear warmdown over the last 40% to 0.

**Pitfalls and notes.**
- c_grp = 4 at 302M dropped CORE to 0.1515 ± 0.0110, below c_grp = 1, at near-equal bpb (Table 2). Only c_grp = 2 improved both bpb and CORE.
- **MoE backbone** (Table 13; d24, 1 seed): MoE + MoME has val bpb 0.6913 against MoE alone at 0.6903, and CORE-22 0.2986 against 0.2886.
- **Zero-init router (inference):**
  - At step 0 every token picks the same tied pair of slots per head.
  - Slots outside that pair get no gradient until a selected slot's logit drops below theirs.
- **Seeds** (`docs/training.md`):
  - The d12 grouping rows used seeds 42, 43 and 44.
  - The bigram-indexed MoME rows used only seeds 42 and 43, although the paper says three.

**Chrysalis delta (inference, from `model.py`).**
- **Current shape:** MoME on the 3 full-attention layers (3, 7, 11), heads = kv_heads = 2, 65,536 rows × 6 slots × 128 = 151M.
- **302M at c_grp = 2 on the same 3 layers:** 32,768 rows × 24 slots × 128 = 100.7M per layer. The paper instead spreads 50.3M over each of 6 layers.
- **Code differences from the paper's code:**

| Piece | Chrysalis now | Paper's code |
|---|---|---|
| Token → row map (`_table_read`) | `idx.remainder(rows)` | fixed pairing table |
| Table init | randn × 0.02 | uniform, std 0.036 |
| `gate` init | default `nn.Linear` | zeros |
| `mix` input | full width, with bias | 32 channels, no bias |
| Optimizer for `gate` / `mix` | AdamW (`chrysalis/optim.py`) | Muon |
| Table optimizer | 5× AdamW LR, no WD | lr 0.2, wd 0.001, β2 0.995 |

- The pairing would have to be rebuilt for our 65,536-token vocabulary from Chrysalis's own trained embedding.

---

## 2. ExoFormer anchors, and the value residual

**Sources.**
- arXiv 2601.08131v4 (J. Su, 27 May 2026): §3.3 (Eqs. 4–6), §3.4 (Eqs. 7–10), §3.6 (Eqs. 11–12), §4.1–4.3, Table 1, §4.6 Table 3, App. C, D, G (Tables 7–8).
- ExoFormer repository at `1f08c67`. Its README maps the paper's static ExoFormer to `oldmodels/model3.py` and Dynamic ExoFormer to `oldmodels/model4.py`. Also read: `optimizer.py`, `train.py`.

**Setting.**
- MHA with h heads, d_k = d/h.
- G is the gate-logit projection (Eqs. 5–6):
  - G_n = H_{n−1} W^G_n with W^G_n ∈ ℝ^{d×d}.
  - Ũ_n = U_n ⊙ σ(G_n), then O_n = Ũ_n W^O_n.
  - The gate is elementwise and head-specific, applied to the concatenated SDPA output before W^O.

**Anchors (Eq. 9).**
- Q_anc = H₀ W^Q_anc, K_anc = H₀ W^K_anc, V_anc = H₀ W^V_anc, G_anc = H₀ W^G_anc, each W ∈ ℝ^{d×d}.
- They are computed once per forward and reused by every layer.
- **H₀ is the raw token embedding.** No norm is applied before the projection: anchors come from `wte(idx)` (`model4.py` 985–988).
- In code the four projections are one fused `Linear(d, 4d, bias=False)` (`model4.py` 855).
- **Normalization:** each anchor gets its own per-head RMSNorm over d_k, after projection, with learnable gain (init 1) and eps 1e-6 (`model4.py` 859–863, 916–942).
- The current layer's projections are **not** normalized before mixing.

**Static mixing (Eq. 10).**
- Ŝ_n = λ^S_{n,1} ⊙ RMSNorm(S_anc) + λ^S_{n,2} ⊙ S_n, for S ∈ {Q, K, V, G} and every layer n.
- ExoFormer also mixes in layer 0.
- Granularity:
  - E (elementwise): λ ∈ ℝ^{h×d_k}.
  - H (headwise): λ ∈ ℝ^h.
  - S: one scalar.
- Two λ per component per layer gives 8d parameters per layer (App. D, Eq. 17).
- **All λ initialize to 0.5** (§3.4).

**Order inside the attention layer** (`model4.py` 556–625):
1. Mix the raw q, k, v (568–588).
2. Per-head QK-norm with gain, on the mixed q and k (591).
3. RoPE (625).
4. SDPA with the mixed v.
5. Gate: σ(λ_g1 ⊙ G_anc + λ_g2 ⊙ G) elementwise on the SDPA output (488).
6. W_O.

§3.4 states the same: QKNorm and RoPE apply to the mixed queries and keys.

**Dynamic mixing (Eqs. 11–12).**
- DM_n(H_{n−1}) = σ(GELU(H_{n−1} W₁) W₂ + b).
  - W₁ ∈ ℝ^{d×16}, no bias.
  - W₂ ∈ ℝ^{16×8}, b ∈ ℝ⁸.
- This gives 8 scalars per token: γ^S_{n,1} and γ^S_{n,2} for S ∈ {Q, K, V, G}.
- They broadcast over all heads and channels (`model4.py` 505–528):
  - Ŝ_n = (λ^S_{n,1} γ^S_{n,1}) ⊙ RMSNorm(S_anc) + (λ^S_{n,2} γ^S_{n,2}) ⊙ S_n.
- The input H_{n−1} is the pre-normalized layer input (the attention input after `attn_norm`; `norm_pos="before"`, `train.py` 119).
- **Init:** W₂ and b start at zero, so σ = 0.5. The base λ therefore start at **1.0** (code: 0.5 × 2.0, `model4.py` 294), giving an effective 0.5 / 0.5 at step 0.
- **Code discrepancy:**
  - `DynamicMixingModule` zeroes `fc2.weight` (`model4.py` 235).
  - The model-wide `self.apply(_init_weights)` (871) then recurses into `fc1` and `fc2` (both `nn.Linear`) and redraws their weights as truncated normal, std 0.02 (906). Only the container itself is skipped (901).
  - `fc2.bias` stays 0, so in the released code σ ≈ 0.5 ± small at init, not exactly 0.5.

**Other initialization** (`train.py` 71–72; `model4.py` 898–914):
- Every Linear, including `anchor_proj` and the q/k/v/g projection, is truncated normal, std 0.02, cut at ±3σ.
- `c_proj` and `lm_head` are zero (`ZeroInitLinear`).

**Optimizer** (App. G, Tables 7–8; `optimizer.py`; `train.py` 122–130):
- **Muon** (Polar Express): lr 0.01 at 450M and 0.003 at 1B; momentum 0.95, ramped between 0.85 and 0.95 over 100 steps; cautious WD 0.1.
  - Covers every ≥2-D matrix, including `anchor_proj` and the dynamic-mixing `fc1`/`fc2` (`optimizer.py` 30–35, 64–68).
- **AdamW:** lr 0.003 at 450M and 0.001 at 1B, betas (0.9, 0.95), wd 0.
  - Covers every λ, including the 2-D elementwise ones, which are routed by name (`optimizer.py` 28, 110). Also covers the anchor norm gains and the mixer bias.
- **Training:** grad clip 1.0; z-loss 1e-5; 1000 warmup steps; linear schedule with warmdown over the last 20%.
- **Scale:** 262,144-token batches of 2048; 10B tokens at 450M, 20B at 1B.

**Results, Table 1** (~450M: 29 layers with the gate, d 1024, 16 heads, 10B FineWeb-Edu tokens; PPL / average accuracy over 6 tasks):

| Model | PPL | Avg acc |
|---|---|---|
| Base Transformer | 14.79 | 48.14 |
| Gated attention | 14.64 | 48.80 |
| ResFormer (value residual) | 14.32 | 49.65 |
| Gated + ResFormer, unnormalized | 14.25 | 49.09 |
| E-NuResFormer (first-layer anchor) | 14.15 | 49.68 |
| S-NuResFormer | 14.17 | 49.11 |
| E-ExoFormer, no anchor norm | 14.30 | 49.69 |
| **E-ExoFormer** | **14.13** | **49.85** |
| H-ExoFormer | 14.14 | 49.23 |
| S-ExoFormer | 14.15 | 49.16 |
| **Dynamic E-ExoFormer** | **14.09** | **50.27** |

- Abstract and §1: the dynamic variant is worth about 1.5 accuracy points, and matches gated attention's validation loss with about 1.5× fewer tokens.
- Table 3 (anchor depth): dynamic H₀ 14.09, H₁ 14.02, H₂ 14.09; static H₀ 14.13, H₁ 14.07.

**Pitfalls (paper).**
- **Anchor RMSNorm is the key piece.**
  - Without it E-ExoFormer is at 14.30, against 14.13 with it.
  - Without it about 3× as many λ₁ collapse below 0.001 (§4.2).
- **Q/K residuals** (§4.3):
  - Unnormalized Q/K residuals without QK-norm diverged.
  - QK-norm alone only recovers the baseline; the anchor RMSNorm on top is what produces the gain.
  - Gate-logit mixing is stable even without normalization.
- **Combining gated attention and ResFormer naively** is worse than ResFormer alone (49.09 vs 49.65). Its gradient-spike score is 0.0108, against 0.0085 for gated attention and 0.0054 for E-ExoFormer (§4.2, App. F).
- **Post-norm** instead of pre-norm hurt gated attention substantially (§3.3).
- **Granularity depends on the architecture:** E is best for ExoFormer, S has the best average for NuResFormer (§4.3).
- **Untested above 1B** (impact statement).
- **GQA:** the paper and code are MHA only.
  - Inference for our attention: size the Q and G anchors to the query heads (6 × 128), and the K and V anchors to the KV heads (2 × 128).
  - Our MoME value add would then sit on the mixed v.

### Value residual: ResFormer v5 (arXiv 2410.17897v5, 8 Jun 2025)

**Form (§3.2, Eq. 5).**
- V_n = λ_{n,1} V₁ + λ_{n,2} H_{n−1} W^V_n, with V₁ = H₀ W^V₁ (the first layer's value).
- Applied before attention in layers n ≥ 2.

**Variants (§3.2) and their initialization.**
- **Identity-ResFormer:** λ₁ = λ₂ = 0.5, fixed.
- **Constant-ResFormer:** fixed constants. Fig. 3 (82M, 8 layers) is best at λ = 2.
- **Sparse-ResFormer:** λ_{n,1} = 0 in some layers. The best hand-tuned row in Table 3 is V′_n = 5V₁ + V_n for 6 ≤ n ≤ 8.
- **Learnable-ResFormer:** λ_{n,1} and λ_{n,2} are trainable, **both initialized to 0.5**.
- **Learnable ResFormer Plus:**
  - λ_{n,2} starts at 0.5.
  - λ_{n,1} = λ_scale · e^{λ′_{n,1}} / Σ_{j=1}^{N} e^{λ′_{j,1}}, where λ_scale starts at N (the layer count) and is shared by all layers.
  - **Inference:** with λ′ starting at 0, every λ_{n,1} starts at 1. The paper does not state λ′'s initial value.

**Results.**

Table 2 (468M, 20B tokens; Wiki PPL / average accuracy):

| Model | Wiki PPL | Avg acc |
|---|---|---|
| Transformer | 24.8 | 40.6 |
| Identity ResFormer | 23.8 | 41.3 |
| Learnable ResFormer | 23.7 | 42.3 |
| Learnable ResFormer Plus | 23.2 | 42.0 |

Table 3 (82M, 8 layers; validation loss):

| Model | Loss |
|---|---|
| Vanilla | 2.739 |
| Identity | 2.712 |
| Learnable | 2.705 |
| Constant (2V₁ + V_n) | 2.700 |
| Sparse (5V₁ + V_n in layers 6–8) | 2.687 |
| Learnable Plus | 2.681 |

**Pitfalls.**
- Fig. 5 and Fig. 6: later layers want the most V₁. Learnable λ drift to that pattern, and adding V₁ only to early layers helps least.
- Training is AdamW with wd 0.1, β (0.9, 0.95). The λ get no separate group or WD exemption in the text.

---

## 3. Knocking-Heads Attention (KHA)

**Sources.**
- arXiv 2510.23052v1 (Zhou, Chen, Chen, Lan, Li; Ant Group; 27 Oct 2025): §3.2 (Eqs. 5–9), §3.3, §4.1, Tables 1–5, §4.5.2 (Fig. 3).
- No official code turned up (one search); the paper links none.

**KHA-Linear (Eqs. 5–8).**
- Q̃ᵢ = Qᵢ T^Q, K̃ᵢ = Kᵢ T^K, Ṽᵢ = Vᵢ T^V.
- T^Q, T^K ∈ ℝ^{d_k×d_k} and T^V ∈ ℝ^{d_v×d_v} are **one matrix each, shared across all heads**. Inference: one set per layer; Fig. 3 shows per-layer matrices.
- They fold into the projections at inference: W′ᵢ = Wᵢ T.
- §3.2: T^V matters most; T^Q and T^K are optional, and removing them changes the loss very little.

**KHA-MLP (Eq. 9, values only).**
- Ṽᵢ = 2 · (Vᵢ W_up ⊙ σ(Vᵢ W_gate)) W_down.
- W_up, W_gate, W_down ∈ ℝ^{d_v×d_v}, shared across all heads.
- Hidden size = d_v (128 in every run; §4.1 fixes head dim 128).
- Activation: a sigmoid gate times 2. There is no SiLU.
- It has the same parameter count as Linear with T^Q, T^K, T^V.

**Initialization (§3.3).**
- The shared matrices must start as an approximate identity.
- Linear: T^Q, T^K, T^V are diagonal-initialized.
- MLP: W_up and W_down are diagonal-initialized and W_gate is zero, so 2σ(0) = 1 and Ṽ = V at step 0.
- Inference: the diagonal is ones. The paper says identity mappings, and Fig. 3 shows weights on a 0–1 scale.
- Random initialization converges to a much higher loss (§3.3).

**Placement.**
- After the W_Q, W_K, W_V projections and before SDPA (§3.2).
- T^Q and T^K act **before QK normalization** (§4.5.2), and so before RoPE in their Qwen-style attention (QK RMSNorm; §4.1).
- Vᵢ indexes value heads, so under GQA the MLP runs once per KV head.
- Inference on the mechanism: a shared d_v × d_v map acts inside each head's vector. Heads "interact" through the shared parameters, not through mixing at a token.

**Optimizer (§4.1).**
- Adam with wd 0.1, β (0.9, 0.95), clip 1.0, FSDP.
- 5% warmup, then cosine to 10% of peak.
- LR 4.78e-4 (1T run: seq 8192, batch 4.2M) or 7.5e-4 (exploratory: seq 4096, batch 2.1M).
- KHA has no separate parameter group.
- Inference: wd 0.1 pulls T toward 0, not toward I.

**Results.**

Table 1 (A0.8B/6.6B MoE, 32 query heads, 75B tokens; Δloss by number of KV heads):

| KV heads | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| MLP | −0.017 | **−0.020** | −0.024 | −0.019 | −0.016 | −0.016 |
| Linear | −0.007 | −0.010 | −0.018 | −0.010 | −0.017 | −0.012 |

Table 2 (GQA with 4 KV heads; Δloss by type and site):
- Linear: Q −0.007, K −0.008, V −0.017, QKV −0.018.
- MLP: Q −0.008, K −0.008, V −0.024, QKV −0.024.
- **Gate alone on V: +0.063.**

Table 3 (100B tokens): MLA (Linear) −0.011, GTA −0.017, MQA −0.013, GQA 8/16 −0.010, GQA 4/32 −0.020, MHA 16/16 −0.010.

Table 5 (100B tokens; 4 KV heads, 32 query heads):
- MoE, 0.44B / 0.8B / 1.6B active: MLP −0.015 / −0.020 / −0.025; Linear −0.014 / −0.016 / −0.020.
- Dense, 0.61B / 1.68B / 3.94B: MLP −0.004 / −0.008 / −0.004; **Linear −0.014 / −0.020 / −0.008**.

1T-token run (A1.01B / 6.1B total; §4.3, Table 4):
- Fewer loss spikes in the first half of training, and 0.015 lower loss once training settled.
- Overall average 49.13 → 50.39.

**Pitfalls.**
- A standalone gate hurts (Table 2).
- The MLP variant wins on MoE models, while **Linear wins on dense models** (§4.4, Table 5).
- The gain grows from 1 to 4 KV heads (Table 1).
- MLA can only take KHA-Linear (§4.2.3).

**Chrysalis note (inference).**
- The full-attention layers have 2 KV heads, which is the Table 1 column at −0.020 for MLP.
- KHA-MLP would sit on `v` right after `self.qkv` and before the MoME add, as one 128 × 128 × 3 MLP per layer.

---

## 4. ShortConv (SConv) on keys and branch outputs; Canon layers

**Marin sources.**
- Issue #7585, the original ablation: <https://github.com/marin-community/marin/issues/7585>. Final table: [#issuecomment-5077672435](https://github.com/marin-community/marin/issues/7585#issuecomment-5077672435).
- Issue #8377: the Pallas SConv matched gate.
- Issue #9451: Belay. Batch 18 [#issuecomment-5843750617](https://github.com/marin-community/marin/issues/9451#issuecomment-5843750617), batch 19 [#issuecomment-5843937025](https://github.com/marin-community/marin/issues/9451#issuecomment-5843937025), batch 44 [#issuecomment-5853872303](https://github.com/marin-community/marin/issues/9451#issuecomment-5853872303), batch 47 [#issuecomment-5853982326](https://github.com/marin-community/marin/issues/9451#issuecomment-5853982326).
- Code on `main`:
  - `experiments/grug/moe_hero_ep/model.py`: `ShortConv` at 482–509, K site at 549–557, branch sites at 1180–1195.
  - `experiments/grug/fast_track/model.py` (Belay): `sconv` defaults at 128–130, same sites.
  - `lib/levanter/src/levanter/kernels/pallas/short_conv/reference.py`: the oracle.
  - `experiments/grug/moe_hero_ep/optimizer.py`: routing at 168–175 and 249–268.

**Form (`reference.py`; `model.py` 482–509).**
- out[b, t, c] = Σ_{lag=0}^{W−1} w[lag, c] · x[b, t−lag, c]. The weight has shape [W, C] (depthwise, per channel), with **W = 4**.
- **Init: identity.** The weight is zeros with row 0 (lag 0) set to 1 (`model.py` 499), so the layer is a pass-through at step 0.
- No bias and **no activation** at these sites.
- **No separate residual:** the lag-0 tap initialized to 1 plays that role.
- **Causal:** the input is left-padded with zeros, so positions before the sequence start read as zero.
- **Document masking:**
  - A tap whose shifted segment id differs from position t's is zeroed. The lag-0 tap is always kept.
  - The segment ids come from the attention mask (`model.py` 553–557).
- Kernel: a fused Pallas kernel on GPU, pad-and-shift elsewhere. A fused `conv_general_dilated` hit a slow cuDNN path (#7585 body).

**Where it sits** (hero and fast_track `model.py`):
- **Key site:**
  - After the K projection, on the flat m·h channels (all KV heads × head dim), before reshaping into heads.
  - So it comes **before the per-head RMS QK-norm and before RoPE** (`model.py` 549–557, then `rms_norm` at 602–603 and RoPE after).
- **Attention site:** on the attention branch output, after W_O (d channels), before the residual add (1184–1185).
- **MoE site:** on the routed + shared expert sum (d channels), before the residual add (1193–1194).
- Default sites are now ("k", "attn", "mlp"). The V site was dropped as the weakest (#7585, comment of 2026-08-17; #8359).
- In Belay, the K site on the MLA layers is **off** so that W_uk can be absorbed at inference. Belay uses a partial key offset instead (#9451 body, "Global layers").

**Optimizer** (`optimizer.py` 168–175, 249–268; #9451 body, "Optimizer"):
- SConv kernels are routed to the plain **Adam** group, together with the token embedding, router, router bias, attention output gate and 1-D norm gains.
- Adam LR = 0.087571 · tokens^−0.3461 · D^−0.3448 · √(tokens per batch) (`heuristic.py`).
- β1 0.9; β2 = clip(0.999^{tpb/131072}, 0.95, 0.9999); ε = 9.676e−18 · √(tokens/tpb).
- **No weight decay.** Only the router and attention gate get decay, and only when it is enabled.
- Linear decay to 0.05× (the Belay recipe: 1% warmup, then linear decay).
- Example from #9451 at d512 with 2384 steps: Adam LR 0.0052, β2 0.996.

**Results.**
- **#7585** (d1024, 11 layers, GQA 4:1, 16,079 steps; Paloma macro loss, baseline 3.0610):

| Variant | Paloma loss | Δ |
|---|---|---|
| All 4 sites, k = 4 | 3.0378 | −0.023 |
| Depth 3 | 3.0387 | −0.022 |
| Depth 2 | 3.0440 | −0.017 |
| All sites, global layers only | 3.0482 | −0.013 |
| MoE output only | 3.0506 | −0.010 |
| K, global layers only | 3.0531 | −0.008 |
| K only | 3.0542 | −0.007 |
| Attention output only | 3.0571 | −0.004 |
| V only | 3.0576 | −0.003 |

- **#8377** (matched controls, TPU v5p-8, four sites):
  - d512: 3.67605 → 3.62268 (−0.0534).
  - d768: 3.29501 → 3.26632 (−0.0287).
  - Throughput −5.8% and −5.7%.
- **#9451:**
  - Batch 18, d512, 2817 steps, against 3.0854:
    - No attention-output conv: +0.0005 (neutral; only the MLA layers had one).
    - No MoE-output conv: +0.0030.
    - Neither: +0.0026.
  - Batch 19, d768: dropping all branch-output convs gives +0.0049 (2.8095 vs 2.8046), so they stay.
  - Batch 47, Canon-C (conv on the normed MoE input): +0.0008 / −0.0030, noise.
  - Batch 44, partial key offset:
    - On the MLA layers, the first half of each head's key channels is replaced by the previous token's (zeroed at document starts).
    - d512: −0.0061 / −0.0116 (2 seeds). d768: −0.0039. It adds no parameters.

**Allen-Zhu's Canon layers** (arXiv 2512.17351v2, "version 3.0", 28 Jul 2026):
- Sources: §4 ("Canon Layers: Enhancing Horizontal Information Flow", Eq. 4.1); §5.4 with Figure 11 and Result 4; App. C.2. Code: PhysicsLM4 `huggingface/canon_helper.py` and `huggingface/modeling_llama_canon.py`.
- **General form (§4):** h′_t = w₀ ⊙ h_t + w₁ ⊙ h_{t−1} + w₂ ⊙ h_{t−2} + w₃ ⊙ h_{t−3}, with zero padding at the boundary.
- **Used form, Canon(res) (Eq. 4.1):** h′_t = h_t + conv1d([h_t, h_{t−1}, h_{t−2}, h_{t−3}]), kernel 4, causal.
  - Without the "h_t +" term it is Canon(no-res).
  - Code: `apply_canon` returns `hidden + conv(hidden)` when `canon_residual` is set (`canon_helper.py` 219), which is the default (`configuration_llama_canon.py` 99).
- **Sites (§4):**
  - Canon-A: before attention, after the norm (m = d).
  - Canon-B: after the Q/K/V projections (m = 3d, concatenated q, k and v).
  - Canon-C: before the MLP, after the norm.
  - Canon-D: inside the MLP, before the activation.
  - App. C.2: Canon goes after any norm and before any nonlinearity.
- **Key path in code:**
  - Canon-B runs **after** the optional QK-norm, which here is one RMSNorm over the whole flattened projection, not per head (`modeling_llama_canon.py` 338–343, 379–382).
  - It runs **before RoPE** (385–426).
  - Marin's K site runs before its norm. The two codebases differ on this point.
- **Init and implementation (App. C.2):**
  - `nn.Conv1d`, kernel 4, zero padding, PyTorch's default Kaiming-uniform init (a = √5). For a depthwise kernel that is U(−0.5, 0.5), i.e. O(1) weights, not 0.02.
  - The paper calls this init plus the residual link stable and never harmful.
  - Bias is off; the code asserts if it is enabled (`canon_helper.py` 184–195).
  - Activation is off by default (`canon_activation=False`).
- **Ablations (§5.4, Figure 11, Result 4):**
  - The residual link is essential: without it, training is slower and less stable.
  - SiLU after Canon brings no measurable benefit.
  - Gains from Canon-A/B/C/D stack.
  - Canon-ACD alone already matches conv1d/Canon-B.
- **Footnote 10:**
  - Fixed random weights already help.
  - Hand-set scalar weights such as 1, 0.4, 0.2, 0.1 can hurt.
- **Document masking:** the HF code multiplies only by the padding mask and does not pass `seq_idx` (`canon_helper.py` 128, 143; `apply_canon` 201–219). Boundary handling in their pretraining runs was not checked.
- **Optimizer:** one AdamW over all parameters with uniform weight decay; no special group (`lingua_modified/lingua/optim.py` `build_optimizer`). Pretraining used β (0.9, 0.98), ε 1e-6, wd 0.03–0.1, with LR swept per architecture (App. A–B training details).
- **Equivalence (inference):**
  - Marin's identity-init form equals Canon(res) with the conv initialized to zero.
  - Under Adam without weight decay the two parametrizations give identical updates.
  - Canon(res) as published adds an O(1) random conv on top of the identity.

---

## 5. Engram-lite bigram hash table

**Sources.**
- modded-nanogpt PR #201 (ClassicLarry; merged 2026-01-20; record 62): the PR body and the `train_gpt.py` diff. The record log is `records/track_1_short/2026-01-19_BigramHashEmbedding/40ec7bb6-….txt`, which carries the full code; line numbers below refer to it.
- nanochat `dev/LOG.md`: entries 2026-01-27 (Bigram Hash Embeddings, "Engram-lite"), 2026-01-28 (Reverted) and 2026-03-24.
- nanochat code at `c88bbf8` (engram merge): `nanochat/gpt.py`, `scripts/base_train.py`.
- modded-nanogpt current `track_1_short/ngram_table.py` and `track_1_short/perf/kernels/ngram_adam.py` (record #360, ANVIL2) for the β1 = 0 row-RMS Adam.

**Hash.**
- **modded** (log 1746; diff hunk at `get_bigram_hash`):
  - Table size 5 × 50,304 = 251,520 rows; mod = rows − 1 = 251,519.
  - The input is the flat per-rank token stream.
  - Position 0 maps to the reserved row `mod`. For t ≥ 1: row_t = (36313 · x_t XOR 27191 · x_{t−1}) mod (rows − 1), in int32 on the CPU in the dataloader.
  - BOS positions hash with the previous document's last token. The PR body says masking that was slower and no better.
- **nanochat** (`gpt.py` 70–79):
  - The same constants and formula on GPU, in int64.
  - Per row: column 0 is the reserved row.
  - Rows = 5 × V = 163,840 for V = 32,768.
- **Inference for V = 65,536:**
  - 36313 × 65,535 ≈ 2.38e9 exceeds the int32 range, so int32 and int64 arithmetic give different (both valid) hashes.
  - Pick one and keep it. modded's current table relies on int32 wraparound with Python-signed `%` (`ngram_table.py` 59–60).

**Size, init and injection.**
- **5 × V rows.** nanochat swept multipliers and found 5 best (LOG 2026-01-27, "As for optimal hyperparameters").
- **Zero init** (modded diff; nanochat `gpt.py` 265). nanochat found a small noisy init worse.
- **Width** = d_model: one 768-wide row per position.
- **Injection** at every block, x0-style. The un-normalized table output is added to the residual before each block:
  - x ← resid_λᵢ · x + x0_λᵢ · x0 + bigram_λᵢ · x0_bigram (nanochat `gpt.py` 453).
  - modded layer 0 uses (resid_λ₀ + x0_λ₀) · x + bigram_λ₀ · x0_bigram (log 1273).
- **bigram_λ:** one per layer, init 0.1 (modded log 1189; nanochat `gpt.py` 262). nanochat found 0.1 better than 0.
- **No norm** on the bigram vector: nanochat found adding one slightly worse.
- **What lost** (LOG 2026-01-27):
  - The full Engram gate (σ(q·k/√d) with a hidden-state query).
  - Injecting into the first 4 layers only.
  - Adding trigrams.
  - The PR #201 body also reports gating, trigrams and multiple hashes all losing to plain addition.

**Optimizer.**
- **modded PR #201** (log 1582, 1602–1604, 1655, 655–693):
  - Adam with β (0.75, 0.95), eps 1e-10, lr = 0.008 × 75 = **0.6** peak (the same row as the value embeddings), scaled by the LR schedule.
  - Cautious decoupled weight decay: lr² · 0.005 · 5, applied only where update · p > 0.
  - All Adam parameters step only on odd steps.
- **nanochat** (`gpt.py` 417, 420; `base_train.py` 54):
  - AdamW at the **token-embedding LR**: 0.3 × (d/768)^{−½} × batch scale; β (0.8, 0.95), eps 1e-10, wd 0.
  - The table is stored in bf16 (`gpt.py` 286).
  - The λ: lr 0.5 (scalar LR), β (0.96, 0.95).
- **The β1 = 0 row-RMS Adam** (modded record #360, ANVIL2; `ngram_table.py` 28–33, 72–79, 348–350; `ngram_adam.py` 1–14). It belongs to the later 84.6M-row bigram + trigram table, not PR #201:
  - Adam with **β1 = 0**.
  - **One fp32 second moment per row:** v ← β2 v + (1 − β2) · mean_over_768(g²).
  - Update g / (√v + ε) · lr · √(1 − β2^event). There is no first-moment bias correction.
  - Cautious weight decay with coefficient lr² · wd · wd_mul, gated on the update.
  - A row with no gradient therefore does not move, and its β2 decays are replayed lazily.
  - LR multiplier 70, WD multiplier 5, β2 0.95.
  - Updates on every 2nd step, then every 4th from step 336, with β2 squared and the WD multiplier raised to 10.
  - The table is bf16. The table of earlier records was 377,280 rows (7.5 × 50,304; `ngram_table.py` 51).

**With value embeddings.**
- The gain stacked on top of existing value embeddings in both codebases.
  - modded already had 3 gated value-embedding tables in a U-shaped layout (log 1086–1092, 1233–1236). The bigram table still accounted for −5.1 s of PR #201's −5.6 s, and the PR cut the run from 1765 to 1600 steps.
  - nanochat's d12 default carried both tables, 126M of bigram and 151M of VE parameters (LOG 2026-01-27, parameter table). On every axis (steps, wall clock, FLOPs) it beat the baseline at d12.
- **The scale caveat:**
  - nanochat removed it the next day: at d25 the gain was tiny and gone by wall clock, and it inflated VRAM (LOG 2026-01-28; restated 2026-03-24).
- **MoME's view** (arXiv 2609.15126 Table 2): at 151M, Bigram ≈ VEmbedding (0.8636 / 0.1533 vs 0.8633 / 0.1522). Their Bigram baseline adds the row at the odd layers through hidden-state per-head gates plus a per-layer scalar (App. A.6; repo `gpt.py` 750–760).

---

## 6. Learned initial state for the linear-attention layers

**Nemotron-Flash** (arXiv 2511.18890v1, 24 Nov 2025; §3.4, Table 5):
- **Form:** 256 learnable **meta tokens prepended** to the input. For linear attention they act as a learned cache initialization (§3.4).
- **Table 5** (Wikitext PPL / commonsense accuracy, without → with):

| Model | PPL | Accuracy |
|---|---|---|
| Mamba2-48L-1B | 19.04 → 18.98 | 51.71 → 52.33 |
| DeltaNet-48L-1B | 19.60 → 19.47 | 52.12 → 52.46 |
| Searched-24L-830M | 20.61 → 20.49 | 50.74 → 51.13 |

  §3.4 summarizes this as about +0.45% accuracy on average.
- **Training** (App.): 100B Smollm-corpus tokens, AdamW, cosine schedule, initial LR 5e-4.
- **Released code** (HF `modeling_nemotron_flash.py`):
  - `memory_tokens` is an `nn.Parameter` of shape [256, 2048] initialized with `torch.randn`, i.e. **std 1** (line 1290). `_init_weights` does not touch it (1223–1232).
  - It is repeated over the batch and packed in front of the input embeddings, once per sequence row (1361–1362).
  - The attention mask is extended to cover it (1369–1370).
  - Position ids cover the full extended length (1365–1366), so real tokens are shifted by 256.
  - The paper says nothing about the init, the optimizer group or packed documents.

**Hymba** (arXiv 2411.13676; §2.3, Eq. 4, Table 1), the source Nemotron-Flash cites:
- X̃ = [R, X] with **128** learnable meta tokens.
- Table 1 (300M, 100B tokens), adding meta tokens on top of KV sharing:
  - Commonsense accuracy 45.16 → 45.59.
  - Recall 48.04 → 51.79.

**Learning the state directly (h₀ / W₀):**
- **TTT** (arXiv 2407.04620; §2.7 "Learnable W₀", Table 1, 125M):
  - The initial fast-weight W₀ (θ_init) is learned in the outer loop and shared across sequences.
  - In the configuration equivalent to linear attention it is **slightly worse**: 15.23 → 15.27 PPL (+0.04).
  - The paper says the later rows (LN and residual in f, mini-batch TTT) cannot train stably without it, and that learning W₀ markedly improves stability.
- **mamba_ssm Mamba2** (`mamba_ssm/modules/mamba2.py` 39, 87–89, 133):
  - The option `learnable_init_states=False` creates `init_states` of shape [nheads, headdim, d_state], **zero-init**, flagged `_no_weight_decay`, and repeats it over the batch.
  - The Mamba-2 paper (arXiv 2405.21060) does not mention it; I found no result for it.
- **No GDN/DeltaNet result.** I found no paper that learns S₀ directly for a Gated DeltaNet / DeltaNet layer in LM pretraining and reports a result (three searches).
  - The learned-S₀ form is a reduction of the meta-token result, not a tested configuration.
- **FLA support (verified in code):**
  - `chunk_gated_delta_rule` takes `initial_state` of shape [N, HV, K, V] for N sequences, including in varlen mode with `cu_seqlens` (`fla/ops/gated_delta_rule/chunk.py` 435–436).
  - The backward returns `dh0` (202–250).
- **Inference for Chrysalis:**
  - A learned [H, 128, 128] parameter per GDN layer, zero-init, no WD (Mamba2's convention), expanded to the pack's document count. That gives every document a learned start, with gradient summed over documents.
  - About 98k parameters per layer at 768 wide.
  - Today `model.py` 752 passes no `initial_state`. `_recurrent` starts at zeros (799) and `_packed` already takes an `init` state (850).
  - Meta tokens instead would also feed the softmax layers, which already have a learned sink (`Attention.sink`), and would shift positions.

---

## 7. Mimetic V–O initialization

**Trockman & Kolter, arXiv 2305.09828v1 (16 May 2023; ICML 2023)** (§4 Eqs. 1–7, §5 "Setup", §6, Table 6, Figs. 7 and 9):
- **Model (Eqs. 1–2):**
  - W_Q W_Kᵀ ≈ α₁Z₁ + β₁I and W_V W_proj ≈ α₂Z₂ − β₂I.
  - Zᵢ ~ N(0, I/d) and αᵢ, βᵢ ∈ [0, 1].
- **Factorization (Eqs. 3–7):** SVD of the target.
  - V and proj: split Σ^{1/2} between the two factors (full rank).
  - Q and K: the reduced rank-k SVD, with k the head dim.
  - Z₂ is resampled per head (§4).
- **Inference on a typo:** the printed Eqs. 3–4 reuse index 1 and a "+β" for the V/proj factorization, which contradicts Eq. 2. Read them as factorizing α₂Z₂ − β₂I.
- **Values:**
  - ViT: α₁ = β₁ = 0.7, α₂ = β₂ = 0.4.
  - Language: α₁ = 0, β₁ = 0.5, α₂ = β₂ = 0.2, from a char-level PTB search, reused for word level (§6).
  - Sinusoidal position embeddings are required for the Q–K part (abstract).
- **Language results (Table 6):**
  - Char-level PTB 1.233 → 1.210 bpc.
  - Word-level PTB 84.84 → 82.34 PPL.
  - WikiText-103 28.87 → 28.21 PPL.
- **Pitfall (§6, Figs. 7 and 9):**
  - Pretrained GPT-2 does not show the ViT pattern: W_V W_proj turns positive in deeper layers.
  - The authors applied the method unchanged and saw no gain from modeling positive diagonals.

**modded-nanogpt PR #214** (SulRash; merged 2026-01-31; record 64, −20 steps, −1.16 s; diff `train_gpt.py` @@ −1058 and @@ −1134):
- **Shapes:** MHA with 6 heads × 128 = d_model 768. Weights are stored [out, in].
- **Per head h:**
  - W_V[h·128:(h+1)·128, h·128:(h+1)·128] = √β · I.
  - W_O over the same block = −√β · I.
  - Everything else is 0.
  - Then N(0, 0.01²) noise is added to **every** entry of W_V and W_O.
- **β = 0.05**, tuned down from 0.1. Q and K keep the uniform ±√3 · d^{−½} init.
- **Effective map:** for each head the composite V → O map is −β · I on its own 128-channel block of the residual.
  - Inference from the record code: `sa_lambdas` start at [0.5, 1.0] and scale V by 0.5 (log of #214, 1243), so the effective composite at step 0 is −0.025 · I.
- **Pitfalls in the PR:**
  - β ≥ 0.10 was too strong and destabilized training.
  - The mimetic init on Q–K showed no gain.
- **What the thread found** (PR #214 comments):
  - **Sign:** a positive-identity version gave the same loss, so the sign does not matter. The V–O structure grows during training whatever the init (the author's tracking table, 2026-01-31).
  - **Head blocks:** ClassicLarry pointed out that each head covers only its own 128 residual channels, so it is not a full identity of the attended token.
  - **Simplification:** he showed that a **plain uniform init of the whole attention bank (Q, K, V and O) with std 0.5 · d^{−½}** (bound √3 × std) recovers the full gain (4 runs: 3.2773, 3.2772, 3.2767, 3.2786; p = 0.0041).
- **What was merged:**
  - Commit `1ee5d10`, 43 s after the merge, **deleted `mimetic_vo_init`** and made that uniform init the code.
  - The README lists record 64 as "Tuned nonzero Attn V and O init".
  - The current trainer still draws `qk_bank` and `vo_bank` uniform with std 0.5 · d^{−½} (`track_1_short/model/gpt.py` 254–262).
- **Optimizer:** the attention bank is on NorMuon (lr 0.023, wd 1.2; log of #214, 1630, 1663–1667). The init was not tied to an optimizer change.
- **GQA:** neither source covers it.
  - The merged form (nonzero uniform V and O, std 0.5/√d) has no head structure and applies to GQA as is.
  - Inference, untested: a GQA mimetic version would set KV head g to √β · I on a channel block c_g, and give each of its r = 3 query heads −√β/r · I back onto c_g, to keep the composite at −β.
- **Related caution:** the Canon paper tried the separate SSM mimetic init (arXiv 2410.11135; A ≈ 1, conv ≈ I, W_Cᵀ W_B ≈ I; settings in App. C). It found no measurable benefit and some harm on shorter-context tasks (§7, discussion of Result 7.1 and Result 7.2, Figs. 31–32).

**Chrysalis delta (inference):**
- `Attention.o`, `LinearAttention.o` and `MLP.down` are zero-init (`Proj(..., zero=True)`). `qkv` uses the default `nn.Linear` init, std 1/√(3d) ≈ 0.577/√d.
- The tested change is to init O nonzero at std 0.5/√d and V at the same std.
- It was measured only at speedrun scale (124M-class, MHA, NorMuon).
