# Implementation specs B: Dual Attention Residuals, DCMHA, Gated DeltaNet-2, copy-pointer mixture, LIFT, Memory Grafting

Research lane, 2026-10-05. Read-only: papers (arXiv HTML), released code, PR threads. Nothing was run. All six primary
sources were found. Quotes are verbatim, with their locations. Anything no source states is marked **(ours)**, and
anything I could not confirm is marked **(unverified)**.

Target code read first: `chrysalis/model.py` (Attention 341–469, LinearAttention 702–859, DepthAttn 893–907,
Engram 933–1007, Block 1265–1306, Model.trunk 1400–1452, Model.tail 1487–1489), `kernels/depth_attn.py` (the Attention
Residuals depth-attention kernel), `kernels/linear_ce.py` (the fused LM head + loss kernel), and `chrysalis/data.py`
(the grafting lookup, 145–296).

## Summary

| Item | What to build | Main risk |
|---|---|---|
| Dual Attention Residuals | Two-stream history bank. Stream j is scored with RMSNorm keys from stream 1−j and reads its own values. Per branch: sigmoid input mix α, 2·sigmoid write gate β, 2×2 doubly stochastic keep ρ on the partial. The depth-attention kernel reads 2d per source. | The released launcher omits the env flags that select the paper's semantics. The streams must start asymmetric, or DAR stays Block AttnRes forever. |
| DCMHA (query-wise, post-softmax) | A low-rank (R=2) query-dependent mix of all heads' softmax weights, added to each head's own weights. Beside flash attention: a second pass that rebuilds P_h from the saved LSE and runs R·G extra P·V products. | No source pairs it with GQA, a sink or a hybrid. The speedrun's path is a local 112-key approximation at R=1, and record #92 deleted it. |
| Gated DeltaNet-2 | Channel-wise erase gate b on keys and write gate w on values, both full-rank sigmoid projections, plus KDA's channel-wise decay. FLA `chunk_gdn2` (v0.5.2, MIT). | Pass the log-decay in fp32. The chunk size is fixed at 64. The Mac path needs a new reference. NVIDIA's own code is non-commercial. |
| Copy-pointer mixture (CPLM) | A 128-d pointer head on the final normed state with a sink. α is the softmax mass of an extra `<copy>` logit. The mixture NLL replaces the hard-label term in the fused LM head + loss kernel. | Gate collapse (seed-dependent). The KD/prefix slots must not push `<copy>` down. Every scorer and sampler must use the mixture. |
| LIFT | The teacher's top-k next-token distribution at position i, embedded through E, is fed at position i+1 via a SwiGLU fusion layer (11d²). Training adds a top-k KL alignment term. The last 10% trains on the model's own states (1–2 extra no-grad passes). | Scoring and generation become sequential (or need refinement passes). Our 12-sample KD cache is a narrow channel (k≈12 keeps ~56% of the gain). The code is unreleased. |
| Memory Grafting | Frozen donor hidden states for the top 1M 2-, 3- and 4-grams, looked up by longest exact suffix match. A hit swaps the Engram module's K/V source to projected donor states; a miss uses the hashed Engram. Two recipient layers. | No code. Projection init and LR are unstated. The paper's 0.92B layer table is internally inconsistent. Our `Seq.graft` docstring disagrees with the loader. |

## Sources (all read 2026-10-05)

| Item | Primary source | Version / commit | License |
|---|---|---|---|
| DAR | arXiv 2607.18730 "Dual Attention Residuals" (TeleAI) | v2, 2026-09-06 (HTML) | CC BY 4.0 |
| DAR code | github.com/babyinsunshine/Dual-Attention-Residuals (`dual_attentions_residuals/residual_blocks.py`, `dual_residual_triton.py`, `model.py`, `tests/test_per_layer_residual_queries.py`) | HEAD 8db7839 (2026-08-12) | MIT |
| Block AttnRes (reference point) | arXiv 2603.15031 (Kimi), Fig. 2 pseudo-code, §5 | cached PDF text | — |
| DCMHA | arXiv 2405.08553 "Improving Transformers with Dynamically Composable Multi-Head Attention" | v2, 2024-06-04 | CC BY 4.0 |
| DCMHA code | github.com/Caiyun-AI/DCFormer `pytorch/dcformer/modeling_dcformer.py` | HEAD df8671f | MIT |
| Speedrun DC | modded-nanogpt record #85, `records/track_1_short/2026-05-27-MuddGatedAndDC/` (README, `this_pr_v1/*.txt` and `this_pr_v3/*.txt` logs embedding `train_gpt.py` and `dc_triton_kernels.py`), PR #315; record #92 README | master 4ea6b93 | MIT |
| GDN-2 | arXiv 2605.22791 "Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention" (NVIDIA) | v1, 2026-05-21 | CC BY 4.0 |
| GDN-2 code | flash-linear-attention tag v0.5.2 (commit 9c8e42e): `fla/ops/gdn2/{chunk,naive,fused_recurrent}.py`, `fla/layers/gdn2.py` (byte-identical to the PyPI `fla-core 0.5.2` sdist) | v0.5.2 | MIT |
| GDN-2 reference | github.com/NVlabs/GatedDeltaNet-2 `lit_gpt/gdn2.py` (read only, to confirm init) | HEAD | **NVIDIA Source Code License-NC** |
| CPLM | modded-nanogpt PR #379 "Track 1: CPLM on #360" (open, not merged; head NathanGodey/modded-nanogpt@c44cc41, updated 2026-10-05T15:47Z): `track_1_short/cplm_copy.py`, `track_1_short/perf/kernels/cplm_cross_entropy.py`, `track_1_short/model/gpt.py`, `training.py`, `train_gpt.py`, record README. PRs #376, #378 | c44cc41 | MIT (repo) |
| LIFT | arXiv 2609.38149 "Pretraining Latent Information Feedback Transformers with Teacher Supervision" | v1, 2026-09-29 | CC BY 4.0 |
| LIFT code | github.com/dortirosh1/LIFT: README only, "Code and model checkpoints are comming soon!" (sic) | 953641951c | — |
| Memory Grafting | arXiv 2605.20948 "Memory Grafting: Scaling Language Model Pre-training via Offline Conditional Memory" | v1, 2026-05-20 | arXiv non-exclusive (quotes kept short) |
| Memory Grafting code | none: no link in the paper; GitHub search ("memory grafting" engram; MemoryGrafting) found nothing | — | — |

---

## 1. Dual Attention Residuals (arXiv 2607.18730)

### 1.1 What it changes relative to our Block AttnRes

Today each history source (embedding, completed block sums) is one [N, d] tensor. A branch input is
`softmax_r(q·RMSNorm(src_r)) · src_r` (`DepthAttn`, model.py 893–907, and the Attention Residuals kernel). DAR keeps two
residual trajectories. Every history entry is a pair, and each output stream is scored with keys from the *other*
stream. Abstract: "For each target stream, DAR computes depth weights from normalized states in the opposite stream and
applies them to values from the target stream’s own history." Only the residual path changes: "while leaving the
Transformer branches unchanged" (Introduction, contributions).

### 1.2 State and shapes (paper §Methods "Overview and Notation", Eqs. 5–7)

- Branches are attention and MLP sublayers, indexed ℓ. A block is K layers, so S = 2K branches. Position i ∈ {1..S}
  within the block.
- History bank before block b: ℋ_b = (H_0, …, H_{b−1}), with `H_r = [v_r^0, v_r^1]`, each `[N, d]` (Eq. 5).
  `H_0 = [h_1, h_1]`: the token embedding, duplicated (Eq. 5 text: "We initialize H_0=[v_0^0,v_0^1]=[h_1,h_1] from the
  token embedding").
- In-block partial state after i branches: `P_b^i = [P_b^{i,0}, P_b^{i,1}]`, each `[N, d]`, local to the block.
- Retrieval set (Eq. 7): `C_ℓ = ℋ_b` if i = 1, else `(ℋ_b, P_b^{i−1})`. "Only branches with i>1 include the current
  partial state in retrieval."
- K = 1 ("Full DAR") is the finest form: one history entry per layer. "A branch-wise construction with S=1 is not used."
  The reason: the two stored streams would be collinear (Eqs. 17–18).
- **Our geometry:** `per_block = max(1, layers // attnres_blocks)` = 12 // 8 = 1. Our current Block AttnRes is therefore
  already K=1, and DAR here would be **Full DAR**: 13 history entries (embedding + 12 layers), each `[N, 2, d]`.

### 1.3 Read: cross-key, self-value depth attention (Eqs. 1, 8–10; App. A Eqs. A.1–A.10)

Kernel φ(q,k) = exp(qᵀ Norm_h(k)), where Norm_h is RMSNorm over the hidden dim (Eq. 1). There is no 1/√d, as in ours.

Per candidate C_r = [C_r^0, C_r^1] and output stream j ∈ {0,1} (Eq. 8): "For output stream j, DAR uses the
opposite-stream state C_r^{1−j} as the key and the same-stream state C_r^j as the value":

```
k_r^j = C_r^{1−j},   v_r^j = C_r^j
π_{r→ℓ}^j = exp(q_ℓ^jᵀ RMSNorm(k_r^j)) / Σ_{u∈C_ℓ} exp(q_ℓ^jᵀ RMSNorm(k_u^j))        (Eq. 9)
h_ℓ^j = Σ_{r∈C_ℓ} π_{r→ℓ}^j v_r^j                                                  (Eq. 10)
```

"Every residual branch and stream has an independent query q_ℓ^j ∈ ℝ^d", so each branch has a query of shape [2, d].

Two-phase form used by the fused kernels (App. A, "History-bank prefix" and "Exact online-softmax merge"):

```
a_{r,p}^j = (q_ℓ^j)ᵀ RMSNorm(v_{r,p}^{1−j})                                  (A.1)
ζ^j = logsumexp_r a_r^j,   h̃^{j,hist} = Σ_r softmax_r(a^j) v_r^j                  (A.2–A.5)
a_part^j = (q_ℓ^j)ᵀ RMSNorm(P^{i−1,1−j}),   v_part^j = P^{i−1,j}                   (A.6–A.8)
λ^j = σ(ζ^j − a_part^j)                                                        (A.9)
h^j = λ^j h̃^{j,hist} + (1 − λ^j) v_part^j                                      (A.10)
```

This is exactly our `merge()` (kernels/reference.py 18–24), applied per stream with cross keys.

### 1.4 Branch input and gated writes (Eqs. 11–16) and the released parameterization

Paper equations (Methods, "Block-Local Mixing and Gated Writes"): "Following mHC (Xie et al. 2026), DAR predicts
token-wise mixing and write coefficients from the two retrieved states":

```
h̄_ℓ = Norm([h_ℓ^0 ; h_ℓ^1])                        # concat → [N, 2d]          (Eq. 11)
α_ℓ = σ(h̄_ℓ W_α,ℓ + b_α,ℓ) ∈ (0,1)²
β_ℓ = 2σ(h̄_ℓ W_β,ℓ + b_β,ℓ) ∈ (0,2)²                                            (Eq. 12)
x_in = α_ℓ^0 h_ℓ^0 + α_ℓ^1 h_ℓ^1  → u_ℓ = f_ℓ(x_in)   # unchanged branch (incl. its pre-norm)   (Eq. 13)
p̄ = Norm([P^{i−1,0} ; P^{i−1,1}]),  ρ = σ(p̄ W_ρ,ℓ + b_ρ,ℓ),  M(ρ) = [[ρ, 1−ρ],[1−ρ, ρ]]       (Eq. 14)
P_b^i = [β^0 u, β^1 u]                     if i = 1
P_b^i = M(ρ) P_b^{i−1} + [β^0 u, β^1 u]    if i > 1                                          (Eq. 15)
H_b = P_b^S  (appended at the block boundary)                                                (Eq. 16)
```

"For two streams, this parameterization directly guarantees a doubly stochastic matrix: each row and column sums to
one, so no iterative normalization is required." "Thus the first branch initializes the partial state, while
subsequent branches mix its two streams before adding their gated writes." α^0 and α^1 are independent sigmoids:
nothing forces α^0 + α^1 = 1.

**Released code (residual_blocks.py, MIT).** These details are not in the paper:

- Every norm in the read path is `FixedRMSNorm` (358–367): **no learnable gain**, computed in fp32
  (`MEGATRON_DUAL_RMSNORM_FP32` default on), eps = `layernorm_epsilon` = 1e-5 (config.py `ModelConfig`). The history
  keys use this norm (`history_key_norm`).
- The mixing norms h̄ and p̄ are the same no-gain RMSNorm over the 2d concatenation, with eps divided by 2d:
  `post_norm_eps = float(norm_eps) / max(1, flat.shape[-1])` (`_dual_stream_alpha_beta_eager` 1052–1094,
  `_dual_stream_keep_eager` 968–1011).
- The linear maps carry an extra learnable scalar scale and a static bias (`_DualResidualSublayerState`, 1591–1669):

```
z = h̄ @ W_ab                                   # W_ab = dynamic_ab_fn [2d, 4], zeros
α = σ(z[:, 0:2] · s_pre  + a_static)            # s_pre = pre_branch_scale (scalar, init 1e-2); a_static [2,1] zeros
β = 2σ(z[:, 2:4] · s_post + b_static)           # s_post = h_post_scale (scalar, 1e-2); b_static [2] zeros
ρ = σ((p̄ @ W_ρ)[:, 0] · s_res + r_static)       # W_ρ = dynamic_residual_mix_fn [2d, 1] zeros; s_res 1e-2; r_static scalar 4.0
```

  `r_static` defaults to 4.0 in cross mode: "default_static_residual_logit = 4.0 if … dual_kv_mode … in {"cross",
  "cross_kv"} else 8.0" (1693).
- **Which configuration matches the paper.** The module defaults are `MEGATRON_DUAL_DEFER_STREAM_MIX=0` (289),
  `MEGATRON_DUAL_CURRENT_PARTIAL_RESIDUAL=1` (305) and `MEGATRON_DUAL_KEEP_SOURCE=attended` (322). That combination
  raises at the first non-first branch: "MEGATRON_DUAL_CURRENT_PARTIAL_RESIDUAL requires MEGATRON_DUAL_DEFER_STREAM_MIX=1"
  (2543, 2670). `scripts/train_dual_single_node.sh` sets none of these. The configuration that matches Eqs. 11–15 is
  the one pinned in the test `test_dual_paper_first_branch_marks_every_parameter_grad_ready_each_iteration`
  (tests/test_per_layer_residual_queries.py 289–363): `_DUAL_DEFER_STREAM_MIX=True, _DUAL_CURRENT_PARTIAL_RESIDUAL=True,
  _DUAL_AB_SOURCE="attended", _DUAL_KEEP_SOURCE="partial", _DUAL_FUSE_PARTIAL_KEEP_MIX=True`. That is α and β from
  the retrieved streams, and ρ from the partial. The fused Triton read does the same: in
  `_fused_prefix_residual_params_kernel` (dual_residual_triton.py 477+), the α/β accumulators read the merged retrieved
  streams `a0, a1`, and `acc_keep += p0 * w0_k + p1 * w1_k` (588) reads the partial `p0, p1`.

### 1.5 Output readout

Paper: "At the network output, learned output queries apply the same cross-key/self-value retrieval to the history
bank. The sum h_out^0+h_out^1 is passed to the original final normalization and vocabulary projection." Output
queries are `[2, d]`. There is no α/β at the output: the two readouts are summed (DAR repo `dual_attentions_residuals/model.py`
`_reduce_streams` 508–512), then final RMSNorm, then the head.

Code detail: the final readout **excludes H_0, the embedding**. It aggregates `[H_1, …, H_{B−1}, P_B^S]`. The comment
reads "Normally the block cache stores [raw_input, block1_input, ...], and final aggregation drops raw_input"
(residual_blocks.py 2766–2774). The repo's AttnRes baseline does the same: "blocks[0] is the raw embedding/input
history. The original attention_residual_block aggregates completed block outputs only." (1564–1565). Our `Model.tail`
includes the embedding source. Pick one deliberately. Both baselines in the paper excluded it.

### 1.6 Initialization (released code; the paper gives none)

- Pseudo-queries `q` [2, d] per branch, and the output queries: `init_dual_stream_query_` (1098–1122) with the
  defaults `MEGATRON_DUAL_Q_INIT=zero_antisym`, `Q_INIT_EPS=1e-3`, `Q_BALANCED=1` (295–297). With u a random unit
  vector, `q = [u, −u] · 0.02 · 1e-3`. Row norm is 2e-5, so the depth attention starts uniform (as Kimi's zero init:
  "Crucially, all pseudo-query vectors must be initialized to zero.", 2603.15031 §5) and the two streams are
  antisymmetric.
- `dynamic_ab_fn`, `dynamic_residual_mix_fn`: zeros. Statics: α logits 0, β logits 0, ρ logit 4.0 (`MEGATRON_DUAL_AB_INIT=neutral`).
  Scales `pre_branch_scale`, `h_post_scale`, `residual_scale`: 1e-2.
- At step 0 this gives α = (½, ½), β = (1, 1), ρ = σ(4) = 0.982, and uniform depth weights.

### 1.7 How DAR reduces to Block AttnRes

Take q^0 = q^1 = w, α^0 + α^1 = 1 and β = (1, 1), starting from `H_0 = [h_1, h_1]`. Then every stored pair has identical
streams, and M(ρ) acts as the identity on equal streams. So k^j = RMSNorm(v^j), and the read is Block AttnRes's read.
`x_in = (α^0 + α^1) h = h`, and `P^i = P^{i−1} + u` is the AttnRes partial sum. The output sum is 2× the AttnRes
output, and the final RMSNorm removes the factor 2. **(ours, derived from Eqs. 8–16.)**

The released init is this point, up to the 2e-5 antisymmetric query. The repo also ships an explicit
`MEGATRON_DUAL_ATTRES_LIMIT` mode, which writes `partial + β u` without transport.

**Consequence (ours):** the antisymmetric query perturbation is the only thing that breaks the symmetry at init. If both
queries start equal (for example both zero, as for AttnRes) and every other parameter is symmetric, the gradients are
symmetric and the streams never separate. DAR then trains as Block AttnRes.

### 1.8 PyTorch reference forward (ours; follows Eqs. 7–16 with the released parameterization)

```python
import torch, torch.nn as nn, torch.nn.functional as F

def rms(x, eps):                       # FixedRMSNorm: no gain, fp32
    return F.rms_norm(x.float(), (x.shape[-1],), eps=eps)

class DarBranch(nn.Module):            # one branch's read/write parameters (one per mixer, one per MLP; plus one output query set)
    def __init__(self, d, eps=1e-5):
        super().__init__()
        u = F.normalize(torch.randn(d), dim=0)
        self.q = nn.Parameter(torch.stack([u, -u]) * 0.02 * 1e-3)       # [2, d]
        self.W_ab = nn.Parameter(torch.zeros(2 * d, 4))                  # α0, α1, β0, β1
        self.W_rho = nn.Parameter(torch.zeros(2 * d, 1))
        self.a0, self.b0 = nn.Parameter(torch.zeros(2)), nn.Parameter(torch.zeros(2))
        self.r0 = nn.Parameter(torch.tensor(4.0))
        self.s_pre, self.s_post, self.s_res = (nn.Parameter(torch.tensor(1e-2)) for _ in range(3))
        self.eps, self.d = eps, d

    def retrieve(self, H, P):          # H: list of [N, 2, d]; P: [N, 2, d] or None → [N, 2, d]
        V = torch.stack(H + ([P] if P is not None else [])).float()     # [R, N, 2, d]
        K = rms(V, self.eps).flip(2)                                    # stream j keyed by stream 1−j
        logit = (K * self.q.float()).sum(-1)                            # [R, N, 2]
        return (logit.softmax(0).unsqueeze(-1) * V).sum(0)              # [N, 2, d]

    def read(self, H, P):              # → branch input [N, d], β [N, 2], transported partial [N, 2, d] or None
        N, d = H[0].shape[0], self.d
        h = self.retrieve(H, P)
        z = rms(h.reshape(N, 2 * d), self.eps / (2 * d)) @ self.W_ab.float()
        alpha = torch.sigmoid(z[:, :2] * self.s_pre + self.a0)
        beta = 2 * torch.sigmoid(z[:, 2:] * self.s_post + self.b0)
        x_in = alpha[:, 0:1] * h[:, 0] + alpha[:, 1:2] * h[:, 1]
        T = None
        if P is not None:
            rho = torch.sigmoid((rms(P.reshape(N, 2 * d), self.eps / (2 * d)) @ self.W_rho.float())[:, 0]
                                * self.s_res + self.r0)[:, None]
            T = torch.stack([rho * P[:, 0] + (1 - rho) * P[:, 1], (1 - rho) * P[:, 0] + rho * P[:, 1]], 1)
        return x_in, beta, T

def write(T, u, beta):                 # u: branch output [N, d]
    W = beta.unsqueeze(-1) * u.float().unsqueeze(1)                     # [N, 2, d]
    return W if T is None else T + W

# trunk (K layers per block; K = 1 at our 768 × 12 geometry)
H, P = [emb.unsqueeze(1).expand(-1, 2, -1)], None
for i, blk in enumerate(blocks):
    if i > 0 and i % K == 0:
        H, P = H + [P], None
    x_in, beta, T = blk.res_attn.read(H, P); P = write(T, blk.mixer(blk.n1(x_in)), beta)
    x_in, beta, T = blk.res_mlp.read(H, P);  P = write(T, blk.mlp(blk.n2(x_in)), beta)
h_out = out_query.retrieve(H[1:] + [P], None).sum(1)   # code drops H[0]; the paper text does not say so
logits = head(final_norm(h_out))
```

The Engram sublayer (Block 1300–1302) adds to both the branch input and the partial today. Under DAR, its output
would be one more branch write. Its stream gates are undefined in the paper. **(ours: open decision)**

### 1.9 What a fused kernel must compute (mapping onto `kernels/depth_attn.py`)

Per block (both branch queries at once, as today), per row n:

1. **History pass**, one read of every source. Each source is now `[N, 2d]` (both streams contiguous), so traffic per
   source doubles. Per source and row: `r^0 = rsqrt(mean(v^0²)+eps)`, `r^1 = rsqrt(mean(v^1²)+eps)`. For each branch b
   ∈ {attn, mlp}: `logit_{b,0} = (q_b^0·v^1) r^1`, `logit_{b,1} = (q_b^1·v^0) r^0`. That is four online softmaxes
   (today two), with `acc_{b,0} += p v^0` and `acc_{b,1} += p v^1`. Outputs: `h̃_{b,j}` [N, d] fp32 and `ζ_{b,j}` [N]
   for b, j ∈ {0,1}.
2. **Residual-read epilogue** per branch, after the previous branch finished (it needs that branch's partial):
   the A.6–A.10 merge for each stream with `P^{1−j}`-keyed logits; the no-gain RMSNorm of `[h^0; h^1]` and a
   [2d → 4] GEMV for α, β; the no-gain RMSNorm of `[P^0; P^1]` and a [2d → 1] GEMV for ρ; the branch input
   `α0 h^0 + α1 h^1`; and the transported `M(ρ)P`.
3. **Write epilogue** after the branch: `P' = T + β ⊗ u` (two axpys). The paper fuses this "with the gated stream
   write" for attention ("a post-attention epilogue fuses branch-output handling with the gated stream write").
4. **Backward.** The same structure as `_bwd_rows` / `_source_grad` (depth_attn.py 94–141), cross-wired. The value
   gradient for v^j comes from `Σ_b a_{b,j} dout_{b,j}`. The key gradient for v^j comes from the *other* output stream's
   logits: `d logit_{b,1−j}/d v^j = q_b^{1−j} r^j − (q_b^{1−j}·v^j) (r^j)³ v^j / d`. Keep the pass-through trick that
   gives each source a single consumer. The paper's kernels "retain the logits, shifted scores, and reduction outputs,
   but reconstruct packed v_r^j and normalized k̂_r^j from the raw H_r states and recompute current-partial keys as
   needed" (App. A, "Fusion and backward boundaries").

### 1.10 Optimizer and placement

- Paper (App. B, Tables B.1 and B.6): AdamW for all parameters, peak 3e-4 to 3e-5 (cosine), WD 0.1, β (0.9, 0.95),
  eps 1e-8, clip 1.0. Warmup is 2,000 iterations for 1B and MoE and 300 steps for the 0.1–0.5B runs. "Each reported
  result is obtained from a single training run."
- Block size: K = 2 layers for the dense runs (Tables B.1, B.2). K = 3 for the 24-layer 7B MoE (Table B.4).
- **Ours:** every DAR parameter (queries, `W_ab`, `W_ρ`, statics, scales) goes to AdamW without decay. They are
  vectors, scalars and [2d, ≤4] maps, not Muon matrices. Apply the AttnRes query-LR row (0.1×, Marin #9438) to the
  queries. It is unknown whether that row still helps with the antisymmetric init. **(unverified)**

### 1.11 Training vs inference

The math is identical. Decoding must cache, per position, every history pair (`[2, d]` per entry) and the current
partial pair. Our Mac paths (`kernels/metal.py` depth attention, the `reference.depth_attn` fallback in model.py 36–45,
and the merge) all assume single-stream sources. The 8→12 depth growth must copy both streams' parameters and history
structure.

### 1.12 Evidence (paper, single seeds, AdamW, FineWeb-Edu, 4,096 context)

- Table 3 (20 tokens/param) validation loss, baseline / DAR-Block / DAR-Full / AttnRes-Block / AttnRes-Full / mHC-4:
  0.1B 3.577 / 3.504 / 3.515 / 3.572 / 3.541 / 3.531; 0.3B 2.866 / 2.803 / 2.804 / 2.823 / 2.827 / 2.844;
  0.5B 2.796 / 2.674 / 2.653 / 2.754 / 2.708 / 2.764. "Block DAR performs best at 0.1B and 0.3B, while Full DAR
  performs best at 0.5B."
- Table 1 (1B, 50B tokens), baseline / AttnRes / DAR: loss 2.716 / 2.704 / 2.684; Paloma BPB 1.029 / 1.015 / 1.008.
  Table 2 eight-task average: 54.53 / 55.20 / 55.63.
- Table 4 (0.5B Full, parameter-matched) loss: AttnRes 2.708, +VProj 2.757, SelfKV 2.678, FixedKV 2.690, CrossV 2.664,
  DAR 2.653.
- Table 5 (7B MoE): 114 / 104 / 94 K tok/s; peak 59.8 / 67.4 / 70.5 GiB. "DAR adds approximately 0.363M total and
  active parameters over Attention Residuals, reduces throughput by 9.23%, and uses 3.1 GiB (4.57%) more peak memory
  per GPU."

### 1.13 Pitfalls

1. **Env-gated semantics.** Reproduce the test configuration, not the module defaults (§1.4).
2. **Symmetry.** The streams must start asymmetric (§1.7).
3. **Embedding in the output readout:** the code drops it, the paper text is silent, ours includes it (§1.5).
4. **Norm eps.** Keys use 1e-5 and the mixing norms 1e-5/(2d). Our kernel uses 1e-6. Not important, but the
   numerics test must match whichever we pick.
5. **Parameter counts disagree (unresolved).** The released code has 12d+8 parameters per branch, 11d more than
   AttnRes's one query. Table B.3's Full delta matches that (DAR-Full − AttnRes-Full ≈ 11d per branch at 0.1B). The
   Block delta does not: DAR-Block − AttnRes-Block ≈ 5.5d per branch. Neither does the 7B delta: 0.363M at d=2048
   over 48 branches ≈ 3.7d, against ≈1.08M implied by the released Megatron code. The dense-run code is unreleased.
   The Block runs may share states across a block's branches. **(unverified)**
6. **Memory.** The sources double (13 × 2 × N·d bf16), and decoding caches double.

---

## 2. DCMHA: query-wise post-composition (arXiv 2405.08553; modded-nanogpt record #85)

### 2.1 The Compose function (§3, Eqs. 3–8; App. D pseudo-code)

DCMHA inserts Compose before softmax (on scores) and after softmax (on weights), per query/key pair (i, j), on the
H-vector of heads `A_:ij` (Eq. 4). The five branches (Eq. 7) are:

```
A'_:ij = A_:ij W_b  +  A_:ij w_q1 w_q2  +  A_:ij ⊗ w_qg  +  A_:ij w_k1 w_k2  +  A_:ij ⊗ w_kg
```

- **Dynamic low-rank projection from the query** (Eq. 5):
  `w_q1, w_q2 = Chunk(GELU(Q_i W_q1) W_q2, dim=1)`, `w_q1 = Rmsnorm(Reshape(w_q1, (H,R)), dim=0)`,
  `w_q2 = Reshape(w_q2, (R,H))`, with `W_q1 ∈ ℝ^{D_m×I}`, `W_q2 ∈ ℝ^{I×I}`, I = 2HR. "(in this work we set R=2)".
  "We apply RMSNorm without scaling to w_q1 along the number-of-head dim before multiplying it with A_:ij to stabilize
  training". Q_i is the layer's input hidden state (`Q, # B * T * D_m` in App. D), not the per-head query vector.
- **Dynamic gate** (Eq. 6): `w_qg = tanh(Q_i W_qg)`, `W_qg ∈ ℝ^{D_m×H}`. This is the "dd" (dynamic diagonal) branch in
  the code: `self.dd`, then `post_qdd`.
- **Static part.** W_b (H×H, "Talking-Heads") is in the definition, but it is replaced by the identity: "the static
  base projection (Branch 1 in Figure 2) can be replaced by a simple skip connection (i.e. directly adding A_:ij to the
  final sum) with little degradation in performance" (§3.1). The released code keeps `sw` = identity unless `use_sw`
  (modeling_dcformer.py 326–331, 743–754).
- **Where:** post-composition acts on the softmax output (bf16 in the code: `probs = probs.to(torch.bfloat16)` and
  then `_cross_head_proj`, 737–738), before `probs @ v`.

**Query-wise post-composition only (the target).** For query t, key s, heads h, h':

```
P'_h[t,s] = P_h[t,s] + Σ_{r=1..R} w2[t,r,h] · Σ_{h'} w1[t,h',r] P_{h'}[t,s]   (+ tanh(x_t W_qg)[h] · P_h[t,s]  if the gate branch is kept)
[w1 ; w2] = GELU(x_t W_q1) W_q2  →  view (2, R, H);  w1 ← w1 / rms_over_H(w1)   (eps 1e-6, no gain)
y'_h[t] = Σ_s P'_h[t,s] v_{g(h)}[s]
```

`x_t` is the attention block's normed input (in our Attention.forward, the `x` already passed through `n1`).

### 2.2 Shapes and initialization for our attention (d=768, H=6, KV heads 2, D=128)

- `W_q1`: [768, 2HR] = [768, 24]; `W_q2`: [24, 24] (R=2); optionally `W_qg`: [768, 6]. That is about 19K parameters
  per layer, ×3 full-attention layers.
- Paper (§4, Implementation Details): "We use normal initializers with standard deviations of 0.02/(√(2HR)(H+R)) and
  0.05√(2/(D_m+H)) for the dynamic projection/gating generating parameters W_q2, W_k2, and W_qg, W_kg respectively."
  "This ensures that the dynamic projection and gating weights have small enough values at the beginning of training,
  which is found to be critical for successful training." "For the other parameters of DCMHA, we use Xavier normal
  initializer."
- Code (modeling_dcformer.py 313–321): `qkw_std = 0.02 / (sqrt(2*H*rank) * (H + rank))`,
  `dd_std = 0.05 * sqrt(2/(H + dim))`, `dw1_std = sqrt(2/(dim + dynamic_w_hidden_dim))` with hidden 4H (= 2HR at
  R=2, line 468).
- For us: `W_q2` std = 0.02/(√24 · 8) ≈ 5.1e-4; `W_q1` std = √(2/(768+24)) ≈ 0.050; `W_qg` std ≈ 0.0025.
- Optimizer (paper App. C): AdamW (0.9, 0.95), clip 1.0, WD 0.1, cosine to 10%. The parameters are not separated from
  the rest.

### 2.3 Ablations (Table 9, 405M Transformer++ on the Pile; Table 10)

- Table 9 ppl: TFM++ 11.68; +static proj. 11.17; +dyn. proj. 10.95; +dyn. gate 11.31; +all 10.79; DCFM++ (= dyn.
  proj. + gate) 10.83; +query-wise 10.89; +key-wise 10.91; +pre comp. 11.54; +post comp. 11.05; R=1 10.87, R=2 10.83,
  R=4 10.89.
- §4.6: "post-compose on attention weights is significantly more effective than pre-compose on attention scores";
  "query-wise and key-wise branches can work independently with little interaction between them"; "There is slight
  performance gain when increasing the dynamic project rank R from 1 to 2, but further increasing the rank has no
  positive effect".
- Neither table has a "query-wise, post-only" row. "+query-wise" = query-wise branches pre and post; "+post comp." =
  query- and key-wise branches, post only.
- Table 10 (local:global and query-wise trade-offs), 405M ppl: 1:1 10.83, 3:1 10.78, 7:1 10.83, 1:1 QW 10.89, 3:1 QW
  10.92. 6.9B training throughput relative to TFM++: 83.1%, 86.6%, 88.1%, 91.5%, 92.5%.
- §3.2: "there is little difference between grouped composition and all-heads composition on performance as well as
  speed."

### 2.4 The speedrun's narrow DC path (record #85)

README: "The DC path is deliberately narrow: post-only, no pre-composition, no dense-dense term, only on the final
non-paired attention layer. The base attention still comes from FA3; the custom Triton kernel recomputes the
local-window QK softmax and adds the DC correction." "Known isolated experiments suggest DC alone accounts for about
**0.0046** of that gap". "no-DD" in the kernel name is the absent `dd` gate branch of the DCFormer code.

v1 code (from the `this_pr_v1` log, MIT):

- `dc_gate` (log lines 1080–1090): `hidden = gelu_tanh(x @ dc_w1ᵀ)`; `raw = hidden @ dc_w2ᵀ → view (B, T, 2, H)`;
  `post_w1 = rms_norm(raw[...,0,:] over H, eps=1e-6)`; `post_w2 = raw[...,1,:]`. That is **R = 1**, query-wise
  only, no gate. `x` = `attn_in_normed`, the attention input.
- Banks (1246–1283): `dc_w1_bank` [L−1, 2H, d] ~ N(0, √(2/(d+2H))²); `dc_w2_bank` [L−1, 2H, 2H] zero, except rows
  0..H−1 (the w1 outputs) ~ N(0, (√(1/2H)·2/(H+2)·0.01)²). **The w2 rows start at exactly zero, so the correction
  starts at zero.**
- Optimizer (1982–1987): Adam, betas (0.9, 0.99), `lr_mul 0.25` on base lr 0.008, `wd_mul 0.0`, for both banks.
- Call (1153–1160): `y = dc_attention_postonly_nodd_correction_add_base_triton(y, q, k, v, dc_weights, None,
  scaling=yarn.attn_scale, window=112, seq_lens=seqlens)` on layer 10 only (`self.dc_layers = [10]`). That layer's
  base attention uses the *long* window (`bm_sizes[10] = ws_long`, 1468). The correction therefore composes softmaxes
  **renormalized over the last ≤112 keys of the document**, not the base attention's weights.
- Kernel (`dc_triton_kernels.py` in the log, 3331–4645): "layer-10 post-only DC, H=6, D=128, W<=128, split FA3 base
  output plus fused Triton correction, with native Triton backward." Forward: per query tile, recompute `q_h·k_h` for
  all 6 heads over the window, compute per-head local softmax, `a_acc = Σ_h w1[t,h] p_h`, then for each head
  `out_h = base_h + w2[t,h] · (a_acc @ v_h)`. It saves per-head LSE for the backward. The wrapper raises unless H=6,
  D=128 and 0 < window ≤ 128.
- v2/v3: "`dc_gate` only validates shape, RMS-normalizes `w1` across heads, and returns contiguous `(post_w1,
  post_w2)`." In v3 the DC tensors are generated by the MUDD gate: `dc_weights[10] = (post_gate[..., 29:35],
  post_gate[..., 35:41])` (v3 log 1519), with `bs_init[1, 29:35].fill_(dc_w1_gate_bias)  # post dc[10] w1, output
  starts at 1.0` (1396).
- **Later removal.** Record #92 (ANVIL2) README: "**Deleted by this PR:** `dc_triton_kernels.py` (the dual-chunk
  attention correction, whose layer is gone)." The current track-1 `model/attention.py` has no DC path.

### 2.5 GQA: what changes with shared values (ours, derived from §2.1)

```
y'_h = (1 + gate_h) · y_h + Σ_r w2[t,r,h] · z_{r,g(h)}[t],    z_{r,g}[t] = Σ_s A_r[t,s] v_g[s],    A_r[t,s] = Σ_{h'} w1[t,h',r] P_{h'}[t,s]
```

- A_r mixes **all** heads' attention maps, across groups, so the extra pass needs every head's P. The value products
  are per (rank, KV group): **R·G extra P·V products** (2·2 = 4 here), not R·H.
- If the composition were limited to heads of the same group, it collapses to an output mix,
  `Σ_{h'∈g} c_{hh'} y_{h'}`, which needs no extra pass. The cross-group part needs the pass.
- All published DCMHA results are MHA. DCFormer's training path computes `query @ key.transpose(-2, -1)` with
  per-head keys (728–741), and the speedrun has 6 KV heads. **GQA + DCMHA is untested.**

### 2.6 Exact composition beside flash attention (ours; the record's pass is the local approximation)

Our `varlen_attn` already returns `lse [H, N]` (model.py 374–375). The second pass needs no online softmax:

- **Forward**, per (query tile, key tile) in the causal, document-masked range:
  - For each head: `s_h = q_h k_{g(h)}ᵀ/√D` (fp32), then `P_h = exp(s_h − lse_h)`.
  - For each rank: `A_r = Σ_h w1[:,h,r] P_h`.
  - For each (r, g): `Z_{r,g} += A_r @ V_g`.
  - Epilogue: `y'_h = y_h + Σ_r w2[:,r,h] Z_{r,g(h)}`.
  - FLOPs per (t,s): QK 6·128·2 = 1,536; mix 24; P·V 4·128·2 = 1,024. Flash forward is 3,072 per (t,s), so the pass
    is ≈0.83× a flash forward. Save `Z` (R·G·D = 512 fp32 per row) or recompute it.
- **Backward** (treat `lse` as a constant input: the softmax Jacobian below is complete):
  - `dZ_{r,g} = Σ_{h∈g} w2[:,r,h] dY'_h`
  - `dw2[:,r,h] = dY'_h · Z_{r,g(h)}`
  - `dV_g += Σ_r A_rᵀ dZ_{r,g}`
  - `dA_r = Σ_g dZ_{r,g} V_gᵀ`
  - `dw1[:,h,r] = Σ_s P_h dA_r`
  - `dP_h = Σ_r w1[:,h,r] dA_r`
  - `D_h = Σ_s P_h dP_h = Σ_r w1[:,h,r] dw1[:,h,r]`
  - `dS_h = P_h (dP_h − D_h)/√D`, then into dq_h and dk_{g(h)}.
  - Two sweeps over keys: one for dw1 (hence D_h), one for dS. The base flash backward runs unchanged on dY'.
- **Interplay with our layer.** MoME adds to `v` before attention, so the composition sees the same `v`. Recommended
  order **(ours)**: add the correction to `y` before the sink factor `σ(lse − sink)` and before the sigmoid output
  gate (model.py 397–401). The target head's sink then scales its composed distribution, and the existing gate takes
  the place of DCMHA's gate branch (Table 9: the gate branch alone moves ppl 11.68 → 11.31).
- The lighter alternative is the record's: R=1, recomputed local softmax over ≤128 keys. On a full-attention layer
  that drops most of the context from the composition.

### 2.7 Pitfalls

1. No hybrid, GQA or sink evidence. Only 6 heads (DCFormer used 16–32).
2. w2 must start at or near zero. The paper calls the small init "critical for successful training".
3. The RMSNorm on w1 is over heads, without a gain.
4. The record's composition is local (112 keys) on a long-window layer. Its 0.0046 nats is "isolated experiments",
   reported informally.
5. Record #92 deleted the path, so there is no maintained kernel to borrow. The record's Triton kernel is hard-coded
   to H=6, D=128, MHA, W ≤ 128.
6. Mac/Metal paths (`_attend`, `metal.attend_pack`, decode) must get the same composition, with a numerics test.

---

## 3. Gated DeltaNet-2 (arXiv 2605.22791; FLA `fla/ops/gdn2` v0.5.2)

### 3.1 Recurrence (§3.1, Eqs. 8–10)

```
e_t = b_t ⊙ k_t,   z_t = w_t ⊙ v_t,   D_t = Diag(α_t),  α_t = exp(g_t) ∈ (0,1]^{d_k}
S̄_t = D_t S_{t−1};  r_t = S̄_tᵀ e_t;  S_t = S̄_t + k_t (z_t − r_t)ᵀ                       (Eq. 9)
S_t = (I − k_t (b_t ⊙ k_t)ᵀ) D_t S_{t−1} + k_t (w_t ⊙ v_t)ᵀ,   o_t = S_tᵀ q_t           (Eq. 10)
```

- State `S ∈ ℝ^{d_k×d_v}` per head. `b_t ∈ [0,1]^{d_k}` is the erase gate (key axis); `w_t ∈ [0,1]^{d_v}` is the write
  gate (value axis).
- "Gated Delta Rule-2 recovers KDA exactly when b_t=β_t 1_{d_k} and w_t=β_t 1_{d_v}. It recovers Gated DeltaNet by
  further setting α_t=α_t 1_{d_k}." FLA chunk.py docstring: "Setting ``b_t = w_t = beta`` (scalar) recovers KDA;
  further collapsing ``g_t`` to a scalar recovers Gated DeltaNet v1."
- Chunk form (§3.3, Eqs. 18–25): with `γ_r = exp(Σ_{i≤r} g_i)`, `Ē = γ ⊙ (B ⊙ K)`, `K̄ = γ^{−1} ⊙ K`,
  `Z = W ⊙ V`, `T = tril(Ē K̄ᵀ, −1)`, `A = (I + T)^{−1}`, `Y = A Ē`, `U = A Z`:
  - end-of-chunk state `S_{n+1} = Diag(γ_C) S_n + K_tailᵀ (U − Y S_n)`, with `K_tail` rows `(γ_C/γ_r) ⊙ k_r`
  - output `O = Q_γ S_n + A_qk (U − Y S_n)`
  - "Equations 23 and 24 have the same shape as the KDA chunk equations."

### 3.2 Gate parameterization and initialization

- Paper (Eqs. 11–12; App. C.1): `b_t = σ(W_b x_t)`, `w_t = σ(W_w x_t)`. "The erase projection has shape d_model →
  H d_k. The write projection has shape d_model → H_v d_v." Both are full rank, without bias.
- Decay: `g_t = −exp(a) ⊙ softplus(W_f x_t + δ)`. "The vector a is stored per key head and broadcast across the d_k
  channels of that head. The bias δ is stored per key channel." "In practice this decay activation is computed in fp32
  before the kernel consumes it, which avoids precision loss in the cumulative log-decay."
- Negative eigenvalues: b × 2 (range [0, 2]); w stays in [0, 1]. Table 5: "expanding the erase range from [0,1]^{d_k}
  to [0,2]^{d_k} gives no consistent gain at this scale." FLA's docstring says b is "Typical range: ``[0, 2]``"; the
  layer default is `allow_neg_eigval=False`.
- FLA layer (`fla/layers/gdn2.py`, "Adapted from NVIDIA's reference implementation"):
  - q/k/v: separate Linear (d → H·K, H·K, H_v·V), each with a ShortConvolution (kernel 4, SiLU) (149–171).
  - `f_proj`: low rank, `Linear(d, head_v_dim) → Linear(head_v_dim, key_dim)` (174–177), the same shape as our KDA
    `self.a`.
  - `b_proj = Linear(d, key_dim)`, `w_proj = Linear(d, value_dim)` (179–180).
  - `A_log = log U(1, 16)` per head; `dt_bias` = inverse-softplus of `dt ~ logU(1e-3, 0.1)` clamped ≥ 1e-4, per key
    channel. Both `_no_weight_decay` (183–190).
  - `g = −exp(A_log)[h] · softplus(f_proj(x).float() + dt_bias)`; `b = sigmoid(b_proj(x))`; `w = sigmoid(w_proj(x))`
    (259–270).
  - Output: `o_norm = FusedRMSNormGated(..., activation="sigmoid")` with a low-rank `g_proj` (192–198).
- Paper and NVIDIA code differ from FLA in two places. App. D.5: "All linear layers are initialized with Xavier
  uniform weights and gain 2^−2.5. Biases are initialized to zero when present. After the attention computation, the
  output is passed through an RMSNorm and SiLU gate before the final output projection." NVIDIA `lit_gpt/gdn2.py`
  confirms the Xavier gain-2^−2.5 init and `FusedRMSNormSwishGate`. **That repo is NVIDIA Source Code License-NC:
  don't copy from it. FLA's MIT version is the one to use.**
- With the small init, σ(W x) ≈ 0.5, so GDN-2 starts as KDA with β ≈ 0.5.
- Optimizer (paper §4): "We use AdamW with peak learning rate 4×10^−4, weight decay 0.1, gradient clipping at 1.0,
  cosine decay, a 1B-token warm-up, and a global batch size of 0.5M tokens." A_log and dt_bias are excluded from decay.

### 3.3 FLA API (v0.5.2, `fla/ops/gdn2/chunk.py` 195–363)

```python
chunk_gdn2(q, k, v, g, b, w, scale=None, initial_state=None, output_final_state=False,
           use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False, cu_seqlens=None, cu_seqlens_cpu=None,
           safe_gate=False, lower_bound=None, disable_recompute=False, return_intermediate_states=False,
           state_v_first=False, **kwargs)  -> (o [B,T,H,V], final_state [N,H,K,V] fp32 or None)
```

- Shapes: `q, k, g, b: [B, T, H, K]` (asserted equal, 323–328). `v, w: [B, T, H, V]` (asserted, 329–336).
  K ≤ 256. `scale` defaults to K^−0.5.
- `cu_seqlens [N+1]` (int64) requires B = 1 (292–302). `initial_state` must be fp32 with one state per sequence
  (298–304).
- `chunk_size` must be 64: "The blocked solver in chunk_intra is hardcoded to NC=4 sub-chunks of size 16, which
  assumes BT == 64." (311–315)
- `use_gate_in_kernel=True` computes `−exp(A_log)·softplus(g + dt_bias)` in the kernel (needs kwargs `A_log`,
  `dt_bias`). `safe_gate` + `use_gate_in_kernel` require `lower_bound ∈ [−5, 0)` (317–321). NVIDIA and the FLA layer
  use `use_gate_in_kernel=False`, with g computed in fp32 outside. The chunk cumsum outputs fp32 (`chunk_local_cumsum`
  `output_dtype=torch.float`).
- Decoding: `fused_recurrent_gdn2(q, k, v, g, b, w, A_log=None, dt_bias=None, scale=None, initial_state=None,
  output_final_state=False, use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False, lower_bound=None,
  state_v_first=False, cu_seqlens=None)`, inference only (fused_recurrent.py 351+).

### 3.4 Naive references to test against (`fla/ops/gdn2/naive.py`)

- `naive_recurrent_gdn2(q, k, v, g, b, w, scale=None, initial_state=None, output_final_state=False)` (23–83): token
  by token in fp32. Restated:

```python
S = h0.clone() if h0 is not None else zeros(B, H, K, V)             # fp32
for t in range(T):
    S = S * g[:, t].exp()[..., None]                                 # channel-wise decay on the K axis
    erase = ((b[:, t] * k[:, t])[..., None] * S).sum(-2)             # read along b⊙k  → [B, H, V]
    S = S + k[:, t][..., None] * (w[:, t] * v[:, t] - erase)[..., None, :]
    o[:, t] = ((q[:, t] * scale)[..., None] * S).sum(-2)
```

- `naive_chunk_gdn2(..., chunk_size=64)` (86–205): the WY form with an explicit `[BT, BT, K]` pairwise decay tensor
  and forward substitution.
- Paper App. D.6: "In fp64 reference tests, gradients for Q, K, V, B, W, the log-decay, and the initial state agree to
  machine precision." Run the same fp64 check against `naive_recurrent_gdn2` before trusting the fast path. Our
  gradcheck found FLA's fast KDA gate path off on dt_bias (RECIPE.md).

### 3.5 Fit to our `LinearAttention` (model.py 702–859)

- Keep the fused `qkv` Proj, ShortConv, SiLU, the L2 norm on q/k and the output norm·sigmoid-gate·`o`.
- New kind `gdn2`:
  - `self.a`: low-rank `Linear(d, 128) → Linear(128, H·128)` (as KDA, 727).
  - `A_log`: per head `log U(1,16)` (as GDN, 723).
  - `dt_bias`: per channel [H·128], inverse-softplus of `logU(1e-3, 0.1)`.
  - `self.b`: [d → H·128]. `self.w`: [d → H·128].
- Forward: `g = −exp(A_log)[:,None] · softplus(a(x).view(n,H,128).float() + dt_bias.view(H,128))` in fp32. Today's GDN
  path casts `g` to bf16 (752); don't do that for GDN-2 (paper D.1). Then `b = σ(self.b(x))`, `w = σ(self.w(x))`, and
  `o, _ = chunk_gdn2(q, k, v, g[None], b[None], w[None], cu_seqlens=seq.cu64, cu_seqlens_cpu=seq.cu_cpu)`.
- Extra parameters per layer at 768 wide: 2·768² = 1.18M for b and w, plus ≈0.2M for the low-rank decay. About 12.4M
  across 9 layers. **(ours)** b and w could go on Muon as per-head blocks (`Proj(d, H·128, heads=H)`), but the
  sources trained them with AdamW.
- Mac inference path: `_recurrent` and `_packed` and the Metal kernels implement scalar-decay GDN. GDN-2 needs a
  PyTorch chunk path with per-channel decay. The factorized `γ`/`γ^{−1}` form overflows in fp32 when a chunk's
  cumulative log-decay passes about −88. Use the explicit pairwise-difference form (as `naive_chunk_gdn2`) or
  sub-chunks of 16 (as the FLA kernel), looping over chunks so that `[chunks, H, 64, 64, 128]` never materializes.

### 3.6 Evidence

- Table 2 (1.3B, 100B FineWeb-Edu tokens), hybrid rows Wiki ppl / LMB ppl / avg: GDN 16.00 / 10.82 / 52.25; GDN-2
  15.62 / 10.43 / 53.97. Recurrent-only: GDN-2 15.90 / 11.41 / 53.11.
- Table 5 (recurrent): w-only (scalar b) 16.55 / 11.62 / 52.45; b-only (scalar w) 16.12 / 11.50 / 52.79; full GDN-2
  15.90 / 11.41 / 53.11. "Keeping channel structure only in b_t recovers most of the full model on language modeling
  and retrieval, whereas keeping it only in w_t recovers less."

### 3.7 Pitfalls

1. fp32 g.
2. Chunk 64 only.
3. B = 1 with `cu_seqlens`.
4. `initial_state` fp32 (relevant to the learned-initial-state row).
5. b's range: the paper says [0,1], the FLA docstring says "[0, 2]". Keep `allow_neg_eigval` off.
6. Gate gradients must pass an fp64 check.
7. The NC license on NVIDIA's repo.
8. The Mac path needs a new reference, plus decode with a per-channel decay state update.

---

## 4. Copy-pointer output mixture, CPLM (modded-nanogpt PR #379; PRs #376, #378)

Status: PR #379 is open, not merged, "Paper coming soon!". Shipped flags: `CPLM=1 CPLM_QK_NORM=1
NUM_SCHEDULED_ITERATIONS=978 CPLM_EVAL_BLOCK=8192` (train_gpt.py 15). Every other `CPLM_*` flag is at its default.

### 4.1 The mixture and the gate

PR body: "p(y) = p_lm(y) · (1 − α(1 − a_sink)) + α · p_copy(y)". "**Gate α:** softmax mass of a `<copy>` slot, i.e.
one of lm_head's existing padding rows (id 50257), under the same softcap. `p_lm` is renormalized over the real
vocabulary."

```
z = softcap(h W_headᵀ) over V + 1 columns (incl. <copy> = c)     # h: final normed hidden [N, d]
lse = logsumexp(z);  p_full(y) = exp(z_y − lse);  α = exp(z_c − lse)
p_t(y) = p_full(y) / (1 − α)                                      # LM over the real vocabulary
p(y)   = p_t(y) · (1 − α(1 − a_sink)) + α · p_copy(y)
       = p_full(y) · (1 + α·a_sink/(1 − α)) + α · p_copy(y)        (cplm_cross_entropy.py header, lines 6–7)
loss   = −log(p(y) + 1e−9)
```

- The mixture sums to 1: (1 − α + α·a_sink) on the LM side plus α(1 − a_sink) on the pointer side (record README,
  "Validity").
- In the shipped config α is not a separate gate head. `CPLM_EXT_GATE=1` (σ(w·h + b), init 0.05) exists but is off.
- Because the head starts nearly uniform, α starts near 1/|V|. **(ours, from the record's lm_head init N(0, 0.005²),
  gpt.py 215)**

### 4.2 The pointer (cplm_copy.py; gpt.py 913–1011)

- **Inputs.** The final normed hidden state, the same `x` the LM head sees (`self._loss(norm(x), ...)`, gpt.py 865).
  `copy_qk_bank` [2, 128, d]: `q, k = F.linear(xf, bank[:2].flatten(0,1)).chunk(2)`, each [N, 128] (gpt.py 917–918).
- **QK norm** (shipped): `q = rms_norm(q)·copy_qk_gain` (scalar, init 1), `k = rms_norm(k)` (925–927). From the
  gpt.py comment: "Unnormed, Adam grew q/k fast in the first steps; in some seeds the pointer scores reached std ~75,
  the pointer softmax saturated on wrong sources (p_copy underflowed to 0, pointer gradients vanished) and the copy
  gate then collapsed."
- **Scores.** `s_ij = q_i·k_j / √128` for allowed j. Sink score `s0_i = q_i·k_sink / √128`, with `k_sink` [128] a
  learned key that is not normed (cplm_copy.py 178, 386).
- **Mask** (`copy_sink_probs` docstring 151–159): "Query i attends to strictly-past positions j of its own document
  plus a learned sink. Queries in block b of L tokens see key blocks b-1 and b". Training L = `COPY_BLOCK = 2048`
  (gpt.py 121, "one to two blocks"). Validation uses the 8192-token band. The fused kernel's lower bound is
  `max(doc_start, (m0//L)·L − L, m0 − LB)` (209–231).
- **Probabilities.**

```
Z_i = Σ_{j valid} exp(s_ij) + exp(s0_i)
a_sink_i = exp(s0_i)/Z_i
p_copy_i = Σ_{j valid} exp(s_ij)·[x_j == y_i] / Z_i      # x_j = the input token AT position j; y_i = target of i
```

  Docstring: "Returns p_copy [N] = sum_j attn[i, j] * [input_seq[j] == target_seq[i]] and a_sink [N]." Record README:
  "`p_copy(y)` is the attention mass on previous positions holding token `y`, so the pointer only copies tokens
  already seen (causal)."
- **Pointer backward** (`CopySinkFused.backward`, 345–362), from `gP = d loss/d p_copy` and `gA = d loss/d a_sink`:
  - `drow = gP·P + gA·A` (d loss / d log-normalizer)
  - `ds0 = A·(gA − drow)`
  - `ds_ij = a_ij·(gP_i·[x_j==y_i] − drow_i)`
  - Then dq and dk by flash-style tiles (dq kernel 250–281, dk kernel 284–318).

### 4.3 Loss gradient inside the fused CE kernel (cplm_cross_entropy.py 56–106)

The kernel patch computes per-row scalars, with `pl = p_full(y)`, `al = λ·α` (λ = `copy_gate_lambda`, 1 by default),
`r = 1/max(1−al, 1e−6)`, `pmix = pl(1 + al·a_sink·r) + al·p_copy`, `inv = 1/(pmix + 1e−9)`:

```
g_t   = −pl(1 + al·a_sink·r)·inv            # d nll / d z_target
g_c   = −al(pl·a_sink·r² + p_copy)·inv      # d nll / d z_copy
g_lse = −(g_t + g_c)                        # softmax coefficient replacing 1 for the k = 0 term
dlogit_v = w0·(g_lse·softmax(z)_v + g_t·[v==y] + g_c·[v==c])   (then times the softcap derivative)
d nll/d p_copy = −al·inv;    d nll/d a_sink = −pl·al·r·inv
```

The copy branch does not read the logits, so it runs first and its probabilities are passed in. The kernel returns
`d_pc` and `d_as` for the pointer. Under sampled softmax, `<copy>` "is forced into C" (the candidate set)
(`SampledCPLMCrossEntropy`). The auxiliary terms (MTP k ≥ 1, prefix) stay plain CE over all columns, including
`<copy>`, unless `CPLM_AUX_NOCOPY=1`. That flag's comment warns: "Otherwise they push its logit down on every token
and, early on (large MTP / prefix weights), collapse the copy gate in some seeds."

### 4.4 Initialization and optimizer (shipped)

- `copy_qk_bank ~ U(±√3·d^−0.5)` (std d^−0.5). `copy_k_sink ~ N(0,1)·128^−0.5`. `copy_qk_gain = 1` (gpt.py 238–265).
  Parameters: 2×128×768 + 128 + 1 = 196,737.
- Adam (not the Muon-class optimizer), lr 0.008, betas (0.9, 0.99), eps 1e-10. Weight decay 0.005 × `wd_mul`:
  `wd_mul` is 0.0 for the sink and the gain, and unset for the bank, which I take to mean 1 **(unverified)**
  (training.py 83–99, 136–140). The schedule is shared with the rest.
- No gate warmup (`CPLM_WARMUP=0`), no sink warmup, no pointer auxiliary loss. Those flags exist because some seeds
  collapsed during development.

### 4.5 Evaluation and inference

- Validation (gpt.py 979–1011):
  - Full-softmax softcapped logits, with the canonical mask applied to everything except `<copy>`
    (`dropped[:, COPY_TOKEN_ID] = False`, 990).
  - `alpha = λ·exp(z_c − lse)`; `p_t = p_lm/(1−α).clamp_min(1e−6)`; `p = p_t(1 − α(1 − a_sink)) + α·p_copy`;
    `nll = −log(p + 1e−9)`.
  - The pointer band is 8192.
  - "Pointer mass on canonically masked tokens is dropped, which can only raise the loss."
- **Generation** (not in the PR; ours): cache each position's normed pointer key (128-d) and token. Per step:
  - compute q_t and the scores over the band plus the sink;
  - scatter-add the attention mass by token id into a vocab-size vector;
  - sample from `p_t(1−α(1−a_sink)) + α·p_copy`.
  Temperature and top-p must act on the mixed probabilities, not on the logits.
- Every likelihood scorer (our CORE scorer, the BPB numbers) must score with the mixture, or the trained model is
  evaluated as a different, unnormalized model.

### 4.6 Results and related PRs

- #379, same node, interleaved: CPLM 1050 steps, 36.009 ± 0.039 s, val 3.2769 ± 0.0016 (n=8); record 92, 1194 steps,
  40.575 ± 0.024 s, val 3.2765 ± 0.0016 (n=13). Measured +1.3% per step on 4×GH200. All configurations disclosed:
  1035 steps 3.2806 (n=3); 1040 steps 3.2794 (n=4).
- #376 (evaluation only): a fitted, bucketed suffix-match copy mixture at the final validation, `P′(x) = (1 − λ_b)·P_model(x)
  + λ_b·[x = c]`. "On identical weights this is worth 0.0031 val loss". "79% of it comes from matches more than 2560
  tokens back", that is, beyond the speedrun's attention windows.
- #378: the longest earlier exact match's next token, embedded as an input feature (zero-init bucket scales), −1.17 s.

### 4.7 Fit to our stack (ours)

- **The `<copy>` slot.** Use one of `<|reserved_0..12|>` (chrysalis/tok.py 33), never a target, as the gate row of
  the head, under our 15·tanh softcap. Our head starts at zero (model.py 1337), so α starts at exactly 1/65536.
- **Fused LM head + loss kernel** (kernels/linear_ce.py):
  - Slot 0 (the hard label) becomes the mixture NLL with the closed-form coefficients above. Inputs: per-row
    `p_copy`, `a_sink` and the copy column. Outputs: `d_pc`, `d_as`.
  - Our KD slots (weight 0.8 in total) and the prefix slot are the auxiliary terms. Normalize them over the real
    vocabulary (the `lse_aux = lse + log(1 − p_copycol)` patch, 140–158), or the gate gets pushed shut on every
    token.
  - The alternative is to score the KD tokens with the mixture too. That needs p_copy for each of the ≤12 KD ids per
    row; the pointer kernel's `tok/tgt` slot loop handles NK ≤ 4 today.
- Our documents fit in 4,096 tokens, so L = 4096 (whole document, causal) is natural. The kernel needs N % L == 0.
  Off during the bag phase (bags have no single input token per position).
- MiLe γ and SimReg act on the LM distribution and the final state. Their interaction with the mixture is untested.

### 4.8 Pitfalls

1. Gate collapse or overshoot depends on the seed and the init. QK norm was the shipped fix; the other knobs (EXT
   gate, gate max, warmup, pointer aux loss) exist because of failed seeds.
2. Auxiliary CE terms that include the `<copy>` column push α down.
3. One group, one ~0.3B-token speedrun, no benchmark numbers.
4. Every scorer and sampler must switch to the mixture.
5. With a 1e−9 floor the NLL is not exactly normalized (≤ 0.00005 nats at |V| = 50k per the README; at 65k,
   log(1 + 6.6e−5)).

---

## 5. LIFT (arXiv 2609.38149, Tirosh, Amos & Geva)

### 5.1 The state, and where it is fed

- §3.1: "s_{i+1} is obtained by truncating the output distribution to its top-k tokens: the k largest logits are
  kept, the rest are set to −∞, and a softmax with temperature τ renormalizes over the kept tokens" (Eq. 4):
  `s_{i+1} = softmax(top_k(o_i)/τ)`.
- In training, o_i is the **teacher's** logits at position i ("Once the states are all available, they are paired
  with their matching tokens, i.e., (x_{i+1}, s*_{i+1})"). So the state built from position i's prediction is fed at
  **position i+1**, beside the token x_{i+1}.
- "At the first position, where no previous output exists, the projected state E^T s_1 is replaced by a learned
  vector."
- Settings: "LIFT uses k=1024, τ=1.5 and λ=1.5 at every scale". "The state input, the teacher’s top-k distribution,
  is quantized to 8 bits." (App. B.2)
- The teachers share the tokenizer (same-size OLMo 2 models trained to 10× Chinchilla; OLMo 2-7B as the larger 1B
  teacher). The teacher runs online in parallel on the same text (§3.2; F.1 charges its forward pass).

### 5.2 Fusion layer (Eq. 5)

"Specifically, s_i is first projected through the token embedding matrix E ∈ ℝ^{|V|×d}, yielding the empirical mean
induced by s_i, and then concatenated with h_i^0."

```
e_i  = E^T s_i                                     # Σ_j s_i(v_j) E[v_j]: a k-row gather-sum
u_i  = [RMSNorm(h_i^0) ; RMSNorm(W_s e_i)]          # W_s: d×d   → [N, 2d]
ĥ_i^0 = h_i^0 + W_d( SiLU(W_g u_i) ⊙ W_u u_i )       # W_g, W_u: 2d×2d; W_d: d×2d
```

- 11d² weights plus the initial-state vector: 6.5M at d = 768. E is the **input** embedding (the 1B model is untied).
- The paper does not say whether gradients flow into E through E^T s. **(unverified)**
- Fusion-layer init is not stated, and the code is unreleased. **(ours:** zero-init W_d so that ĥ^0 = h^0 at step 0,
  matching our zero-init output projections.**)**
- Optimizer: OLMo 2's, for all parameters (App. B.2): AdamW (0.9, 0.95), eps 1e-8, WD 0.1 (not on embeddings), clip
  1.0, z-loss 1e-5. WSD schedule: warmup, then constant, then an inverse-proportional anneal over the last 10% to
  0.1× the peak. Peak LRs 6e-4 / 5e-4 / 4e-4 at 135M / 350M / 1B.

### 5.3 Loss: next token plus top-k state alignment (Eq. 6; App. A.2 Eq. 9)

```
L = Σ_i [ −log p_i(x_{i+1}) + λ · D_k(o*_i ‖ o_i) ]
D_k = τ² [ Σ_{v∈S} P s*_{i+1}(v) log( P s*_{i+1}(v) / p_τ(v) ) + (1 − P) log( (1 − P)/(1 − Q) ) ]
```

S is the k state tokens. `P` and `Q` are the teacher's and the student's full-vocabulary mass on S at temperature τ.
"With the tail, the loss is minimized exactly when the student matches the teacher on S and puts mass 1−P outside
it". The tail needs the teacher's P, which an offline sampled cache does not store.

### 5.4 Prefix state dropout (App. A.1, Eq. 8)

Per sequence, with probability p = 0.5, draw `m ~ U{0..n}`. Positions 1 < i ≤ m get a learned bias **b** ∈ ℝ^d in
place of E^T s*_i; positions i > m get E^T s*_i; position 1 keeps the initial-state vector. "Because m ranges up to
the full length, the model also learns to process an entire sequence without states".

### 5.5 Adaptation phase, the last 10% (§3.2; App. A.3)

Each microbatch draws R ∈ {2, 3} passes with equal probability:

1. Pass 1, no gradient: every position after the first is fed **b**. The logits give states.
2. Pass 2, no gradient, only when R = 3: every position after the first is fed the state pass 1 predicted at the
   preceding position.
3. Final pass, with gradient: prefix dropout as in Eq. 8, and later positions get the previous pass's states.
   Next-token loss only (λ = 0).

"The fed-back states are detached, so no gradient flows between passes, and the no-gradient passes add 1.5 forward
passes per step on average (Table 18). The teacher is not needed in this phase." The adaptation coincides with the LR
anneal.

### 5.6 Scoring and generation

- App. E: "The evaluations of §5 build this cache sequentially, feeding each prompt position the state predicted at
  the preceding one." App. B.4: "LIFT scores every prompt and answer with its own states."
- Prefill alternatives:
  - "W/o states": one parallel pass with **b**.
  - "R refinements": R extra parallel passes, each fed the previous pass's states.
  - "With one refinement pass, LIFT matches sequential prefill to within 0.2 points on MC, Gen. and RC at every
    scale".
  - "Prefilling without states and decoding with them keeps a relative gain of 37–51%".
- Answer tokens are fed with full sequential propagation in every mode. Refinement over the answer tokens themselves
  is unmeasured. The adaptation phase trains exactly that regime (R ∈ {2,3} full-sequence passes).
- Generation: each step's logits give top-1024 at τ = 1.5, then E^T s, then fusion at the next step. Table 18:
  22d² + 2kd FLOPs per generated token, 4.5% of a 2N forward at 1B.

### 5.7 Results (Table 1; OLMo 2 data; 5× Chinchilla tokens; single seed above 135M)

| Scale | Model | Tokens | PPL | Arith. BPB | MC % | Gen. % | RC BPB |
|---|---|---|---|---|---|---|---|
| 135M | LIFT | 13.4B | 30.65 | 2.29 | 39.4 | 15.5 | 1.078 |
| | LIFT w/o states | 13.4B | 32.44 | 2.42 | 38.7 | 12.0 | 1.105 |
| | Transformer, token-match | 13.4B | 32.43 | 2.46 | 38.1 | 13.6 | 1.110 |
| | Transformer, compute-match | 19.3B | 31.04 | 2.50 | 39.5 | 14.1 | 1.080 |
| | Distillation | 13.4B | 31.77 | 2.36 | 39.1 | 12.6 | 1.089 |
| 350M | LIFT | 34.9B | 23.82 | 2.12 | 45.0 | 23.2 | 0.921 |
| | LIFT w/o states | 34.9B | 24.96 | 2.21 | 44.2 | 21.0 | 0.945 |
| | Transformer, token-match | 34.9B | 25.15 | 2.46 | 43.2 | 21.0 | 0.956 |
| | Transformer, compute-match | 49.9B | 24.32 | 2.33 | 44.1 | 22.0 | 0.942 |
| | Distillation | 34.9B | 24.52 | 2.23 | 44.5 | 22.1 | 0.932 |
| 1B | LIFT | 107.4B | 18.81 | 1.99 | 52.5 | 35.0 | 0.772 |
| | LIFT w/o states | 107.4B | 19.62 | 2.05 | 51.2 | 32.9 | 0.791 |
| | Transformer, token-match | 107.4B | 19.79 | 2.03 | 50.5 | 32.9 | 0.808 |
| | Transformer, compute-match | 152.4B | 19.17 | 2.07 | 51.6 | 34.8 | 0.792 |
| | Distillation | 107.4B | 19.40 | 1.95 | 52.0 | 34.8 | 0.781 |

Ablations at 135M unless stated:

- D.1: with the teacher as input only (λ = 0), LIFT trails the compute-matched Transformer (31.23 vs 31.04). "The
  alignment term is thus what carries the teacher-forced channel over to inference". With no teacher, it ties
  ("the teacher thus accounts for 98% of LIFT’s gain over the compute-matched Transformer").
- D.2, channel width: "k=1 keeps 13% of LIFT’s gain, k=16 keeps 56% and k=128 keeps 86%" (against token-matched);
  only k ≥ 128 beats compute-matched.
- D.3: "The gain is built by the teacher-forced trunk, not by the adaptation phase." Without adaptation, the 1B model
  keeps 73% of the gain.

### 5.8 Fit to our stack (ours)

- **The state from our KD cache.** Per position, ≤12 sampled teacher ids with counts (`kd_ids`, `kd_cnt` in
  chrysalis/data.py), mapped onto our tokens. The state for position i+1 is `counts/total` over those ids, a channel
  about k ≈ 12 wide: D.2 puts that at about half of LIFT's gain. The tail term needs the teacher's P on S, which we
  don't store; our existing KD term would stand in for the alignment term.
- **Document boundaries.** Each document start gets the learned initial vector. Never carry a state across a
  document boundary in the packed stream (LIFT trained on OLMo 2 sequences; it does not discuss this).
- Off during the bag phase.
- Untested with GDN layers, MoE or AttnRes.
- **Integration.** The scorer (prefix-shared packs), `serve.py` and the Metal decode kernels need sequential state
  propagation or refinement passes. The lightest faithful CORE scoring is two refinement passes over each scored
  sequence: 3 forward passes, matching the adaptation regime. **(unverified for answer scoring)**

### 5.9 Pitfalls

1. The alignment term is required (without it the gain disappears, D.1).
2. Narrow channels lose most of the gain (D.2).
3. Prefix dropout p = 0.5 is what makes "w/o states" prefill work.
4. The state at i+1 comes from the logits at i.
5. Adaptation passes are no-grad and detached; the teacher is idle then.
6. 8-bit state quantization in the cache.
7. One group, published six days ago, code unreleased, dense OLMo 2 only.

---

## 6. Memory Grafting (arXiv 2605.20948)

### 6.1 Recipient module (§3.1–3.2, Eqs. 1–14; Algorithm 1; App. A.4)

The module is Engram (DeepSeek 2601.07372) whose key/value source is switched per position by an exact-hit mask:

```
(j_t, m_t) = ExactLookup(x_{≤t}, M)              # longest suffix 2-, 3- or 4-gram ending at x_t that is in the table
e_mem,t    = W_mem[j_t]  (frozen donor state, D_mem dims)            if m_t = 1
e_hash,t   = Concat(MultiHeadEmbedding(NgramHashMapping(x_{≤t})))     # trainable hashed Engram, 2/3-grams, 8 heads
K_t = m_t·W_k^mem e_mem,t + (1−m_t)·W_k^eng e_hash,t                 # per residual branch c (Eqs. 10–12)
V_t = m_t·W_v^mem e_mem,t + (1−m_t)·W_v^eng e_hash,t
α_t = σ( ⟨RMSNorm_k(K_t), RMSNorm_q(H_t)⟩ / √D )                     (Eq. 13)
U = α ⊙ V;   ΔH = U + ShortConv(U);   H̃ = H + ΔH                    (Eq. 14)
```

- "we keep the longest matched n-gram, e.g., a 4-gram match overrides a 3-gram match" (§3.2).
- "Memory-hit positions use the frozen grafted memory, whereas memory-miss positions use the trainable Engram
  fallback." The selection is hard (a mask). The fallback table gets gradient only at misses.
- K uses branch-specific projections W_k^{·,c}; V is shared across branches. For our single residual stream, C = 1.
- The ablation (§4.3.3, Fig. 5) ranks four mechanisms: attention over all matches; plus a gate; longest match through
  the gate; that plus the Engram fallback. The last is best.

### 6.2 Placement and donor layers

- Two recipient layers, each fed by its own donor layer (App. C.2: "a residual update at two layers").
  - App. A Table 4 (2.8B, 24 layers, d = 1024): Engram layers [1, 12]; grafting recipient layers [1, 12].
  - Table 3 (0.92B, 12 layers, d = 768, our geometry): Engram layers [1, 6]; grafting recipient layers listed as
    [1, 12]. **Inconsistent:** the fallback must sit at the grafted layers, and a 12-layer model has no layer 12 if
    0-indexed. It is probably [1, 6]. **(unverified)**
- Donor layers (§4.1): "approximately corresponding to 10% and 60% of the model depth". Qwen3.5-35B-A3B layers 8 and
  24; DeepSeek-V2-Lite 4 and 18; GLM-4.7-Flash 4 and 28.
- Single-layer variant (App. B.5, Table 5): "Only the first layer was grafted by the layer 6 of Qwen3.5-35B-A3B".
- Source-layer sweep (§4.3.1): an intermediate donor layer, "especially around Layer 6", helps most; deeper donor
  layers can raise the loss.
- The donor matters (Table 2): Qwen3.5-35B-A3B 46.98 > DeepSeek-V2-Lite 46.42 > GLM-4.7-Flash 45.83. B.1: GLM's
  memory is anisotropic (low effective rank, one dominant direction).
- For our Qwen3-4B-Base donor (ROADMAP §1), take ≈10% and ≈60% of its depth, after checking its config's layer count.
  **(ours)**

### 6.3 The frozen tables (§4.1; App. A.2)

- Keys: the top 1M most frequent n-grams per order (2, 3, 4), 3M entries per grafted layer, stored as recipient-side
  token-id tuples with an exact map from key to row.
- Values: the donor's hidden state at the last non-padding token of the n-gram's **surface text**, tokenized with the
  donor's own tokenizer. Tokenizer mismatch is therefore harmless: online lookup uses only recipient keys (App. A.2,
  Eq. 18).
- Storage: bf16, D_mem = 2048 (Qwen3.5-35B-A3B), about 12 GB per layer and 24 GB in total, "packed into frozen
  nn.Embedding tables" and offloaded (Fig. 4: about 12B frozen parameters offloaded).
- Building the 3M-entry memory took about 3 A100 GPU-hours.
- Capacity (§4.3.4): loss falls from 30k to 300k to 3M entries; the hit rate is still rising (B.4).

### 6.4 Training details

- App. A Tables 3–4: AdamW, base LR 5e-4, cosine with warmup, WD 0.1 (Engram tables also AdamW, WD 0.1), 50,000
  steps, sequence 2048, LLaMA-3 tokenizer (128,256). 0.92B: 50B Nemotron-CC tokens; 2.8B: 100B.
- Parameters are held equal by removing experts (Engram 48 → grafting 46 routed experts at 0.92B).
- **Not stated:** the projections' init and LR, any LR multiplier, and the gate/conv init. No code is released.
  **(ours:** zero-init W_v^mem and keep our Engram's zero-init conv, so the graft starts as a no-op, as our `Engram.wv`
  does (model.py 954–956). W_k^mem and W_v^mem are D_mem × d matrices: Muon by shape, plain AdamW to match the paper.**)**
- Efficiency (§4.3.5): 0.92× training throughput and 0.95× inference throughput, at 0.97× inference memory.

### 6.5 Results

- 2.8B / 0.55B active, 100B tokens (Table 1): average 51.95 (MoE), 52.43 (Engram), 53.86 (grafting). LAMBADA 42.98 →
  48.19; BoolQ 57.92 → 62.54.
- 0.92B / 0.29B active, 50B tokens (Table 2): 45.62 / 45.03 / 46.98 (Qwen donor).
- One grafted layer (Table 5): 45.37 / 44.54 / 46.58.
- BoolQ swings by ~9 points between baselines, so read the averages without BoolQ as well.

### 6.6 Fit to our code (ours)

- **Loader.** `chrysalis/data.py` already does the lookup (`graft_rows`, 286–296, longest-first with 64-bit n-gram
  hashes, never across a document start) and gathers donor states `[N, layers, dim]` (215–219).
- **A mismatch to fix before wiring the model.** `Seq.graft`'s docstring (model.py 163) says "each position's matched
  n-gram row (chrysalis/data.graft_rows), -1 none", but the loader passes the gathered **states**, with zeros at
  misses (train.py 352). The model needs an explicit hit mask: zeros are not a safe miss signal once the table is
  PCA-centred.
- **Model.** Extend `Engram` at each grafted block. Add `wk_mem`, `wv_mem` ([D_mem → d]), select K and V by the mask
  before the existing gate and conv, and add a second Engram block for the second grafted layer. Today
  `engram_layers=(1,)`; the paper puts the fallback at both grafted layers.
- Off in the bag phase (the loader already skips it).
- Decoding must look up the 2/3/4-gram suffix on the host per token and fetch the state row: the table must be
  reachable from `serve.py` on the Mac.

### 6.7 Pitfalls

1. Hit-token bias without the fallback (§4.3.3).
2. Donor-layer depth: deeper is worse for a small recipient (§4.3.1).
3. Donor geometry: anisotropic donors help less (B.1).
4. PCA to 512 dims (locked table) is ours and untested.
5. The fallback Engram learns only from misses.
6. The 0.92B layer table is inconsistent.
7. No code, one group, no replication.
