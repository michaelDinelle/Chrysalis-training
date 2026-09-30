# RTX 5090 (sm_120) kernel tooling, and the case for and against hand-written CUDA

This deep read was done on 2026-09-29.

**Bottom line:** hand-writing the whole 5090 training stack gains about 0–10% on the operations that dominate the step.
- The GEMM and attention libraries already reach 90–100% of the card's power-limited ceiling.
- It also costs portability. sm_120, sm_90 and sm_10x each use a different, incompatible tensor-core instruction set. Every hand-tuned 5090 GEMM or attention kernel would have to be rewritten for H100, and again for B200/B300.
- Use libraries plus torch.compile plus CUDA graphs, and hand-write only fused, memory-bound "glue" kernels, in Triton.

## (a) Hardware

| | sm_120 (RTX 5090) | sm_90 (H100 SXM) | sm_100/103 (B200/B300) |
|---|---|---|---|
| Tensor-core instructions | Warp-synchronous `mma.sync`: BF16 m16n8k16; FP8 m16n8k32 `kind::f8f6f4`; block-scaled `kind::mxf8f6f4` (k32) and `mxf4nvf4` (k64). These kinds exist only on sm_12x | `wgmma` (sm_90a only) | `tcgen05.mma`: async, issued by one thread. The sm_10x family includes Rubin (sm_107) |
| TMEM / 2-CTA MMA | no / no | no / no | 256 KB/SM / yes |
| TMA / TMA multicast | yes / no (CUTLASS fixes the cluster shape at 1×1×1) | yes / yes | yes / yes |
| Clusters, distributed shared memory | yes, per the CUDA guide (Liger's code uses ≤8); sources disagree | yes | yes (≤16) |
| Max shared memory per block | 99 KB | 227 KB | 227 KB |
| Dense BF16, FP32 accumulate (TFLOPS) | 209.5 spec; **cuBLAS 233–240 measured** | 989 | 2,250 |
| Dense FP8 (TFLOPS) | 419 spec (FP32 accumulate); ~700–740 measured | 1,979 | 4,500 |
| Dense FP4 (TFLOPS) | 1,676 spec; ~1,420 NVFP4 measured | – | 9,000 / 13,500 |

- **Why FP8 is about 3× BF16 on the 5090:**
  - GeForce runs plain `mma.sync` with FP32 accumulation at half rate, but the block-scaled MXFP8 instruction is not halved.
  - cuBLASLt issues that instruction with all scales set to 1, so FP8 GEMMs run about 3× BF16 on a 5090, versus about 2× on H100.
  - This comes from one repo; the only corroboration is a 3.2× MXFP8/BF16 result on an RTX 5060 Ti.
- **Do sm_120-tuned kernels port? Not in performance.**
  - Plain `mma.sync` code does run on sm_90/sm_100, but leaves most of the hardware idle: FA2, which uses it, reaches 35% utilization on H100 versus 75% for FA3.
  - The block-scaled `mma.sync` doesn't exist on sm_100.
  - PTX compiled for an "f" (family) target runs only within that family.
  - Tile sizes chosen for 99 KB of shared memory are wrong for 227 KB.

## (b) sm_120 tooling (Sept 2026)

PyTorch is at 2.14.0 (2026-09-02), and cu130 wheels have been the default since 2.12. sm_120 needs CUDA 12.8 or newer. The latest toolkit is CUDA 13.4 Update 1, which adds Rubin (compute capability 10.7).

| Tool | sm_120 support |
|---|---|
| cuBLAS / cuBLASLt | BF16 and FP8 yes. MXFP8/NVFP4 yes, but only in the TN layout (the same restriction as H100; only sm_10x relaxes it), so training keeps two quantized copies of each tensor |
| CUTLASS C++ 4.8 | Dense, blockwise, block-scaled and grouped GEMM; cluster fixed at 1×1×1 |
| CuTe DSL | Yes: GeForce GEMM examples, with FP8/MX MMA building blocks fixed in 4.5.x. The SM120 FlashAttention PR #3030 is still open |
| cuTile | Yes (compute capability 8.x/10.x/11.x/12.x). **Hopper is not supported yet** |
| Triton 3.8 / Gluon | Yes: `mma.sync` + TMA, with native FP8/MXFP8/FP4 scaled dot. Gluon's tcgen05/TMEM APIs don't apply |
| TileLang 0.1.15 | Yes (SM70–SM120) |
| ThunderKittens 2.0 | No (targets H100/B200/Rubin) |
| torch.compile | Yes, but some default configs are keyed only on GPU generation and can exceed 99 KB of shared memory. FlexAttention backward with head_dim > 128 fails (issue #198224, open) |
| FlashAttention 2 / 3 | FA2 yes; FA3 no (it uses `wgmma`) |
| FA4 (`flash_attn.cute`) | Forward and backward since March 2026, but these are SM80-style `mma.sync` kernels, not the Blackwell datacenter design; no split-KV |
| cuDNN SDPA | Yes; the fastest measured forward pass (97% of theoretical peak) |
| Transformer Engine 2.19 | FP8, MXFP8 and NVFP4; stochastic rounding and the Hadamard transform on SM120 were added in 2.19. Fused attention on SM120 since 2.14 |
| torchao 0.18 | float8 tensorwise/rowwise yes; the MXFP8 prototype is bound by the TN-only cuBLAS limit |
| Liger 0.8.3 / QuACK / fla 0.5.2 | Liger (Triton) and QuACK (CuTe) explicitly handle RTX 50. fla is Triton and describes itself as "platform-agnostic" (see issue #913 in 03) |

## (c) Hand-written vs library/compiled kernels: evidence

- **Puro-2B** ([arXiv 2608.27370](https://arxiv.org/abs/2608.27370), Aug 2026):
  - A 1.5B model trained on RTX 5090 nodes with stock Megatron-Core 0.16 and Transformer Engine blockwise FP8 (which runs on the MXFP8 path).
  - It sustained **238 TFLOP/s per GPU**, about 73% MFU against a blended 327 TFLOPS peak.
  - FP8 gave 1.36× the throughput of BF16. No custom kernels are reported.
- **modded-nanogpt** (record of 2026-09-28, 8×H100):
  - The stack is `torch.compile(fullgraph)`, 13 Triton kernel files, cuBLASLt FP8 via `torch._scaled_mm`, a prebuilt FA3, and CUDA graphs. **There is no CUDA C++ at all.**
  - Individual Triton fusions each saved 0.5–3.4% of run time.
  - In the record's ablation of its 34 s improvement, CUDA-graph capture accounts for about 3.8 s and full-stack FP8 for about 5 s.
- **llm.c and its successors:**
  - llm.c is C/CUDA, but its GEMMs go through cuBLAS and its attention through cuDNN.
  - It trained a 1.6B model at about 47% MFU on H100, about 19% faster than its 2024 PyTorch reference. Its last commit was May 2025.
  - The 2026 project llm.mojo also uses cuBLAS/cuDNN for GEMMs, and aims only for llm.c parity.
  - Karpathy's newer nanochat uses torch.compile, FA3 or SDPA, and `_scaled_mm`.
- **Hand-written 5090 kernel projects:**
  - A from-scratch sm_120 GEMM reached 100–111% of cuBLAS for BF16 and 94–100% of cuBLASLt for FP8.
  - Its attention was 1.13–1.34× faster than FA2 (forward and backward).
  - A separate forward-only test measured cuDNN at 97%, FA2 at 91%, PyTorch SDPA's flash backend at 89%, and a hand-written kernel at 94% of theoretical peak.

## (d) Recommendation

### Where the time goes (the reader's estimate)

- GEMMs are about 87–93% of FLOPs at 124M–1.5B. The output projection (lm_head) alone is about 29% at 124M with a 50k vocabulary; attention is 7–13%.
- Unfused norms, activations and cross-entropy take roughly 10–20% of BF16 step time at d≈768, and less at d≈2048.
- Launch overhead matters for models of 300M and below.
- FP8 makes GEMMs about 3× faster, which moves the bottleneck to memory-bound glue and the quantize/transpose kernels.

### Use libraries for

- **GEMMs:** cuBLASLt, through `torch.mm`, `torch._scaled_mm` or Transformer Engine.
- **Attention:** behind one call site. cuDNN SDPA or FA2/FA4-sm120 on the 5090; FA3 on H100; FA4 or cuDNN on B200/B300.
- **Everything else:** `torch.compile(fullgraph=True)`, CUDA graphs, and a compiled optimizer.

### Hand-write only where a profiler points (Triton first)

- A fused linear + cross-entropy kernel, or take Liger's or QuACK's.
- Fused RMSNorm / QK-norm / RoPE with an FP8 quantize-and-transpose epilogue.
- amax/scale fusion.
- The optimizer's tail kernels, for small models.

Expect 1–3% from each.

### Stay portable

- One ops interface, with the backend chosen per architecture by compute capability.
- Triton kernels with per-architecture configs sized for 99 KB vs 227 KB of shared memory.
- Any CuTe DSL or CUDA kernel built separately for sm_120f, sm_90a and sm_100f. The sm_100f build also covers B300 and Rubin.
- An FP8 recipe that exists on every target (tensorwise/rowwise, or Transformer Engine blockwise), with MXFP8/NVFP4 as a Blackwell-only switch.
- PyTorch reference implementations, and numerical tests on each architecture.

**"Zero overhead" can't be reached by hand-writing.** A realistic target on the 5090 is 60–75% MFU with stock libraries.

## Unverified or weakly supported

- The measured 5090 GEMM/attention numbers, and the finding that the block-scaled instruction avoids the FP32-accumulate halving, come from one new repo (Sept 2026).
- ThunderKittens' and fla's sm_120 status is inferred from the absence of any mention.
- Sources disagree on sm_120 cluster support; a community wiki says clusters are limited to size 1.
- cuTile's Hopper support is only "coming", per its README.
- The time-split figures are back-of-envelope estimates.

## Sources

### Hardware and ISA

- https://github.com/NVIDIA/cutlass/pull/3030
- https://github.com/NVIDIA/cutlass/issues/3044
- https://huggingface.co/SecondNatureComputing/flash-attn-4-sm120
- https://github.com/yiliu30/FastVideo/issues/1
- https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html
- https://research.colfax-intl.com/cutlass-tutorial-nvfp4-blockscaled-gemm-on-nvidia-rtx-pro-blackwell-gpus-sm12x/
- https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf
- https://docs.nvidia.com/cuda/parallel-thread-execution/index.html
- https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html
- https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html
- https://forums.developer.nvidia.com/t/rtx-5090-peak-bf16-tensor-tflops/350543

### Tooling

- https://github.com/NVIDIA/cutlass/blob/main/CHANGELOG.md
- https://github.com/pytorch/pytorch/releases/tag/v2.14.0
- https://github.com/triton-lang/triton/releases
- https://github.com/NVIDIA/TransformerEngine/releases
- https://github.com/Dao-AILab/flash-attention
- https://github.com/tile-ai/tilelang
- https://github.com/HazyResearch/ThunderKittens
- https://github.com/NVIDIA/cutile-python
- https://github.com/pytorch/pytorch/issues/198224
- https://github.com/pytorch/ao
- https://github.com/Dao-AILab/quack
- https://github.com/linkedin/Liger-Kernel
- https://github.com/fla-org/flash-linear-attention

### Codebases and evidence

- https://github.com/KellerJordan/modded-nanogpt
- https://github.com/karpathy/llm.c
- https://github.com/karpathy/llm.c/discussions/677
- https://github.com/ulmentflam/llm.mojo
- https://github.com/karpathy/nanochat
- https://arxiv.org/abs/2608.27370 (Puro-2B)
- https://github.com/aidxhxr/5090-blackwell-kernels
- https://gau-nernst.github.io/fa-5090/
