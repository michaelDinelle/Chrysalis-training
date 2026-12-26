#pragma once
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <stddef.h>

// All arrays contiguous, row-major on device. Each row has one hidden vector.
struct Head {
    int n, d, v, k, s;        // k columns (k=v exact); s targets per row in {1,2,4,8}
    const __nv_bfloat16 *h, *w; // [n,d], [v,d]
    const int *y;             // [n,s], -1 for ignored
    const float *weight;      // [n,s] optional, otherwise uniform over valid slots
    const int *candidates;    // [k] unique vocabulary IDs including all valid y; null iff k=v
    const float *gate;        // [n] raw logits, optional (null disables memory)
    const float *memory;      // [n,s] normalized target probabilities
    const int *mem_ids;       // [n,r] unique, -1 padded. First -1 disables row.
    const float *mem_probs;   // [n,r] normalized masses, required only for mixed top1
    int r;                    // memory slots per row, e.g. 8
    float scale;              // d(sum(loss)) multiplier. Typically 1/global_batch.
    float *loss;              // [n] per-row NLL in nats, zero for masked rows
    float *logp;              // [n,s] optional exact target logp for eval; ignored slots 0
    int *top1;                // [n] optional exact argmax for eval (smallest ID on ties)
    __nv_bfloat16 *dh;        // [n,d] overwrite, null for evaluation
    float *dw;                // [v,d] additive, clear once per optimizer step
    float *dgate;             // [n] overwrite, required for training with memory
};
// cuBLAS handle already bound to stream, host pointer mode. Workspace cudaMalloc-aligned.
// Evaluation requires k=v. Sampled training requires no logp/top1 and every target in k.
// For a reusable allocation spanning variable k, reserve the larger of
// head_bytes(n,d,v,v) and head_bytes(n,d,v,v-8) since sampling packs weights.
// Calls enqueue only. Nonzero return is a caller, cuBLAS or CUDA launch error.
extern "C" size_t head_bytes(int n, int d, int v, int k);
extern "C" int head(cublasHandle_t handle, cudaStream_t stream, const Head& p, void* workspace);
