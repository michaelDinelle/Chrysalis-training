#pragma once
// Fast conversion: nvcc -std=c++17 -O3 -gencode arch=compute_120a,code=sm_120a -c fp4.cu; link -lcublasLt.
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#include <stddef.h>

// Single-stream, graph-capturable forward Y[N,M] = X[N,K] W[M,K]^T.
// All inputs and outputs are contiguous row-major BF16, finite and 16B aligned.
// N,M multiples of 128; K multiple of 64. SM120, CUDA 13 cuBLASLt required.
// Positive gains set tensor scales explicitly (e.g. 32 for normalized inputs,
// 256 for weights). Gains=0,0 performs exact per-tensor absmax scans on GPU.
// Repack W once after initialization and after every parameter update.
// All int calls return zero on success. No silent fallback to BF16.
#ifdef __cplusplus
extern "C" {
#endif
typedef struct Fp4Plan Fp4Plan;
Fp4Plan *fp4_create(int n, int m, int k, float x_gain, float w_gain);
void fp4_destroy(Fp4Plan *plan);
int fp4_prepare(Fp4Plan *plan, const __nv_bfloat16 *w, cudaStream_t s);
int fp4_forward(Fp4Plan *plan, const __nv_bfloat16 *x, __nv_bfloat16 *y, cudaStream_t s);
size_t fp4_bytes(const Fp4Plan *plan);
const char *fp4_error(void);
#ifdef __cplusplus
}
#endif
