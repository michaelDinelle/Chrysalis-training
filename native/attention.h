#pragma once
#include <cuda_runtime_api.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct Attention Attention;
// All inputs and outputs are device pointers on stream. Use one plan per stream
// and shape bucket; reuse sequentially across layers. cu[nseq+1] is INT32 in
// tokens, with unused entries equal to n. Each actual length is <= max_seq.
// Q,O,dO,dQ: [n,h,d]. K,V,dK,dV: [n,hkv,d]. All BF16 except FP32 LSE [n,h].
// All handles for one stream share the largest mapped workspace (2 GiB limit).
// Create plans outside capture. Keep handles alive through graph replay and synchronize
// that stream before destroying the last handle that owns its workspace.
Attention* attention_create(int n, int nseq, int max_seq, int h, int hkv, int d,
                            float scale, cudaStream_t stream);
size_t attention_memory(const Attention* p);
int attention_fwd(Attention* p, const int* cu, const void* q, const void* k,
                  const void* v, void* out, float* lse);
int attention_bwd(Attention* p, const int* cu, const void* q, const void* k,
                  const void* v, const void* out, const float* lse, const void* dout,
                  void* dq, void* dk, void* dv);
void attention_destroy(Attention* p);
#ifdef __cplusplus
}
#endif
