#pragma once
#include <stddef.h>
#include <stdint.h>
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#include "optimizer.h"

// Two disjoint signed, 128-channel lookups over the latest visible bigram and
// trigram. Only an input prefix is consulted. Zero initialization. No targets.
struct Lex;
struct LexConfig {
    int bits;              // log2 total rows, half each for bigrams and trigrams
    float gain, lr, wd;    // trigram gain = bigram gain / 2
};

Lex* lex_create(LexConfig cfg,int d,int global,int max_micro,bool train,cudaStream_t s,bool context=false);
void lex_destroy(Lex* l);
size_t lex_parameters(const Lex* l);
size_t lex_bytes(const Lex* l);
int lex_add(Lex* l,const int* x,const int* pos,int n,int stride,__nv_bfloat16* hidden);
// Called after backward outside the graph. Offset counts positions within this
// rank's local update. Capture only lex_add and lex_step; lex_record takes a host offset.
int lex_record(Lex* l,const __nv_bfloat16* dy,int offset,int n,int slices=1);
int lex_step(Lex* l,const V3OptStep* device_clock,const float* dense_norm,float clip,int slices=1);
int lex_save(Lex* l,const char* path,bool final,uint64_t steps);
int lex_load(Lex* l,const char* path,uint64_t steps,bool final_only=false);
// A token-indexed slot table reuses the same reduction and checkpoint path.
// cfg.bits is 16 + log2(slots), width=128, context=true.
int sense_read(Lex*,const int* x,const __nv_bfloat16* scores,int n,int stride,__nv_bfloat16* value);
int sense_backward(Lex*,const __nv_bfloat16* grad,int n,__nv_bfloat16* grad_scores);

int lex_snapshot(Lex* dst,const Lex* src);
