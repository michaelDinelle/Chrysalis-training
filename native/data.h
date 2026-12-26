#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

// Per-rank view of 128 global rows/update. Each row spans 2,048 model positions.
// World must be a power of two <=16. rows divides 128/world. No host tensor API.
void *v3_data_open(const char *train_dir, int rank, int world, int rows);
void v3_data_close(void *data);
const char *v3_data_error(void *data);

// phase: 0 bag, 1 tokens, 2 decay with metadata, 3 decay without metadata.
// window: -1 for the 11-step ramp, 0 for full, otherwise an explicit limit.
// weighting: 0 uniform or 1 harmonic. Starts the next update's host prefetch.
int v3_data_begin(void *data, int step, int phase, int window, int weighting, int slices=1);
int v3_data_stride(void *data);   // S = V3_BAG (1/2/4/8, default 8) in phase 0, 1 elsewhere

// N = rows*2048. CUDA outputs x,y: int32[N*S], pos: int32[N], cu: int32[N+1],
// optional weights: float[N*S]. Returns padded sequence count; cu[nseq] == N.
// Use the same stream for all operations on a microbatch, including optional reads.
int v3_data_next(void *data, int *x, int *y, int *pos, int *cu, float *weights, void *stream);
int v3_data_maxlen(void *data);  // most recent microbatch, rounded up to power of 2
int v3_data_candidates(void *data, int *ids, int count, void *stream); // optional, CUDA ids[65536], returns K, pass null head IDs if K=65536

// Call at optimizer-step boundaries. Global state restores across supported world sizes.
int v3_data_save(void *data, const char *path);
int v3_data_load(void *data, const char *path);
#ifdef __cplusplus
}
#endif
extern "C" int v3_data_step(void* d);
extern "C" void v3_tag_dropout(void* d,double p);
