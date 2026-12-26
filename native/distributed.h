#pragma once
#include <cuda_runtime_api.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* One process and one caller per GPU. Nonzero status is fatal on every rank. */
int dist_init(void);
int dist_rank(void);
int dist_local(void);
int dist_world(void);

/* Collective order/size must match on all ranks. Buffers are on the device.
 * Average equal-sized rank means exactly once before clipping or optimizer state. */
int dist_average(float *grad, size_t elements, cudaStream_t stream);
int dist_average_bf16(void *bf16, size_t elements, cudaStream_t stream);
int dist_sum(float *values, size_t elements, cudaStream_t stream);
int dist_broadcast(void *buffer, size_t bytes, cudaStream_t stream);
int dist_allgather(const void *src, void *out, size_t local_bytes, cudaStream_t stream);

/* Outside captures: finish the update with dist_sync, then broadcast elapsed ns
 * or a phase decision. UINT64_MAX is a failed clock; no rank continues on error. */
int dist_sync(cudaStream_t stream);
int dist_barrier(void);
uint64_t dist_clock(uint64_t elapsed_ns);
int dist_control(double *progress, int *phase, int *stop);
int dist_abort(void);
int dist_close(void);
#ifdef __cplusplus
}
#endif
