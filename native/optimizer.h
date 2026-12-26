#pragma once
#include <cuda_runtime_api.h>
#include <cuda_bf16.h>
#include <stddef.h>

// The caller owns the stream, master and model copies, reduced gradients and clock.
// Register distinct tensors in a stable order. Row-major [rows,cols], no strides.
struct V3Opt;
enum { V3_MUON, V3_ADAM, V3_HEAD, V3_EMBED, V3_SCALAR };
enum { V3_NORMUON, V3_ANVIL, V3_ADAM_ONLY };
struct V3OptStep {
    float lr_mult, progress, grad_scale;  // Progress in [0,1], grad_scale before clipping
    int step;                             // 1-based optimizer tick, one clock per handle
    int slices=1;                         // dense ticks per outer batch (1 during warm-up)
};

constexpr int INNER_COLD=11;
constexpr int groups_at(int step,int inner) { return step<INNER_COLD?1:inner; }
constexpr long long dense_before(int step,int inner) {
    return step<=INNER_COLD?step:INNER_COLD+1LL*(step-INNER_COLD)*inner;
}

extern "C" {
V3Opt* v3opt_create(int mode, float clip, cudaStream_t stream);
// model can be null for FP32-only weights. Muon LR is per-coordinate RMS.
// lr and decay are the peak settings before the per-step multiplier.
int v3opt_add(V3Opt*, float* master, __nv_bfloat16* model, float* grad,
              int rows, int cols, int kind, float lr, float decay);
int v3opt_prepare(V3Opt*);                // Allocate once outside capture
int v3opt_step(V3Opt*, const V3OptStep* device_clock); // Enqueue, then clear gradients
const float* v3opt_grad_norm(V3Opt*);     // DEVICE pointer. Nonfinite skips this update.
size_t v3opt_bytes(V3Opt*);               // Moment state; checkpoint weights and tick separately
int v3opt_save(V3Opt*, void* host, size_t bytes);
int v3opt_load(V3Opt*, const void* host, size_t bytes);
const char* v3opt_error(V3Opt*);
void v3opt_destroy(V3Opt*);
}
