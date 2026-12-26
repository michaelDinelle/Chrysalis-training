#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#include <cublas_v2.h>
#include <cstddef>

namespace moe {
using bf=__nv_bfloat16;
struct Shape {
    int experts, width, top, every;
    bool routed(int i) const { return experts && (i+1)%every==0; }
    bool valid() const {
        return (experts==8||experts==16) && (top==1||top==2) && width>=64&&width<=4096&&!(width%64) && every>=1;
    }
};
struct Weights {
    const bf *route,*up,*down;  // [E,D], [E,F,D], [E,D,F] contiguous experts
    const float* bias;         // feedback from earlier updates, never the current batch
    float *dr,*du,*dv,*db;     // additive, FP32
};
struct Batch {
    void* state;               // distinct per recurrent step in backward
    bf *pre,*act;              // [N*top,width] each
};
struct Scratch {
    void* shared;              // one per stream
    int fwd_ctas, dx_ctas, dw_ctas;
};
size_t state_bytes(Shape,int n,int d);
size_t shared_bytes(Shape,int n,int d);
void prepare(Scratch&);        // once outside CUDA capture
void forward(cublasHandle_t,cudaStream_t,Scratch,Shape,int n,int d,Weights,Batch,const bf* x,bf* out,bool train);
void backward(cublasHandle_t,cudaStream_t,Scratch,Shape,int n,int d,Weights,Batch,const bf* x,const bf* dy,bf* dx,float inv_local);
} // namespace moe
