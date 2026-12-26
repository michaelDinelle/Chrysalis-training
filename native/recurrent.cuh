#pragma once
#include "tensor.cuh"

// A segmented diagonal recurrence on the existing Q,K,V projections. Each
// channel has a different forget bias. For f = sigmoid(k + b), a = sqrt(f),
// w = sqrt(1-f), h[t] = a*h[t-1] + w*v[t]. A document or ramp boundary
// sets a=0,w=1. Read h[t-1] (one-token delay) or h[t] with a 2*sigmoid(q)
// gate. Three launches per direction; no host scan or extra allocations.
namespace hseq {
constexpr int T=32; // positions per parallel tile

// Two independent maps x -> a*x+b, packed as (a0,b0,a1,b1).
__device__ __forceinline__ float4 after(float4 x,float4 y){
    return make_float4(x.x*y.x,fmaf(x.x,y.y,x.y),x.z*y.z,fmaf(x.z,y.w,x.w));
}
__device__ __forceinline__ float2 apply(float4 x,float2 y){
    return make_float2(fmaf(x.x,y.x,x.y),fmaf(x.z,y.y,x.w));
}
__device__ __forceinline__ float logistic(float x){return __frcp_rn(1.f+__expf(-x));}

// Prefix the summaries for 4 pairs of channels. At most 512 tiles per
// interval; long sequences pass only one carry between intervals.
template<bool Rev>
__global__ void carries(const float4* __restrict__ summary,float2* __restrict__ carry,
                        int tiles,int cols){
    __shared__ float4 prefix[2][256];
    const int tid=threadIdx.x, group=tid/4, col=blockIdx.x*4+(tid&3);
    const float4 id=make_float4(1,0,1,0);
    float2 seed=make_float2(0,0);
    for(int base=0;base<tiles;base+=512){
        float4 local[8],r=id;
        #pragma unroll
        for(int j=0;j<8;j++){
            int i=base+8*group+j;
            int tile=Rev?tiles-1-i:i;
            local[j]=i<tiles?summary[tile*cols+col]:id;
            r=after(local[j],r);
        }
        prefix[0][tid]=r;
        #pragma unroll
        for(int k=0;k<6;k++){
            __syncthreads();
            const int offset=4<<k;
            if(tid>=offset)r=after(r,prefix[k&1][tid-offset]);
            prefix[(k+1)&1][tid]=r;
        }
        __syncthreads();
        float2 h=group?apply(prefix[0][tid-4],seed):seed;
        seed=apply(prefix[0][252+(tid&3)],seed);
        __syncthreads();
        #pragma unroll
        for(int j=0;j<8;j++){
            int i=base+8*group+j;
            int tile=Rev?tiles-1-i:i;
            if(i<tiles)carry[tile*cols+col]=h;
            h=apply(local[j],h);
        }
    }
}

// One warp owns 64 contiguous channels. The reverse pass is the exact
// transposed recurrence. FP32 carries never share state across a reset.
template<bool Rev,bool Emit,bool Delay>
__global__ void tile_scan(const B* __restrict__ qkv,const int* __restrict__ pos,
                          const B* __restrict__ dy,B* __restrict__ out,float2* state,
                          float4* __restrict__ summary,const float2* __restrict__ carry,
                          int n,int cols){
    int u=blockIdx.x*blockDim.x+threadIdx.x;
    int tile=u/cols, col=u%cols, begin=tile*T;
    if(begin>=n)return;
    float2 h=Emit&&n>T?carry[u]:make_float2(0,0);
    float2 factor=make_float2(1,1);
    float bias=float(2*(col&3))*1.5f-6.f;
    #pragma unroll 8
    for(int j=0;j<T;j++){
        int t=begin+(Rev?T-1-j:j);
        if(t>=n)continue;
        int i=t*cols+col, q=3*t*cols+col;
        bool start=!pos[t];
        float2 k=get2(qkv,q+cols);
        float fx=start?0:logistic(k.x+bias);
        float fy=start?0:logistic(k.y+bias+1.5f);
        float ax=sqrtf(fx),ay=sqrtf(fy);
        float wx=sqrtf(1.f-fx),wy=sqrtf(1.f-fy);
        if(!Emit){factor.x*=ax;factor.y*=ay;}
        float2 gate{},v{};
        if(Rev||Emit){
            float2 g=get2(qkv,q);
            gate=make_float2(2*logistic(g.x),2*logistic(g.y));
        }
        if(!Rev||Emit)v=get2(qkv,q+2*cols);
        if(!Rev){
            if(start)h=make_float2(0,0);
            float2 next=make_float2(fmaf(ax,h.x,wx*v.x),fmaf(ay,h.y,wy*v.y));
            if(Emit){
                state[i]=h;
                auto z=Delay?h:next;
                put2(out,i,gate.x*z.x,gate.y*z.y);
            }
            h=next;
        }else{
            float2 g=get2(dy,i);
            float gx=g.x*gate.x,gy=g.y*gate.y;
            if(!Delay){h.x+=gx;h.y+=gy;}
            if(Emit){
                float2 prev=state[i];
                auto z=Delay?prev:make_float2(fmaf(ax,prev.x,wx*v.x),fmaf(ay,prev.y,wy*v.y));
                put2(out,q,gx*(1-.5f*gate.x)*z.x,gy*(1-.5f*gate.y)*z.y);
                put2(out,q+cols,.5f*h.x*ax*wx*(wx*prev.x-ax*v.x),
                                 .5f*h.y*ay*wy*(wy*prev.y-ay*v.y));
                put2(out,q+2*cols,h.x*wx,h.y*wy);
            }
            h.x=start?0.f:fmaf(ax,h.x,Delay?gx:0.f);
            h.y=start?0.f:fmaf(ay,h.y,Delay?gy:0.f);
        }
    }
    if(!Emit)summary[u]=make_float4(factor.x,h.x,factor.y,h.y);
}

template<bool Rev,bool Delay>
inline void call(Stream s,const B* raw,const int* pos,int n,int d,B* qkv,B* output,const B* dy){
    // Reuse the 6*n*d bytes reserved for packed Q/K/V. Saved previous
    // state is 4*n*d bytes, summaries and carries need 12*ceil(n/32)*d
    // for n>32. Both are aligned and fit in the remaining 2*n*d bytes.
    int tiles=blocks(n,T),cols=d/2;
    auto* state=reinterpret_cast<float2*>(qkv);
    auto* ab=reinterpret_cast<float4*>(qkv+2*n*d);
    auto* h=tiles>1?reinterpret_cast<float2*>(ab+tiles*cols):nullptr;
    int grid=blocks(tiles*cols,128);
    if(tiles>1){
        tile_scan<Rev,false,Delay><<<grid,128,0,s>>>(raw,pos,dy,output,state,ab,h,n,cols);
        carries<Rev><<<cols/4,256,0,s>>>(ab,h,tiles,cols);
    }
    tile_scan<Rev,true,Delay><<<grid,128,0,s>>>(raw,pos,dy,output,state,ab,h,n,cols);
}
inline void run(Stream s,const B* raw,const int* pos,int n,int d,B* qkv,B* output,
                bool delay,const B* dy=nullptr){
    if(dy){
        if(delay)call<true,true>(s,raw,pos,n,d,qkv,output,dy);
        else call<true,false>(s,raw,pos,n,d,qkv,output,dy);
    }else{
        if(delay)call<false,true>(s,raw,pos,n,d,qkv,output,nullptr);
        else call<false,false>(s,raw,pos,n,d,qkv,output,nullptr);
    }
}
} // namespace hseq
