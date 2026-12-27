#pragma once
#include "readout.cuh"

namespace first {
// Fourth-largest offset score and an exact per-expert order statistic.
// There are four simultaneous updates, using every fourth router row.
// Convert finite IEEE-754 values to lexicographic unsigned order.
__device__ inline unsigned monotone(float x){
    unsigned u=__float_as_uint(x);
    return u^(u>>31?~0u:0x80000000u);
}
__device__ inline float real(unsigned x){
    return __uint_as_float(x^(x>>31?0x80000000u:~0u));
}
__global__ void threshold(const float* scores,const float* bias,unsigned* keys,int n){
    __shared__ float mark;
    __shared__ int first;
    int j=threadIdx.x;
    float center=total(bias[j])/E;
    for(int row=blockIdx.x;row<n;row+=gridDim.x){
        float s=scores[row*E+j],v=s+(bias[j]-center);
        for(int k=0;k<=A;k++){
            float top=highest(v);
            if(j==0){first=E;mark=top;}
            __syncthreads();
            if(v==top)atomicMin(&first,j);
            __syncthreads();
            if(j==first)v=-INFINITY;
            __syncthreads();
        }
        keys[j*n+row]=monotone(s-mark);
        __syncthreads();
    }
}
__global__ void quantile(const unsigned* keys,float* bias,int n){
    int e=blockIdx.x,j=threadIdx.x;
    __shared__ unsigned freq[256],prefix,remainder;
    if(j==0){prefix=0;remainder=unsigned((n-1)*(E-A)/E);}
    unsigned mask=0;
    for(int k=24;k>=0;k-=8){
        if(j<256)freq[j]=0;
        __syncthreads();
        for(int i=j;i<n;i+=blockDim.x){
            unsigned u=keys[e*n+i];
            if((u&mask)==prefix)atomicAdd(freq+((u>>k)&255u),1u);
        }
        __syncthreads();
        if(j==0){
            for(int i=0;i<256;i++){
                if(remainder<freq[i]){prefix|=unsigned(i)<<k;break;}
                remainder-=freq[i];
            }
        }
        __syncthreads();
        mask|=255u<<k;
    }
    if(!j)bias[e]=-real(prefix);
}
__global__ void center_gate(float* bias,float* load,float* peak){
    int j=threadIdx.x;
    float mean=total(bias[j])/E;
    float u=load[j],maxload=highest(u),avg=total(u)/E;
    __syncthreads();
    bias[j]-=mean;load[j]=0.f;
    if(!j&&avg>0)atomicMax((unsigned*)peak,__float_as_uint(maxload/avg));
}
inline void balance(Network& c,float* peak){
    Scope scope(c.tmp);
    int n=Positions/4;
    auto* keys=c.tmp.get<unsigned>(n*E);
    for(int i=1;i<L;i+=2){
        auto* z=c.layers[i].history;
        auto name="blocks."+std::to_string(i)+".mlp.";
        auto* b=c[name+"bias"].w;
        for(int iter=0;iter<4;iter++){
            threshold<<<std::min(8192,n),E,0,c.s>>>(z,b,keys,n);
            quantile<<<E,512,0,c.s>>>(keys,b,n);
        }
        center_gate<<<1,E,0,c.s>>>(b,c[name+"load"].w,peak);
    }
}
}
