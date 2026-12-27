#pragma once
#include "tensor.cuh"

// Local learned pointer. Q,K come from the normalized causal trunk. Each
// 64-query tile reads an overlapping 320-key stripe. Per-row masking selects
// strictly earlier tokens in the same document, never the next target.
namespace localcp {
constexpr int W=256, T=64, D=64, P=W+T, QK=2*D;
constexpr float SCALE=1.5f/8.f;
constexpr unsigned FULL=0xffffffffu;
static_assert(W%T==0);

// One warp per requested row. Training writes prefix attention in place.
// Non-exact evaluation needs only the scalar mass of a given symbol.
template<bool TRAIN>
__global__ void probabilities(float* z, const int* x,const int* pos,const int* which,
                              const int* y, int nr,float* mass,int* valid) {
    int r=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x&31;
    if(r>=nr)return;
    int t=TRAIN?r:which[r], len=min(t,min(pos[t],W));
    float *scores=z+t*P+(t%T);
    float v[W/32],hi=-1e30f;
    unsigned hit=0;
    int target=y[r];
    #pragma unroll
    for(int i=0;i<W/32;i++){
        int j=i*32+lane;
        int id=j>=W-len?x[t-W+j]:-1;
        float a=id>=16?scores[j]:-1e30f;
        hi=fmaxf(hi,a);v[i]=a;
        if(id>=16&&id==target)hit|=1u<<i;
    }
    #pragma unroll
    for(int k=16;k;k>>=1)hi=fmaxf(hi,__shfl_xor_sync(FULL,hi,k));
    float sum=0,match=0;
    #pragma unroll
    for(int i=0;i<W/32;i++){
        v[i]=v[i]>-1e29f?__expf(v[i]-hi):0;
        sum+=v[i];if(hit&(1u<<i))match+=v[i];
    }
    sum=warpsum(sum);match=warpsum(match);
    float inv=sum>0?1.f/sum:0.f;
    if(lane==0){mass[r]=match*inv;valid[r]=sum>0?0:-1;}
    if constexpr(TRAIN){
        #pragma unroll
        for(int i=0;i<W/32;i++)scores[i*32+lane]=v[i]*inv;
    }
}

// Exact top-1 and generation require the mass of every distinct copied
// symbol. A local hash table maps each token to its earliest visible slot.
// All copies are summed, including repeats at non-adjacent positions.
__global__ void distribution(const float* z,const int* x,const int* pos,const int* which,
                             const int* y,float* mass,int* ids,float* out) {
    __shared__ float weight[W],ws[W/32];
    __shared__ int key[W*2],leader[W*2],first;
    int r=blockIdx.x,j=threadIdx.x,t=which[r];
    int len=min(t,min(pos[t],W));
    int id=j>=W-len?x[t-W+j]:-1;
    float a=id>=16?z[t*P+(t%T)+j]:-1e30f,hi=a;
    key[j]=key[j+W]=-1;
    leader[j]=leader[j+W]=W;
    weight[j]=0;
    if(!j)first=W;
    for(int k=16;k;k>>=1)hi=fmaxf(hi,__shfl_xor_sync(FULL,hi,k));
    if(!(j&31))ws[j/32]=hi;
    __syncthreads();
    int slot=(unsigned(id)*2654435769u)>>(32-9);
    if(id>=16){
        while(true){
            int prev=atomicCAS(key+slot,-1,id);
            if(prev<0||prev==id)break;
            slot=(slot+1)&(2*W-1);
        }
        atomicMin(leader+slot,j);
        atomicMin(&first,j);
    }
    #pragma unroll
    for(int i=0;i<W/32;i++)hi=fmaxf(hi,ws[i]);
    float e=id>=16?__expf(a-hi):0.f;
    float total=warpsum(e);
    __syncthreads();
    if(!(j&31))ws[j/32]=total;
    if(id>=16)atomicAdd(weight+leader[slot],e);
    __syncthreads();
    total=0;
    #pragma unroll
    for(int i=0;i<W/32;i++)total+=ws[i];
    int at=r*W+((j-first)&(W-1));
    bool emit=id>=16&&leader[slot]==j;
    ids[at]=emit?id:-1;
    out[at]=emit?weight[j]/total:0.f;
    if(y){
        if(j==0)mass[r]=0;
        __syncthreads();
        if(emit&&id==y[r])mass[r]=weight[j]/total;
    }
}

// For each label, posterior_copy = gate - dL/dgate_logit. Multiplying the
// softmax log-likelihood derivative by this responsibility yields the exact
// pointer gradient. When the true token is absent, its contribution is zero.
__global__ void backward_scores(const float* z,const int* x,const int* y,const float* mass,
                                const float* gate,const float* dg,float scale,B* dz,const float* weights) {
    int t=blockIdx.x,j=threadIdx.x;
    int lag=W+(t%T)-j;
    float m=mass[t],d=0;
    if(lag>0&&lag<=W&&lag<=t&&m>0){
        float prob=z[t*P+j];
        float prior=scale/(1.f+__expf(-gate[t]));
        // A signed policy advantage scales the entire likelihood gradient.
        float posterior=weights?prior*weights[t]-dg[t]:fmaxf(0.f,prior-dg[t]);
        d=posterior*(prob-(x[t-lag]==y[t]?prob/m:0.f));
    }
    dz[t*P+j]=B(d);
}

// Sum the disjoint query tiles' contributions to this key in FP32.
__global__ void reduce_keys(const B* tmp,int n,B* dqk){
    int t=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x&31;
    if(t>=n)return;
    float xx=0,yy=0;
    #pragma unroll
    for(int i=0;i<=W/T;i++){
        int b=t/T+i;
        if(b*T<n){
            float2 v=get2(tmp,(b*P+W+t-b*T)*(D/2)+lane);
            xx+=v.x;yy+=v.y;
        }
    }
    put2(dqk,(t*QK+D)/2+lane,xx,yy);
}

struct Pointer {
    Mat projection{};
    B *raw=nullptr,*qk=nullptr,*dz=nullptr,*dqk=nullptr,*temp=nullptr;
    float *scores=nullptr;
    void allocate(Arena& a,int cap,bool train,Stream s){
        raw=a.get<B>(cap*QK);
        B *buffer=a.get<B>((cap+W)*QK);
        CU(cudaMemsetAsync(buffer,0,(cap+W)*QK*sizeof(B),s));
        qk=buffer+W*QK;
        scores=a.get<float>(cap*P);
        if(train){
            dz=a.get<B>(cap*P);dqk=a.get<B>(cap*QK);temp=a.get<B>((cap/T)*P*D);
        }
    }
    void forward(Blas& b,Stream s,const B* h,int n,const int* ids,const int* pos,
                 const int* rows,const int* y,int nr,bool exact,int* keys,float* prob,
                 float* target,float* prior){
        int nb=blocks(n,T);
        b.lin(n,projection,h,raw);
        rms_warp<D,false><<<blocks(2*n,8),256,0,s>>>(raw,nullptr,nullptr,qk,n*2);
        if(nb*T>n)CU(cudaMemsetAsync(qk+n*QK,0,(nb*T-n)*QK*sizeof(B),s));
        const float zero=0;
        TRY(cublasGemmStridedBatchedEx(b.h,CUBLAS_OP_T,CUBLAS_OP_N,P,T,D,&SCALE,
            qk-W*QK+D,CUDA_R_16BF,QK,T*QK,qk,CUDA_R_16BF,QK,T*QK,&zero,
            scores,CUDA_R_32F,P,T*P,nb,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
        if(exact)distribution<<<nr,W,0,s>>>(scores,ids,pos,rows,y,target,keys,prob);
        else if(rows)probabilities<false><<<blocks(nr,8),256,0,s>>>(scores,ids,pos,rows,y,nr,target,keys);
        else probabilities<true><<<blocks(n,8),256,0,s>>>(scores,ids,pos,nullptr,y,n,target,keys);
        CU(cudaMemsetAsync(prior,0,nr*sizeof(float),s));
    }
    void backward(Blas& b,Stream s,const B* h,int n,const int* ids,const int* y,
                  const float* target,const float* gates,const float* dg,float scale,
                  B* scratch,B* grad,const float* weights=nullptr){
        int nb=n/T,d=projection.c;
        const float zero=0;
        backward_scores<<<n,P,0,s>>>(scores,ids,y,target,gates,dg,scale,dz,weights);
        TRY(cublasGemmStridedBatchedEx(b.h,CUBLAS_OP_N,CUBLAS_OP_N,D,T,P,&SCALE,
            qk-W*QK+D,CUDA_R_16BF,QK,T*QK,dz,CUDA_R_16BF,P,T*P,&zero,
            dqk,CUDA_R_16BF,QK,T*QK,nb,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
        TRY(cublasGemmStridedBatchedEx(b.h,CUBLAS_OP_N,CUBLAS_OP_T,D,P,T,&SCALE,
            qk,CUDA_R_16BF,QK,T*QK,dz,CUDA_R_16BF,P,T*P,&zero,
            temp,CUDA_R_16BF,D,P*D,nb,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
        reduce_keys<<<blocks(n,8),256,0,s>>>(temp,n,dqk);
        rms_warp<D,true><<<blocks(2*n,8),256,0,s>>>(raw,dqk,nullptr,dqk,n*2);
        b.back(n,projection,h,dqk,scratch);
        add_b<<<blocks(n*d/2),256,0,s>>>(grad,scratch,grad,n*d);
    }
};
} // namespace localcp
