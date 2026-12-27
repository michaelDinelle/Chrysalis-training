#pragma once
#include "model.cuh"

namespace first {
constexpr int TileRows=64;
__global__ void project_pair(const B* raw,const float* gain,B* q,B* k){
    int t=blockIdx.x/2,j=threadIdx.x;
    bool key=blockIdx.x%2;
    const B* p=raw+blockIdx.x*K;
    float r=rsqrtf(row_sq<K>(p)/K+1.1920928955078125e-7f);
    (key?k:q)[t*K+j]=B(float(p[j])*r*(key?1.f:*gain));
}
__device__ inline float highest(float v){
    __shared__ float a[32];int j=threadIdx.x;
    for(int k=16;k;k/=2)v=fmaxf(v,__shfl_xor_sync(~0u,v,k));
    __syncthreads();if(!(j&31))a[j/32]=v;__syncthreads();
    v=(j&31)<blockDim.x/32?a[j&31]:-INFINITY;
    for(int k=16;k;k/=2)v=fmaxf(v,__shfl_xor_sync(~0u,v,k));
    return v;
}
struct Copy {
    B *raw,*q,*k;
    float *score,*sink,*copy,*lse;
    int span;
    void project(Network& m);
    void masses(Network& m,const int* which,const int* truth,int count);
};
__global__ void distribution(Copy p,const float* key,const int* x,const int* pos,const int* which,const int* y){
    int i=blockIdx.x,t=which?which[i]:i,j=threadIdx.x;
    int base=t*p.span+(t%TileRows)+p.span-TileRows;
    int a=t-pos[t];
    float s0=warp(j<K?float(p.q[t*K+j])*key[j]:0);
    __shared__ float gate[4];
    if(j<K&&!(j%32))gate[j/32]=s0;
    __syncthreads();
    s0=((gate[0]+gate[2])+(gate[1]+gate[3]))*Scale;
    float high=s0;
    for(int k=a+j;k<t;k+=blockDim.x)high=fmaxf(high,p.score[base+k-t]);
    high=highest(high);
    float sum=0,hits=0;
    for(int k=a+j;k<t;k+=blockDim.x){
        float v=__expf(p.score[base+k-t]-high);
        sum+=v;
        if(x[k]==y[i])hits+=v;
    }
    float denom=total(sum)+__expf(s0-high);
    float hit=total(hits);
    if(!j){p.copy[i]=hit/denom;p.sink[i]=__expf(s0-high)/denom;p.lse[i]=high+logf(denom);}
}
inline void Copy::project(Network& m){
    int n=m.n;
    raw=m.slots.get<B>(n*D);
    m.gemm(true,false,D,n,D,m["pointer.qk"].b,m.hidden,raw);
    span=pad(m.seq,TileRows)+TileRows;
    q=m.slots.get<B>(n*K);k=m.slots.get<B>((n+span-TileRows)*K);
    clear(k,(span-TileRows)*K,m.s);k+=(span-TileRows)*K;
    project_pair<<<n*2,K,0,m.s>>>(raw,m["pointer.gain"].w,q,k);
    m.sample("pq",q,n*K);m.sample("pk",k,n*K);
    // A tile sees all earlier positions of each document. The left guard
    // covers the first tile, and distribution excludes future positions.
    score=m.slots.get<float>(size_t(n)*span);
    constexpr float zero=0;
    CUDA1(cublasGemmStridedBatchedEx(m.blas,CUBLAS_OP_T,CUBLAS_OP_N,span,TileRows,K,&Scale,
        k-(span-TileRows)*K,CUDA_R_16BF,K,TileRows*K,q,CUDA_R_16BF,K,TileRows*K,
        &zero,score,CUDA_R_32F,span,TileRows*span,n/TileRows,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
}
inline void Copy::masses(Network& m,const int* which,const int* truth,int count){
    copy=m.slots.get<float>(count);sink=m.slots.get<float>(count);lse=m.slots.get<float>(count);
    distribution<<<count,256,0,m.s>>>(*this,m["pointer.sink"].w,m.x,m.pos,which,truth);
    m.sample("cp",copy,count);m.sample("cs",sink,count);
}
__global__ void select_rows(const B* h,const int* rows,B* dst,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x,r=i/(D/8);
    if(r<n)reinterpret_cast<float4*>(dst)[i]=reinterpret_cast<const float4*>(h)[rows[r]*(D/8)+i%(D/8)];
}
__device__ inline float limit(B x){return 10.f*tanhf(float(x)/10.f);}
__device__ inline float mixture(float lm,float alpha,float p,float sink){
    return lm*(1.f+alpha*sink/fmaxf(1.f-alpha,1.e-6f))+alpha*p;
}
__global__ void likelihood(const B* logits,int off,const int* y,Copy p,float* nll){
    int i=off+blockIdx.x;const B* z=logits+size_t(blockIdx.x)*V;
    float s=0;int j=threadIdx.x;
    #pragma unroll 8
    for(int k=j;k<V;k+=blockDim.x)s+=__expf(limit(z[k]));
    s=total(s);
    if(!j){
        float alpha=__expf(limit(z[1]))/s,lm=__expf(limit(z[y[i]]))/s;
        nll[i]=-logf(fmaxf(1e-30f,y[i]==1?0.f:mixture(lm,alpha,p.copy[i],p.sink[i])));
    }
}
__global__ void copy_hist(Copy p,const int* x,const int* pos,const int* rows,int offset,float* weights){
    int r=blockIdx.x,i=offset+r,t=rows[i];
    int base=t*p.span+(t%TileRows)+p.span-TileRows;
    for(int k=t-pos[t]+threadIdx.x;k<t;k+=blockDim.x){
        atomicAdd(weights+size_t(r)*V+x[k],__expf(p.score[base+k-t]-p.lse[i]));
    }
}
__global__ void full_read(const B* logits,int off,const int* y,Copy p,float* values,float* nll,float* hits,float* raw){
    int i=off+blockIdx.x,j=threadIdx.x;
    auto* row=values+size_t(blockIdx.x)*V;const B* z=logits+size_t(blockIdx.x)*V;
    float s=0;
    for(int k=j;k<V;k+=blockDim.x)s+=__expf(limit(z[k]));
    s=total(s);
    float alpha=__expf(limit(z[1]))/s,tally=0,top=-1;
    for(int k=j;k<V;k+=blockDim.x){
        float l=limit(z[k]);
        float v=k==1?0:mixture(__expf(l)/s,alpha,row[k],p.sink[i]);
        row[k]=v;tally+=v;top=fmaxf(top,v);
        if(raw)raw[blockIdx.x*V+k]=l;
    }
    float den=total(tally);top=highest(top);
    int best=V;
    for(int k=j;k<V;k+=blockDim.x){
        if(row[k]==top)best=min(best,k);
        row[k]=logf(fmaxf(row[k],1e-30f));
    }
    int id=int(-highest(-float(best)));
    __syncthreads();
    if(!j){
        if(hits)hits[i]=float(id==y[i]);
        if(nll)nll[i]=logf(den)-row[y[i]];
    }
}
inline void read_scores(Network& m,const int* rows,const int* labels,int nr,float* out,float* hits,float* logps=nullptr,
                        float* raw=nullptr,bool normalized=false){
    Scope scope(m.slots),scratch(m.tmp);
    Copy p;
    p.project(m);p.masses(m,rows,labels,nr);
    constexpr int block=2048;
    int batch=pad(std::min(nr,block),256);
    B* selection=m.tmp.get<B>(batch*D);B* logits=m.tmp.get<B>(size_t(batch)*V);
    clear(selection,batch*D,m.s);
    bool all=hits||logps||normalized;
    float* hist=all&&!logps?m.tmp.get<float>(size_t(batch)*V):nullptr;
    for(int i=0;i<nr;i+=block){
        int n=std::min(block,nr-i);
        select_rows<<<divup(n*D/8),256,0,m.s>>>(m.hidden,rows+i,selection,n);
        m.gemm(true,false,V,pad(n,256),D,m["head.weight"].b,selection,logits);
        if(!all)likelihood<<<n,256,0,m.s>>>(logits,i,labels,p,out);
        else{
            auto* w=logps?logps+size_t(i)*V:hist;
            clear(w,size_t(n)*V,m.s);
            copy_hist<<<n,256,0,m.s>>>(p,m.x,m.pos,rows,i,w);
            full_read<<<n,256,0,m.s>>>(logits,i,labels,p,w,out,hits,raw?raw+size_t(i)*V:nullptr);
        }
    }
    CUDA1(cudaPeekAtLastError());
}
inline void evaluate(Network& m,const uint16_t* x,int n,const int* cu,int docs,const int* rows,const uint16_t* y,
                     int nr,bool exact,float* out,bool joint=false){
    require(n>0&&n<=Width&&nr>0&&nr<=Width&&out&&x&&rows&&cu&&y,"incomplete evaluation");
    vector<int> a(x,x+n),b(y,y+nr);
    bool duplicate=false;
    for(int j=0;j<nr;j++){
        require(rows[j]>=0&&rows[j]<n,"bad selection");
        if(j&&rows[j]<=rows[j-1])duplicate=true;
    }
    bool normal=duplicate||nr<768||std::find(a.begin(),a.end(),1)!=a.end();
    m.set(a.data(),n,cu,docs,1);
    upload(m.pick,rows,nr,m.s);upload(m.y,b.data(),nr,m.s);
    m.forward();
    auto* results=m.tmp.get<float>((joint?2:1)*nr);
    read_scores(m,m.pick,m.y,nr,exact&&!joint?nullptr:results,exact?results+(joint?nr:0):nullptr,nullptr,nullptr,normal);
    CUDA1(cudaMemcpyAsync(out,results,(joint?2:1)*nr*sizeof(float),cudaMemcpyDeviceToHost,m.s));
    CUDA1(cudaStreamSynchronize(m.s));
}
inline int callback(void* ctx,const uint16_t* x,int n,const int* cu,int docs,const int* rows,const uint16_t* y,
                    int nr,bool exact,float* out){
    try{evaluate(*static_cast<Network*>(ctx),x,n,cu,docs,rows,y,nr,exact,out);return 0;}
    catch(const std::exception& e){std::fprintf(stderr,"V1 evaluation: %s\n",e.what());return -1;}
}
}
