#pragma once
#include "depth_grad.cuh"
#include <cuda_fp8.h>
namespace first {
struct Task {
    int *candidates=nullptr,*inverse=nullptr;
    int size=V;
    float lam=0,outer=1;
    bool fp8=false;
    // Per-row supervised or signed policy weight, normalized by the caller.
    const float* credit=nullptr;
    float *metrics=nullptr;
};
__global__ void shortlist(const B* w,B* sub,const int* chosen,int* inv,int count){
    int t=blockIdx.x,j=threadIdx.x,i=chosen[t];
    if(!j)inv[i]=t;
    sub[t*D+j]=w[i*D+j];
}
__global__ void send_grad(float* grad,const float* partial,const int* select,float outer,int n){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n*D)return;
    int j=select?select[i/D]*D+i%D:i;
    grad[j]+=outer*partial[i];
}
__device__ inline float cap(float x){return 10.f*(1.f-2.f/(1.f+__expf(x*.2f)));}
template<int Bag,bool FP8>
__global__ void objective(B* logits,int offset,int n,Task a,const int* gold,const int* prefix,
                          Copy p,float* losses,float* dcopy,float* dsink,uint8_t* grad8,const float* prefix_mix){
    int j=threadIdx.x,t=offset+blockIdx.x,cols=a.size;
    B* z=logits+blockIdx.x*cols;
    float hi=-INFINITY,sum=0;
    // Same stable 4096-column pass as V1. The complete normalizer is
    // shared by the label, the copy token and any auxiliary prefix target.
    for(int block=0;block<cols;block+=4096){
        float row[16];float mx=-INFINITY;
        #pragma unroll
        for(int l=0;l<16;l++){
            row[l]=cap(z[block+l*256+j]);
            mx=fmaxf(mx,row[l]);
        }
        float top=fmaxf(hi,highest(mx)),s=0;
        #pragma unroll
        for(int l=0;l<16;l++)s+=__expf(row[l]-top);
        sum=sum*__expf(hi-top)+total(s);hi=top;
    }
    float lse=hi+logf(sum);
    __shared__ int target[Bag+1],copy;
    __shared__ float val[Bag+1],mass,extra;
    if(!j){
        auto map=[&](int token){return token<0?-1:a.inverse?a.inverse[token]:token;};
        copy=map(1);
        float alpha=__expf(cap(z[copy])-lse),real=fmaxf(1-alpha,1e-6f);
        float loss=0;mass=0;extra=0;
        int count=0;
        for(int k=0;k<Bag;k++){
            target[k]=map(gold[t*Bag+k]);count+=target[k]>=0;val[k]=0;
        }
        target[Bag]=-1;val[Bag]=0;
        if constexpr(Bag==8){
            float w=count?1.f/count:0;
            float s=0;
            for(int k=0;k<Bag;k++)if(target[k]>=0){val[k]=-w;s+=cap(z[target[k]]);}
            mass=w*count/real;
            if(count)loss=w*(count*(lse+logf(real))-s);
        }else{
            int label=target[0];
            float w=label<0?0.f:a.credit?a.credit[t]:1.f;
            float pl=__expf(cap(z[max(label,0)])-lse),pc=p.copy[t],ps=p.sink[t];
            float base=pl*(1.f+alpha*ps/real);
            float prob=base+alpha*pc+1.e-9f,inv=1.f/prob;
            float g=-base*inv,h=-alpha*(pl*ps/(real*real)+pc)*inv;
            float l=prefix_mix?*prefix_mix:a.lam;
            if(l>0&&label>=0)target[1]=map(prefix[gold[t]]);
            float r=target[1]>=0?l:0;
            loss=-w*logf(prob)+r*(lse+logf(real)-cap(z[max(target[1],0)]));
            val[0]=w*g;val[1]=-r;
            mass=-w*(g+h)+r/real;
            extra=w*h-r/real*alpha;
            dcopy[t]=-w*alpha*inv/n*a.outer;
            dsink[t]=-w*pl*alpha/real*inv/n*a.outer;
        }
        losses[t]=loss;
    }
    __syncthreads();
    for(int k=j;k<cols;k+=blockDim.x){
        float u=cap(z[k]),p0=__expf(u-lse);
        float g=mass*p0+(k==copy?extra:0.f);
        if constexpr(Bag==8)if(k==copy)g=0;
        #pragma unroll
        for(int i=0;i<=Bag;i++)if(k==target[i])g+=val[i];
        float v=u*.1f;
        g=(g*(1.f-v*v))/n;
        if constexpr(FP8)grad8[blockIdx.x*cols+k]=__nv_cvt_float_to_fp8(g*(n*28672.f),__NV_SATFINITE,__NV_E5M2);
        else z[k]=B(g);
    }
}
__global__ void measure_loss(const float* values,int count,float* out,float scale){
    float v=0;
    for(int j=blockIdx.x*blockDim.x+threadIdx.x;j<count;j+=blockDim.x*gridDim.x)v+=values[j];
    float z=total(v);
    if(!threadIdx.x)atomicAdd(out,z*scale);
}
__global__ void dscale(B* x,float s,int n){
    int i=blockDim.x*blockIdx.x+threadIdx.x;if(i<n)x[i]=B(float(x[i])*s);
}
// Reduce the full previous-token attention. Future logits and keys from
// other documents have an exactly zero adjoint, including at BOS.
__global__ void key_scores(Copy p,const int* x,const int* y,const int* pos,const float* dg,const float* da,
                           B* dz,float* ds){
    int t=blockIdx.x;
    float row=dg[t]*p.copy[t]+da[t]*p.sink[t];
    if(!threadIdx.x)ds[t]=p.sink[t]*(da[t]-row);
    for(int j=threadIdx.x;j<p.span;j+=blockDim.x){
        int lag=p.span-TileRows+(t%TileRows)-j;
        float a=0;
        if(lag>0&&lag<=pos[t])a=__expf(p.score[t*p.span+j]-p.lse[t])*((x[t-lag]==y[t]?dg[t]:0.f)-row);
        dz[t*p.span+j]=B(a);
    }
}
__global__ void addkeys(const float* src,B* dk,int span,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*K)return;
    int t=i/K,j=i%K;
    float a=0;
    for(int b=t/TileRows;b<n/TileRows&&b<t/TileRows+span/TileRows;b++){
        int row=(b+1)*span-TileRows*(b+1)+t;
        a+=src[row*K+j];
    }
    dk[i]=B(a*Scale);
}
__global__ void copy_adj(Copy p,const B* dq,const B* dk,const float* ds,const float* sink,const float* gain,
                          B* grad,float* g_gain,float* g_sink){
    int r=blockIdx.x,t=r/2,j=threadIdx.x,index=t*K+j;
    auto* s=p.raw+r*K;
    bool key=r%2;
    float du=key?float(dk[index]):float(B(float(dq[index])+float(B(ds[t]*Scale*sink[j]))));
    float inv=rsqrtf(row_sq<K>(s)/K+1.1920928955078125e-7f),y=inv*float(s[j]);
    float dot=total(y*du);
    if(!key){if(!j)atomicAdd(g_gain,dot);atomicAdd(g_sink+j,float(p.q[index])*ds[t]*Scale);}
    grad[r*K+j]=B((key?1.f:*gain)*inv*(du-y*dot/K));
}
inline void pointer_back(Network& c,Copy p,const float* dp,const float* da,B* dh){
    int n=c.n;
    Scope scope(c.tmp);
    auto* dz=c.tmp.get<B>(n*p.span);
    auto* ds=c.tmp.get<float>(n);
    key_scores<<<n,256,0,c.s>>>(p,c.x,c.y,c.pos,dp,da,dz,ds);
    B* dq=c.tmp.get<B>(n*K);B* dk=c.tmp.get<B>(n*K);
    int nb=n/TileRows,span=p.span;
    auto* partial=c.tmp.get<float>(size_t(nb)*span*K);
    constexpr float zero=0,one=1;
    CUDA1(cublasGemmStridedBatchedEx(c.blas,CUBLAS_OP_N,CUBLAS_OP_N,K,TileRows,span,&Scale,
        p.k-(span-TileRows)*K,CUDA_R_16BF,K,TileRows*K,dz,CUDA_R_16BF,span,TileRows*span,
        &zero,dq,CUDA_R_16BF,K,TileRows*K,nb,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
    CUDA1(cublasGemmStridedBatchedEx(c.blas,CUBLAS_OP_N,CUBLAS_OP_T,K,span,TileRows,&one,
        p.q,CUDA_R_16BF,K,TileRows*K,dz,CUDA_R_16BF,span,TileRows*span,
        &zero,partial,CUDA_R_32F,K,span*K,nb,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
    addkeys<<<divup(n*K),256,0,c.s>>>(partial,dk,span,n);
    auto& sink=c["pointer.sink"];auto& gain=c["pointer.gain"];
    auto* grad=c.tmp.get<B>(n*D);
    copy_adj<<<n*2,K,0,c.s>>>(p,dq,dk,ds,sink.w,gain.w,grad,gain.g,sink.g);
    c.back(c["pointer.qk"],c.hidden,grad,dh,true);
}
} // namespace first

namespace first {
// V1 switches to an E4M3 head and E5M2 output adjoint only in the last
// (untagged, full-vocabulary) phase. Table and gradient storage stay FP32.
template<class T> __global__ void maxabs(const T* x,int n,float* result){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float a=0;for(;i<n;i+=gridDim.x*blockDim.x)a=fmaxf(a,fabsf(float(x[i])));
    float m=highest(a);if(!threadIdx.x)atomicMax((unsigned*)result,__float_as_uint(m));
}
__global__ void inv_scales(float* a,int n){
    float s=float(448./fmax(1e-12,double(*a)));
    a[0]=s;a[1]=1.f/s;a[2]=1.f/(28672.f*n);
}
template<class T> __global__ void quant(const T* x,const float* s,uint8_t* y,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)y[i]=__nv_cvt_float_to_fp8(float(x[i])*s[0],__NV_SATFINITE,__NV_E4M3);
}
__global__ void transpose(const uint8_t* x,uint8_t* y,int rows,int cols){
    __shared__ uint8_t tmp[32][36];
    int i=threadIdx.x,j=threadIdx.y,u=32*blockIdx.y,v=32*blockIdx.x;
    for(int k=0;k<32;k+=8)tmp[j+k][i]=x[(u+j+k)*cols+v+i];
    __syncthreads();
    for(int k=0;k<32;k+=8)y[(v+j+k)*rows+u+i]=tmp[i][j+k];
}
struct Quant {
    uint8_t *value,*trans;
    float* scales;
    template<class T> void pack(Context& c,T* x,int n,int d){
        value=c.tmp.get<uint8_t>(n*d);trans=c.tmp.get<uint8_t>(n*d);
        scales=c.tmp.get<float>(3);clear(scales,3,c.s);
        maxabs<<<512,256,0,c.s>>>(x,n*d,scales);
        inv_scales<<<1,1,0,c.s>>>(scales,c.n);
        quant<<<divup(n*d),256,0,c.s>>>(x,scales,value,n*d);
        transpose<<<dim3(d/32,n/32),dim3(32,8),0,c.s>>>(value,trans,n,d);
    }
};
void product(Context& c,int m,int n,int k,const uint8_t* a,int lda,const uint8_t* b,int ldb,void* dst,
             const float* as,const float* bs,int kind){
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t x{},y{},z{};
    cublasLtMatmulPreference_t pref{};
    cublasOperation_t flag=CUBLAS_OP_T;
    int8_t fast=kind==0;
    CUDA1(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
    CUDA1(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&flag,sizeof(flag)));
    CUDA1(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,&as,sizeof(as)));
    CUDA1(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,&bs,sizeof(bs)));
    CUDA1(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_FAST_ACCUM,&fast,sizeof(fast)));
    CUDA1(cublasLtMatrixLayoutCreate(&x,CUDA_R_8F_E4M3,k,m,lda));
    CUDA1(cublasLtMatrixLayoutCreate(&y,kind?CUDA_R_8F_E5M2:CUDA_R_8F_E4M3,k,n,ldb));
    CUDA1(cublasLtMatrixLayoutCreate(&z,kind==2?CUDA_R_32F:CUDA_R_16BF,m,n,m));
    CUDA1(cublasLtMatmulPreferenceCreate(&pref));
    size_t bytes=32u<<20;
    CUDA1(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&bytes,sizeof(bytes)));
    int count=0;cublasLtMatmulHeuristicResult_t h{};
    CUDA1(cublasLtMatmulAlgoGetHeuristic(c.lt,op,x,y,z,z,pref,1,&h,&count));
    require(count==1,"No FP8 plan for V1 head");
    float one=1,zero=0;
    CUDA1(cublasLtMatmul(c.lt,op,&one,a,x,b,y,&zero,dst,z,dst,z,&h.algo,c.work,bytes,c.s));
    cublasLtMatmulPreferenceDestroy(pref);cublasLtMatrixLayoutDestroy(x);
    cublasLtMatrixLayoutDestroy(y);cublasLtMatrixLayoutDestroy(z);cublasLtMatmulDescDestroy(op);
}
B* cost(Network& c,Task a,const float* lambda=nullptr){
    auto s=c.s;
    int n=c.n,v=a.size,span=std::min(n,4096);
    require(v>0&&v%4096==0&&v<=V&&n%32==0&&a.metrics,"invalid objective packet");
    require((v==V)==(!a.candidates)&&(!a.fp8||(v==V&&c.width==1)),"V1 head mode");
    auto* dh=c.tmp.get<B>(n*D);
    Scope scope(c.tmp),frame(c.slots);
    auto& head=c["head.weight"];
    auto* w=head.b;
    auto* losses=c.tmp.get<float>(n);
    auto* dp=c.tmp.get<float>(n);auto* da=c.tmp.get<float>(n);
    Copy p{};
    if(c.width==1){p.project(c);p.masses(c,nullptr,c.y,n);}
    if(a.candidates){
        auto* sub=c.tmp.get<B>(v*D);
        a.inverse=c.tmp.get<int>(V);CUDA1(cudaMemsetAsync(a.inverse,255,V*sizeof(int),s));
        shortlist<<<v,D,0,s>>>(w,sub,a.candidates,a.inverse,v);w=sub;
    }
    auto* logits=c.tmp.get<B>(size_t(span)*v);
    float* dw=c.tmp.get<float>(v*D);
    Quant hq{},wq{};
    uint8_t *g8=nullptr,*gt=nullptr;
    float* part=nullptr;
    if(a.fp8){
        wq.pack(c,head.w,V,D);hq.pack(c,c.hidden,n,D);
        g8=c.tmp.get<uint8_t>(span*V);gt=c.tmp.get<uint8_t>(span*V);
        part=c.tmp.get<float>(V*D);
    }
    for(int i=0;i<n;i+=span){
        int count=std::min(n-i,span);
        B* h=c.hidden+i*D;
        if(a.fp8)product(c,V,count,D,wq.value,D,hq.value+i*D,D,logits,wq.scales+1,hq.scales+1,0);
        else c.gemm(true,false,v,count,D,w,h,logits);
        if(c.width==8)objective<8,false><<<count,256,0,s>>>(logits,i,n,a,c.y,c.prefix,p,losses,dp,da,g8,lambda);
        else if(a.fp8)objective<1,true><<<count,256,0,s>>>(logits,i,n,a,c.y,c.prefix,p,losses,dp,da,g8,lambda);
        else objective<1,false><<<count,256,0,s>>>(logits,i,n,a,c.y,c.prefix,p,losses,dp,da,g8,lambda);
        if(a.fp8){
            product(c,D,count,V,wq.trans,V,g8,V,dh+i*D,wq.scales+1,hq.scales+2,1);
            transpose<<<dim3(V/32,count/32),dim3(32,8),0,s>>>(g8,gt,count,V);
            product(c,D,V,count,hq.trans+i,n,gt,count,i?part:dw,hq.scales+1,hq.scales+2,2);
            if(i)vector_add<<<divup(V*D),256,0,s>>>(dw,part,V*D);
        }else{
            c.gemm(false,false,D,count,v,w,logits,dh+i*D);
            c.gemm(false,true,D,v,count,h,logits,dw,true,i?1.f:0.f);
        }
    }
    send_grad<<<v,D,0,s>>>(head.g,dw,a.candidates,a.outer,v);
    measure_loss<<<divup(n),256,0,s>>>(losses,n,a.metrics,a.outer/n);
    if(a.outer!=1.f)dscale<<<n,D,0,s>>>(dh,a.outer,n*D);
    if(c.width==1)pointer_back(c,p,dp,da,dh);
    return dh;
}
// Row/column factors receive gradients from the unscaled core gradient.
// Only then may we overwrite it for the optimizer and global clipping.
__global__ void factor_rows(float* g,const float* core,const float* r,const float* c,float* dr,int rows,int cols){
    int i=blockIdx.x,base=i*cols;
    float dot=0;
    for(int j=threadIdx.x;j<cols;j+=blockDim.x)dot+=g[base+j]*core[base+j]*(1.f+c[(i/rows)*cols+j]);
    float v=total(dot);if(!threadIdx.x)dr[i]=v;
}
__global__ void factor_cols(float* g,const float* core,const float* r,const float* c,float* dc,int rows,int cols){
    int j=blockIdx.x*blockDim.x+threadIdx.x,k=blockIdx.z;
    if(j>=cols)return;
    float dot=0,alpha=1+c[k*cols+j];
    for(int i=blockIdx.y;i<rows;i+=gridDim.y){
        int p=k*rows+i,t=p*cols+j;
        dot+=g[t]*core[t]*(1+r[p]);g[t]*=(1+r[p])*alpha;
    }
    atomicAdd(dc+k*cols+j,dot);
}
inline void pull_back(Context& c){
    for(auto* w:c.p.ordered)if(w->row){
        auto& a=*w;
        factor_rows<<<a.r*a.groups,128,0,c.s>>>(a.g,a.w,a.row->w,a.col->w,a.row->g,a.r,a.c);
        dim3 dims(divup(a.c,64),std::min(a.r,std::max(4,1024/a.groups)),a.groups);
        factor_cols<<<dims,64,0,c.s>>>(a.g,a.w,a.row->w,a.col->w,a.col->g,a.r,a.c);
    }
}
} // namespace first
