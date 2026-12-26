#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include "optimizer.h"
using B=__nv_bfloat16;
using B2=__nv_bfloat162;
using std::string;
using std::vector;
using Stream=cudaStream_t;

static void fail_if(bool bad,const string& msg){ if(bad)throw std::runtime_error(msg); }
#define TRY(x) do{ auto rc_=(x); if(rc_) throw std::runtime_error(string(#x)+" returned "+std::to_string((int)rc_)+" at "+__FILE__+":"+std::to_string(__LINE__)); }while(0)
#define CU(x) do{ auto e_=(x); if(e_!=cudaSuccess) throw std::runtime_error(string(#x)+": "+cudaGetErrorString(e_)+" at "+__FILE__+":"+std::to_string(__LINE__)); }while(0)
static string env(const char* k,const char* fallback=""){const char *v=getenv(k);return v&&*v?v:fallback;}
static int en(const char* k,int d,int lo,int hi){
    auto v=env(k);if(v.empty())return d;
    size_t n=0;long val=std::stol(v,&n);
    fail_if(n!=v.size()||val<lo||val>hi,string("bad ")+k);return int(val);
}
static float ef(const char* k,float d,float lo,float hi){
    auto v=env(k);if(v.empty())return d;
    size_t n=0;float val=std::stof(v,&n);
    fail_if(n!=v.size()||!std::isfinite(val)||val<lo||val>hi,string("bad ")+k);return val;
}
static int bucket(int n,int lo=1){while(lo<n)lo*=2;return lo;}
static int blocks(int n,int b=256){return (n+b-1)/b;}

struct Arena {
    vector<void*> ptrs;
    size_t bytes=0;
    template<class T> T* get(size_t n){
        if(!n)return nullptr;
        T* p=nullptr;CU(cudaMalloc(&p,sizeof(T)*n));
        bytes+=sizeof(T)*n;ptrs.push_back(p);return p;
    }
    ~Arena(){for(auto p:ptrs)cudaFree(p);}
};
struct Mat {
    int r,c,kind;
    size_t off;
    float sigma,lr,decay;
    B *w=nullptr;
    float *master=nullptr,*grad=nullptr;
    int count() const {return r*c;}
};

__device__ unsigned mix32(unsigned u){
    u^=u>>16;u*=0x7feb352d;u^=u>>15;u*=0x846ca68b;return u^(u>>16);
}
__global__ void init_w(B* w,float* master,int n,float sigma,unsigned seed){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n){
        float v=(float(mix32(seed+i)>>8)*(1.f/8388608.f)-1.f)*1.7320508f*sigma;
        if(master)master[i]=v;
        w[i]=B(v);
    }
}
__global__ void cast_w(B* out,const float* x,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=B(x[i]);
}
__global__ void blend_w(float* acc,const float *v,int n,float a,float b){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)acc[i]=a*acc[i]+b*v[i];
}
struct Blas {
    cublasHandle_t h=nullptr;
    void init(Arena& arena,Stream s){
        TRY(cublasCreate(&h));TRY(cublasSetStream(h,s));
        size_t bytes=32u<<20;
        TRY(cublasSetWorkspace(h,arena.get<char>(bytes),bytes));
    }
    void gemm(bool ta,bool tb,int m,int n,int k,const B* a,const B* b,void* out,
              bool fp32=false,float beta=0.f,float alpha=1.f){
        TRY(cublasGemmEx(h,ta?CUBLAS_OP_T:CUBLAS_OP_N,tb?CUBLAS_OP_T:CUBLAS_OP_N,
              m,n,k,&alpha,a,CUDA_R_16BF,ta?k:m,b,CUDA_R_16BF,tb?n:k,&beta,
              out,fp32?CUDA_R_32F:CUDA_R_16BF,m,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    void lin(int n,const Mat& a,const B* x,B* out){
        gemm(1,0,a.r,n,a.c,a.w,x,out);
    }
    void back(int n,const Mat& a,const B* x,const B* dy,B* dx){
        gemm(0,1,a.c,a.r,n,x,dy,a.grad,true,1);
        gemm(0,0,a.c,n,a.r,a.w,dy,dx);
    }
    ~Blas(){if(h)cublasDestroy(h);}
};
__device__ __forceinline__ float warpsum(float x){
    #pragma unroll
    for(int i=16;i;i>>=1)x+=__shfl_xor_sync(0xffffffff,x,i);
    return x;
}
__device__ __forceinline__ float sq(float2 z){return z.x*z.x+z.y*z.y;}
__device__ __forceinline__ float dot(float2 a,float2 b){return a.x*b.x+a.y*b.y;}
__device__ __forceinline__ float2 get2(const B* p,int i){
    return __bfloat1622float2(reinterpret_cast<const B2*>(p)[i]);
}
__device__ __forceinline__ void put2(B* p,int i,float x,float y){
    reinterpret_cast<B2*>(p)[i]=__floats2bfloat162_rn(x,y);
}

__global__ void add_b(const B* a,const B* b,B* y,int n,float s=1.f){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(2*j>=n)return;
    float2 x=get2(a,j),u=get2(b,j); put2(y,j,x.x+s*u.x,x.y+s*u.y);
}
template<int D,bool Back>
__global__ void rms_warp(const B* x,const B* dy,const B* skip,B* out,int n){
    int row=(blockIdx.x*blockDim.x+threadIdx.x)/32;if(row>=n)return;
    constexpr int K=D/64; int j=row*(D/2)+threadIdx.x%32;
    float ss=0,dotx=0;
    float2 a[K],b[K];
    #pragma unroll
    for(int i=0;i<K;i++){
        a[i]=get2(x,j+32*i);ss+=sq(a[i]);
        if(Back){ b[i]=get2(dy,j+32*i);dotx+=dot(a[i],b[i]); }
    }
    float inv=rsqrtf(warpsum(ss)/D+1e-6f);
    float corr=Back?warpsum(dotx)*inv*inv/D:0.f;
    #pragma unroll
    for(int i=0;i<K;i++){
        int t=j+32*i;
        if(Back){
            float2 r=skip?get2(skip,t):make_float2(0,0);
            put2(out,t,r.x+inv*(b[i].x-a[i].x*corr),r.y+inv*(b[i].y-a[i].y*corr));
        } else put2(out,t,inv*a[i].x,inv*a[i].y);
    }
}

static void rms(Stream s,int n,int d,const B* x,B* out,const B* dy=nullptr,const B* skip=nullptr){
    #define RM(D) case D: if(dy)rms_warp<D,true><<<blocks(n,8),256,0,s>>>(x,dy,skip,out,n);else rms_warp<D,false><<<blocks(n,8),256,0,s>>>(x,0,0,out,n);break
    switch(d){RM(128);RM(192);RM(256);RM(320);RM(384);RM(448);RM(512);RM(640);RM(768);RM(1024);
              default:throw std::runtime_error("unsupported model width");}
    #undef RM
}
__global__ void make_rope(float2* rope,int count,int hd,float theta){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=count)return;
    float angle=(j/(hd/2))*powf(theta,-float(j%(hd/2))/(hd/2));
    float sn,cs;sincosf(angle,&sn,&cs);rope[j]=make_float2(cs,sn);
}
// Split QKV, normalize Q and K, then rotate. Reverse the rotation before the RMS Jacobian.
// The separated predictor projects Q alone. Its K/V view strides across
// all prediction layers' projections of the final state, [n,p,2,h,hd].
template<int HD,bool Back,bool Cross>
__global__ void split_qkv(const B* raw,const B* g,int n,int heads,const int* pos,const float2* rope,B* out,
                          const B* kv,B* dkv,int predictors,bool accumulate){
    int id=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(id>=n*heads*3)return;
    int kind=id/(n*heads), src=id%(n*heads), r=src/heads, h=src%heads;
    const int lane=threadIdx.x%32;
    int a=((r*3+kind)*heads+h)*(HD/2)+lane,b=id*(HD/2)+lane;
    if constexpr(Cross){
        if(kind){
            a=((r*predictors*2+kind-1)*heads+h)*(HD/2)+lane;
            raw=kv;
            if constexpr(Back)out=dkv;
        } else a=src*(HD/2)+lane;
    }
    constexpr int K=HD/64;
    if(kind==2){
        #pragma unroll
        for(int i=0;i<K;i++){
            if constexpr(Back){
                B2 z=reinterpret_cast<const B2*>(g)[b+i*32];
                B2& v=reinterpret_cast<B2*>(out)[a+i*32];
                v=Cross&&accumulate?__hadd2(v,z):z;
            }else reinterpret_cast<B2*>(out)[b+i*32]=reinterpret_cast<const B2*>(raw)[a+i*32];
        }
        return;
    }
    float2 x[K], y[K]; float ss=0,co=0;
    #pragma unroll
    for(int i=0;i<K;i++){
        int t=i*32;
        x[i]=get2(raw,a+t);ss+=sq(x[i]);
        float2 c=rope[pos[r]*(HD/2)+lane+t];
        float2 v=Back?get2(g,b+t):x[i];
        if(Back)c.y=-c.y;
        y[i]=make_float2(c.x*v.x-c.y*v.y,c.x*v.y+c.y*v.x);
        if(Back)co+=dot(y[i],x[i]);
    }
    float inv=rsqrtf(warpsum(ss)/HD+1e-6f);
    float corr=Back?warpsum(co)*inv*inv/HD:0;
    #pragma unroll
    for(int i=0;i<K;i++){
        int ix=(Back?a:b)+32*i;
        float2 sum=(Cross&&Back&&kind&&accumulate)?get2(out,ix):make_float2(0,0);
        put2(out,ix,sum.x+inv*(y[i].x-corr*x[i].x),sum.y+inv*(y[i].y-corr*x[i].y));
    }
}
static void qkv(Stream s,int n,int d,int hd,const B* raw,const B* grad,const int* pos,const float2* rope,B* out,
                const B* kv=nullptr,B* dkv=nullptr,int predictors=0,bool accumulate=false){
    int h=d/hd;
    #define Q(H,BACK,CROSS) split_qkv<H,BACK,CROSS><<<blocks(n*h*3,8),256,0,s>>>(raw,grad,n,h,pos,rope,out,kv,dkv,predictors,accumulate)
    #define ROUTE(H) if(kv){if(grad){Q(H,true,true);}else{Q(H,false,true);}}else{if(grad){Q(H,true,false);}else{Q(H,false,false);}}
    if(hd==64){ROUTE(64);}else{ROUTE(128);}
    #undef ROUTE
    #undef Q
}
