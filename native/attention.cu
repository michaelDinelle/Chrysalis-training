// CUDA adapter for Dao-AILab FlashAttention v2.8.3 (BSD-3-Clause).
// Only causal variable-length BF16 kernels are instantiated. No dropout or KV cache.
#include "attention.h"
#include <cuda.h>
#include <memory>
#include <map>
#include <mutex>
#include <vector>
#include <cstdio>

// One workspace per device and stream. New buckets can grow its physical
// backing without invalidating pointers in previously captured CUDA graphs.
namespace {
struct Scratch {
    static constexpr size_t cap = size_t(2) << 30;
    CUdeviceptr base=0;
    size_t mapped=0;
    std::vector<size_t> blocks;

    ~Scratch() {
        for (auto it=blocks.rbegin();it!=blocks.rend();++it){
            mapped-=*it;
            cuMemUnmap(base+mapped,*it);
        }
        if(base)cuMemAddressFree(base,cap);
    }
    static bool ok(CUresult rc) {
        if(rc==CUDA_SUCCESS)return true;
        const char* why=nullptr;
        cuGetErrorString(rc,&why);
        fprintf(stderr,"attention scratch: %s\n",why?why:"CUDA driver error");
        return false;
    }
    bool grow(int device,size_t bytes) {
        if(bytes<=mapped)return true;
        if(bytes>cap){fprintf(stderr,"attention scratch exceeds %zu bytes, use smaller length buckets\n",cap);return false;}
        CUmemAllocationProp prop{};
        prop.type=CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type=CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id=device;
        size_t gran=0;
        if(!ok(cuMemGetAllocationGranularity(&gran,&prop,CU_MEM_ALLOC_GRANULARITY_MINIMUM)))return false;
        size_t add=((bytes-mapped+gran-1)/gran)*gran;
        if(!base && !ok(cuMemAddressReserve(&base,cap,0,0,0)))return false;
        CUmemGenericAllocationHandle handle;
        if(!ok(cuMemCreate(&handle,add,&prop,0)))return false;
        CUresult err=cuMemMap(base+mapped,add,0,handle,0);
        cuMemRelease(handle);
        if(!ok(err))return false;
        CUmemAccessDesc desc{};
        desc.location=prop.location;desc.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if(!ok(cuMemSetAccess(base+mapped,add,&desc,1))){cuMemUnmap(base+mapped,add);return false;}
        blocks.push_back(add);mapped+=add;
        return true;
    }
};
std::shared_ptr<Scratch> pool(cudaStream_t stream,size_t bytes) {
    int device;
    if(cudaGetDevice(&device)!=cudaSuccess)return {};
    static std::mutex m;
    static std::map<std::pair<int,cudaStream_t>,std::weak_ptr<Scratch>> cache;
    std::lock_guard<std::mutex> lock(m);
    auto& slot=cache[{device,stream}];
    auto p=slot.lock();
    if(!p)p=std::make_shared<Scratch>();
    if(!p->grow(device,bytes))return {};
    slot=p;
    return p;
}
}

#include <cuda_bf16.h>
#include <cmath>
#include <new>
#ifdef CH_V1_ATTENTION
#define UNFUSE_FMA
#endif
#include "flash.h"
#include "flash_fwd_kernel.h"
#include "flash_bwd_preprocess_kernel.h"
#include "flash_bwd_kernel.h"

using P = flash::Flash_bwd_params;
using B16 = cutlass::bfloat16_t;
using B64 = Flash_bwd_kernel_traits<64,64,128,8,2,4,4,true,false,B16>;
using B128 = Flash_bwd_kernel_traits<128,64,64,8,4,2,2,true,false,B16>;
using F64 = Flash_fwd_kernel_traits<64,128,128,4,false,false,B16>;
// Key tile width changes online softmax rounding. Preserve each
// original trajectory's kernel organization.
#ifdef CH_V1_ATTENTION
using F128 = Flash_fwd_kernel_traits<128,128,64,4,false,false,B16>;
#else
using F128 = Flash_fwd_kernel_traits<128,128,32,4,false,false,B16>;
#endif
template<class T> __global__ void forward_flash(__grid_constant__ const flash::Flash_fwd_params p) {
    flash::compute_attn<T,false,true,false,false,false,true,false,false>(p);
}
template<class T> __global__ void dot_clear(__grid_constant__ const P p) {
    flash::compute_dot_do_o<true,T>(p);
}
template<class T> __global__ void backward_flash(__grid_constant__ const P p) {
    flash::compute_dq_dk_dv_seqk_parallel<T,false,true,false,false,false,true,false>(p);
}
template<class T> __global__ void finish_grad(__grid_constant__ const P p) {
    flash::convert_dQ<T>(p,1);
}
template<bool pack>
__global__ void lse_transpose(int n, int h, float* dst, const float* src) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    int f=i+n*blockIdx.y, t=i*h+blockIdx.y;
    if(pack) dst[t]=src[f]; else dst[f]=src[t];
}
__global__ void sum_heads(int n,int hk,int ratio,int d,__nv_bfloat16* dk,__nv_bfloat16* dv,
                          const __nv_bfloat16* k,const __nv_bfloat16* v) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*hk*d)return;
    int start=i/d*ratio*d+i%d;
    float x=0,y=0;
    for(int j=0;j<ratio;j++){x+=float(k[start+j*d]);y+=float(v[start+j*d]);}
    dk[i]=x;dv[i]=y;
}
struct Attention {
    P p{};
    cudaStream_t stream;
    std::shared_ptr<Scratch> scratch;
    size_t bytes;
    void io(const int* cu,const void* q,const void* k,const void* v,const void* o) {
        p.cu_seqlens_q=p.cu_seqlens_k=const_cast<int*>(cu);
        p.q_ptr=const_cast<void*>(q);p.k_ptr=const_cast<void*>(k);p.v_ptr=const_cast<void*>(v);
        p.o_ptr=const_cast<void*>(o);
    }
};
template<class F, class B>
static bool configure(){
    return cudaFuncSetAttribute(forward_flash<F>,cudaFuncAttributeMaxDynamicSharedMemorySize,F::kSmemSize)==cudaSuccess &&
           cudaFuncSetAttribute(backward_flash<B>,cudaFuncAttributeMaxDynamicSharedMemorySize,B::kSmemSize1colblock)==cudaSuccess &&
           cudaFuncSetAttribute(finish_grad<B>,cudaFuncAttributeMaxDynamicSharedMemorySize,B::kSmemdQSize)==cudaSuccess;
}
Attention* attention_create(int n,int b,int s,int h,int hk,int d,float scale,cudaStream_t stream) {
    if(n<1||b<1||s<1||h<1||hk<1||h%hk||(d!=64 && d!=128)||b>65535||h>65535||
       s>INT32_MAX-127||size_t(n)*h*d>INT32_MAX||size_t(s)*b<n||!std::isfinite(scale))return nullptr;
    if(!(d==64?configure<F64,B64>():configure<F128,B128>()))return nullptr;
    auto* a=new(std::nothrow) Attention(); if(!a)return nullptr;
    auto& p=a->p; a->stream=stream;
    p.b=b;p.h=h;p.h_k=hk;p.h_h_k_ratio=h/hk;p.d=p.d_rounded=d;p.total_q=n;
    p.seqlen_q=p.seqlen_k=s;p.seqlen_q_rounded=p.seqlen_k_rounded=(s+127)&~127;
    p.q_head_stride=p.k_head_stride=p.v_head_stride=p.o_head_stride=d;
    p.dq_head_stride=p.dk_head_stride=p.dv_head_stride=p.do_head_stride=d;
    p.q_row_stride=p.o_row_stride=p.dq_row_stride=p.do_row_stride=p.dk_row_stride=p.dv_row_stride=h*d;
    p.k_row_stride=p.v_row_stride=hk*d;
    p.is_bf16=p.is_causal=p.unpadded_lse=p.is_seqlens_k_cumulative=true;
    p.window_size_left=s;p.window_size_right=0;
    p.scale_softmax=p.scale_softmax_rp_dropout=scale;p.scale_softmax_log2=scale*1.4426950408889634f;
    p.p_dropout=p.rp_dropout=1.f;p.p_dropout_in_uint8_t=255;
    // FA2 reserves 128 extra rows per sequence for block-aligned atomic dQ and delta.
    size_t expanded=(size_t(n)+128*b)*h, nval=size_t(n)*h;
    a->bytes=4*(expanded*(d+1)+nval+128+(hk==h?0:nval*d));
    a->scratch=pool(stream,a->bytes);
    if(!a->scratch){delete a;return nullptr;}
    p.dq_accum_ptr=reinterpret_cast<void*>(a->scratch->base);
    p.dsoftmax_sum=(float*)p.dq_accum_ptr+expanded*d;
    p.softmax_lse_ptr=(float*)p.dsoftmax_sum+expanded;
    if(hk!=h){
        p.dk_ptr=(float*)p.softmax_lse_ptr+nval+128;
        p.dv_ptr=(__nv_bfloat16*)p.dk_ptr+nval*d;
    }
    return a;
}
template<class T> void fwd(const P& p,cudaStream_t stream){
    dim3 grid((p.seqlen_q+T::kBlockM-1)/T::kBlockM,p.b,p.h);
    forward_flash<T><<<grid,T::kNThreads,T::kSmemSize,stream>>>(p);
}
template<class T> void bwd(const P& p,cudaStream_t stream){
    dim3 gm((p.seqlen_q+T::kBlockM-1)/T::kBlockM,p.b,p.h),gn((p.seqlen_k+T::kBlockN-1)/T::kBlockN,p.b,p.h);
    dot_clear<T><<<gm,T::kNThreads,0,stream>>>(p);
    backward_flash<T><<<gn,T::kNThreads,T::kSmemSize1colblock,stream>>>(p);
    finish_grad<T><<<gm,T::kNThreads,T::kSmemdQSize,stream>>>(p);
}
size_t attention_memory(const Attention* a){return a?a->bytes:0;}
void attention_destroy(Attention* a){delete a;}
int attention_fwd(Attention* a,const int* cu,const void* q,const void* k,const void* v,void* o,float* lse){
    a->io(cu,q,k,v,o);auto& p=a->p;
    if(p.d==64)fwd<F64>(p,a->stream);else fwd<F128>(p,a->stream);
    lse_transpose<true><<<dim3((p.total_q+255)/256,p.h),256,0,a->stream>>>
        (p.total_q,p.h,lse,(float*)p.softmax_lse_ptr);
    return cudaPeekAtLastError();
}
int attention_bwd(Attention* a,const int* cu,const void* q,const void* k,const void* v,const void* o,const float* lse,const void* dy,void* dq,void* dk,void* dv){
    a->io(cu,q,k,v,o);auto& p=a->p;p.do_ptr=const_cast<void*>(dy);p.dq_ptr=dq;
    if(p.h==p.h_k){p.dk_ptr=dk;p.dv_ptr=dv;}
    lse_transpose<false><<<dim3((p.total_q+255)/256,p.h),256,0,a->stream>>>
        (p.total_q,p.h,(float*)p.softmax_lse_ptr,lse);
    if(p.d==64)bwd<B64>(p,a->stream);else bwd<B128>(p,a->stream);
    if(p.h!=p.h_k)sum_heads<<<(p.total_q*p.h_k*p.d+255)/256,256,0,a->stream>>>
      (p.total_q,p.h_k,p.h_h_k_ratio,p.d,(__nv_bfloat16*)dk,(__nv_bfloat16*)dv,
       (const __nv_bfloat16*)p.dk_ptr,(const __nv_bfloat16*)p.dv_ptr);
    return cudaPeekAtLastError();
}
