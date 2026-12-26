#include "fp4.h"
#include <cublasLt.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using B = __nv_bfloat16;
using byte = unsigned char;
thread_local std::string last_error;
void require(bool ok,const char* msg) { if(!ok) throw std::runtime_error(msg); }
void check(cudaError_t e) { if(e) throw std::runtime_error(cudaGetErrorString(e)); }
void check(cublasStatus_t e) { if(e) throw std::runtime_error("cuBLASLt status "+std::to_string(int(e))); }

struct Range {unsigned x,w;float alpha,beta;};

// BF16 absolute values have the same ordering as their unsigned bit patterns.
__device__ __forceinline__ unsigned pairmax(unsigned a,unsigned b){
    unsigned c;
    asm("max.bf16x2 %0, %1, %2;":"=r"(c):"r"(a),"r"(b));
    return c;
}
__device__ __forceinline__ unsigned peak8(uint4 v) {
    unsigned p=pairmax(pairmax(v.x&0x7fff7fff,v.y&0x7fff7fff),
                       pairmax(v.z&0x7fff7fff,v.w&0x7fff7fff));
    return max(p>>16,p&65535u);
}
__global__ void bf16_peak(const uint4 *__restrict__ src,int vectors,unsigned *peak) {
    unsigned hi=0;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<vectors;i+=blockDim.x*gridDim.x)
        hi=max(hi,peak8(src[i]));
    __shared__ unsigned warp[8];
    hi=__reduce_max_sync(0xffffffff,hi);
    if(!(threadIdx.x&31))warp[threadIdx.x>>5]=hi;
    __syncthreads();
    if(threadIdx.x<32){
        hi=__reduce_max_sync(0xffffffff, threadIdx.x<8?warp[threadIdx.x]:0u);
        if(!threadIdx.x)atomicMax(peak,hi);
    }
}
__device__ __forceinline__ float hi_float(unsigned bf16) { return __uint_as_float(bf16<<16); }
__device__ __forceinline__ float global_scale(unsigned peak) {
    return fmaxf(hi_float(peak)*(1.f/(6.f*448.f)),0x1p-96f);
}
__device__ __forceinline__ unsigned quant8(uint4 v,float inv) {
    unsigned packed;
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__>=1000
    asm("{.reg .b8 a,b,c,d;\n"
        "cvt.rn.satfinite.e2m1x2.f32 a,%2,%1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b,%4,%3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 c,%6,%5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 d,%8,%7;\n"
        "mov.b32 %0,{a,b,c,d};}\n"
        :"=r"(packed)
        :"f"(hi_float(v.x)*inv),"f"(hi_float(v.x>>16)*inv),
         "f"(hi_float(v.y)*inv),"f"(hi_float(v.y>>16)*inv),
         "f"(hi_float(v.z)*inv),"f"(hi_float(v.z>>16)*inv),
         "f"(hi_float(v.w)*inv),"f"(hi_float(v.w>>16)*inv));
#else
    // Generic SM120 PTX cannot encode the direct conversion. E2M1 round-to-nearest
    // decomposes into three linear intervals and saturates at code 7.
    packed=0;
    const unsigned raw[]={v.x,v.y,v.z,v.w};
    #pragma unroll
    for(int j=0;j<8;++j) {
        float x=hi_float(raw[j/2]>>(16*(j&1)))*inv;
        float a=fabsf(x);
        float u=fminf(6.f,a)*(a<2.f?2.f:a<4.f?1.f:.5f);
        unsigned code=__float2uint_rn(u)+(a<2.f?0u:a<4.f?2u:4u);
        packed|=(code|((__float_as_uint(x)>>28)&8u))<<(4*j);
    }
#endif
    return packed;
}
struct Layout { int groups;unsigned reciprocal; };
__device__ __forceinline__ int scale_offset(unsigned group, Layout layout) {
    // 128x4 cuBLASLt UE4M3 tile: low five row bits, high two row bits, then K group.
    unsigned row=__umulhi(group,layout.reciprocal);
    row+=group-row*layout.groups>=layout.groups;
    unsigned col=group-row*layout.groups;
    return (row>>7)*(128*layout.groups)+(col>>2)*512+(row&31)*16+((row>>5)&3)*4+(col&3);
}

template<bool Dynamic,bool Weight>
__global__ void quantize(const uint4 *__restrict__ src,unsigned *__restrict__ q,byte *__restrict__ sf,
                         Layout layout,float scale,Range *range) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    uint4 val=src[i];
    unsigned p=peak8(val);
    float peak=hi_float(max(p,__shfl_xor_sync(0xffffffff,p,1)));
    if constexpr (Dynamic) {
        scale=global_scale(Weight?range->w:range->x);
        if(!Weight && !i){range->alpha=global_scale(range->w)*scale;range->beta=0;}
    }
    float block=fmaxf(peak*__frcp_rn(6.f*scale),0x1p-9f);
    __nv_fp8_e4m3 code(block);
    if(!(i&1))sf[scale_offset(i>>1,layout)]=code.__x;
    q[i]=quant8(val,__frcp_rn(float(code)*scale));
}

struct Matrix {
    byte *q=nullptr,*sf=nullptr;int vectors=0;
    size_t init(byte *at,int rows,int k){
        q=at;vectors=rows*k/8;sf=q+4*vectors;
        return size_t(vectors)*4+vectors/2;
    }
    template<bool Weight>
    void pack(const B *p,Layout layout,float scale,Range *range,cudaStream_t s) const {
        auto src=(const uint4*)p;
        if(scale==0){
            unsigned *amax=Weight?&range->w:&range->x;
            check(cudaMemsetAsync(amax,0,sizeof(unsigned),s));
            bf16_peak<<<std::min(1024,vectors/256),256,0,s>>>(src,vectors,amax);
            quantize<true,Weight><<<vectors/256,256,0,s>>>(src,(unsigned*)q,sf,layout,0,range);
        }else{
            quantize<false,Weight><<<vectors/256,256,0,s>>>(src,(unsigned*)q,sf,layout,scale,range);
        }
        check(cudaGetLastError());
    }
};
} // namespace

struct Fp4Plan {
    cublasLtHandle_t handle=nullptr;
    cublasLtMatmulDesc_t op=nullptr;
    cublasLtMatrixLayout_t a=nullptr,b=nullptr,c=nullptr;
    cublasLtMatmulPreference_t pref=nullptr;
    cublasLtMatmulHeuristicResult_t algos[16]{};
    int count=0,index=0;size_t bytes=0;
    Matrix x,w;
    byte *storage=nullptr;
    Range *range=nullptr;
    float xs=0,ws=0,alpha=0,beta=0;
    Layout layout{};
    bool packed=false;
    template<class T> void attr(cublasLtMatmulDescAttributes_t key,T value){
        check(cublasLtMatmulDescSetAttribute(op,key,&value,sizeof(value)));
    }
    void init(int n,int m,int k,float gx,float gw) {
        require(n>0&&m>0&&k>0&&!(n%128)&&!(m%128)&&!(k%64)&&
                int64_t(std::max(m,n))*k<=INT32_MAX,"unsupported NVFP4 shape");
        require((gx==0&&gw==0)||(gx>0&&gw>0&&std::isfinite(gx*gw)&&std::isfinite((1.f/gx)*(1.f/gw))),"invalid tensor scales");
        int device;cudaDeviceProp prop{};
        check(cudaGetDevice(&device));check(cudaGetDeviceProperties(&prop,device));
        require(prop.major>=10,"NVFP4 Tensor Cores required");
        layout={k/16,unsigned((1ULL<<32)/(k/16))};
        bytes=(size_t(n)+m)*(k/16)*9+sizeof(Range);
        check(cudaMalloc(&storage,bytes));
        // Matrices must be aligned, including the scales. Tensor storage is a multiple of 256.
        byte *at=storage;
        at+=x.init(at,n,k);
        at+=w.init(at,m,k);
        range=(Range*)at;
        if(gx!=0){ xs=1.f/gx;ws=1.f/gw;alpha=xs*ws; }
        check(cublasLtCreate(&handle));
        check(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
        attr(CUBLASLT_MATMUL_DESC_TRANSA,CUBLAS_OP_T);
        attr(CUBLASLT_MATMUL_DESC_TRANSB,CUBLAS_OP_N);
        attr(CUBLASLT_MATMUL_DESC_A_SCALE_MODE,CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
        attr(CUBLASLT_MATMUL_DESC_B_SCALE_MODE,CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
        attr(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,w.sf);
        attr(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,x.sf);
        if(!gx)attr(CUBLASLT_MATMUL_DESC_POINTER_MODE,CUBLASLT_POINTER_MODE_DEVICE);
        check(cublasLtMatrixLayoutCreate(&a,CUDA_R_4F_E2M1,k,m,k));
        check(cublasLtMatrixLayoutCreate(&b,CUDA_R_4F_E2M1,k,n,k));
        check(cublasLtMatrixLayoutCreate(&c,CUDA_R_16BF,m,n,m));
        check(cublasLtMatmulPreferenceCreate(&pref));
        check(cublasLtMatmulAlgoGetHeuristic(handle,op,a,b,c,c,pref,16,algos,&count));
        require(count>0&&algos[0].state==CUBLAS_STATUS_SUCCESS,"no cuBLASLt NVFP4 heuristic");
    }
    void multiply(B *y,cudaStream_t s){
        check(cublasLtMatmul(handle,op,xs?&alpha:&range->alpha,w.q,a,x.q,b,
                             xs?&beta:&range->beta,y,c,y,c,&algos[index].algo,nullptr,0,s));
    }
    ~Fp4Plan(){
        if(pref)cublasLtMatmulPreferenceDestroy(pref);
        if(c)cublasLtMatrixLayoutDestroy(c);
        if(b)cublasLtMatrixLayoutDestroy(b);
        if(a)cublasLtMatrixLayoutDestroy(a);
        if(op)cublasLtMatmulDescDestroy(op);
        if(handle)cublasLtDestroy(handle);
        if(storage)cudaFree(storage);
    }
};
Fp4Plan *fp4_create(int n,int m,int k,float x_gain,float w_gain) {
    try{auto p=std::make_unique<Fp4Plan>();p->init(n,m,k,x_gain,w_gain);return p.release();}
    catch(const std::exception &e){last_error=e.what();return nullptr;}
}
void fp4_destroy(Fp4Plan *p){delete p;}
size_t fp4_bytes(const Fp4Plan *p){return p?p->bytes:0;}
const char *fp4_error(){return last_error.c_str();}
int fp4_prepare(Fp4Plan *p,const B *w,cudaStream_t s){
    try {
        require(p&&w&&!(uintptr_t(w)&15),"invalid plan or weight alignment");
        p->w.pack<true>(w,p->layout,p->ws,p->range,s);
        p->packed=true;
        return 0;
    } catch(const std::exception &e){last_error=e.what();return -1;}
}
int fp4_forward(Fp4Plan *p,const B *x,B *y,cudaStream_t s) {
    try {
        require(p&&p->packed&&x&&y&&!((uintptr_t(x)|uintptr_t(y))&15),"prepare weight and align input/output");
        p->x.pack<false>(x,p->layout,p->xs,p->range,s);
        p->multiply(y,s);
        return 0;
    } catch(const std::exception &e){last_error=e.what();return -1;}
}
