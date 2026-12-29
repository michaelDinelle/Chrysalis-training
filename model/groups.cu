// Dropless token-routed BF16 experts, including training, evaluation and decode.
// All launch dimensions depend on static geometry; routing and GEMM shapes stay
// on device. The CUTLASS device-only visitor skips unselected experts entirely.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cutlass/cutlass.h>
#include <cutlass/device_kernel.h>
#include <cutlass/gemm/device/gemm_grouped.h>
#include <cutlass/gemm/kernel/default_gemm_grouped.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <stdexcept>
#include <algorithm>
#include <string>

namespace first {
using bf=__nv_bfloat16;
namespace {
using c16=cutlass::bfloat16_t;
using RM=cutlass::layout::RowMajor;
using CM=cutlass::layout::ColumnMajor;
using namespace cutlass::gemm;
constexpr int MAX=128,TH=256;
struct MNK {int m,n,k;};
static_assert(sizeof(MNK)==sizeof(GemmCoord));
static_assert(sizeof(bf)==sizeof(c16));
struct Problem {
    MNK dims[MAX];
    c16* a[MAX];c16* b[MAX];void* c[MAX];
    int64_t lda[MAX],ldb[MAX],ldc[MAX];
};
using WarpMMA=GemmShape<16,8,16>;
#ifndef MOE_FWD_M
#define MOE_FWD_M 64
#define MOE_FWD_N 128
#define MOE_STAGES 3
#define MOE_GRAD_M 64
#define MOE_GRAD_N 64
#endif
template<bool Dx,bool Dw>
struct Group {
    using T=std::conditional_t<Dw,float,c16>;
    using TA=std::conditional_t<Dw,CM,RM>;
    using TB=std::conditional_t<Dx||Dw,RM,CM>;
    static constexpr int M=Dw?MOE_GRAD_M:MOE_FWD_M;
    static constexpr int N=Dw?MOE_GRAD_N:MOE_FWD_N;
    using Out=cutlass::epilogue::thread::LinearCombination<T,16/sizeof(T),float,float>;
    using K=typename kernel::DefaultGemmGrouped<
        c16,TA,cutlass::ComplexTransform::kNone,8,
        c16,TB,cutlass::ComplexTransform::kNone,8,
        T,RM,float,cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,
        GemmShape<M,N,32>,GemmShape<M/2,N/2,32>,WarpMMA,Out,
        threadblock::GemmIdentityThreadblockSwizzle<>,Dw?4:MOE_STAGES>::GemmKernel;
    static constexpr int smem=int(sizeof(typename K::SharedStorage));
    static int prepare(){
        int dev=0,sm=0,waves=0;
        if(cudaGetDevice(&dev)!=cudaSuccess ||
           cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,dev)!=cudaSuccess ||
           cudaFuncSetAttribute(cutlass::Kernel<K>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem)!=cudaSuccess ||
           cudaOccupancyMaxActiveBlocksPerMultiprocessor(&waves,cutlass::Kernel<K>,K::kThreadCount,smem)!=cudaSuccess ||
           waves==0)throw std::runtime_error("MoE grouped GEMM unavailable");
        return sm*waves;
    }
    static void run(Problem& p,int e,int ctas,cudaStream_t s){
        typename K::Arguments a(reinterpret_cast<GemmCoord*>(p.dims),e,ctas,{1.f,0.f},
            p.a,p.b,(T**)p.c,(T**)p.c,p.lda,p.ldb,p.ldc,p.ldc);
        typename K::Params params(a);
        cutlass::Kernel<K><<<ctas,K::kThreadCount,smem,s>>>(params);
    }
};
using Forward=Group<false,false>;
using DataGrad=Group<true,false>;
using WeightGrad=Group<false,true>;

__device__ void problem(Problem& p,int e,int m,int n,int k,
                         const bf* a,const bf* b,void* dest,int lda,int ldb){
    p.dims[e]={m,n,k};p.a[e]=(c16*)a;p.b[e]=(c16*)b;p.c[e]=dest;
    p.lda[e]=lda;p.ldb[e]=ldb;p.ldc[e]=n;
}

__global__ void arrange(Problem* p,const int* off,const bf* x,const bf* w,void* out,int n,int d,int mode){
    int e=threadIdx.x,first=off[e],count=off[e+1]-first;
    if(mode==2)problem(*p,e,count?n:0,d,count,w+first*n,x+first*d,(float*)out+e*n*d,n,d);
    else problem(*p,e,count,n,d,x+first*d,w+e*n*d,(bf*)out+first*n,d,mode?n:d);
}
}
size_t grouped_bytes(){return sizeof(Problem);}
void grouped(cudaStream_t s,void* plan,const int* off,const bf* x,const bf* w,void* out,int n,int d,int mode){
    static const int sizes[]={Forward::prepare(),DataGrad::prepare(),WeightGrad::prepare()};
    if(!plan)return;
    Problem* p=(Problem*)plan;
    arrange<<<1,128,0,s>>>(p,off,x,w,out,n,d,mode);
    if(mode==0)Forward::run(*p,128,sizes[0],s);
    if(mode==1)DataGrad::run(*p,128,sizes[1],s);
    if(mode==2)WeightGrad::run(*p,128,sizes[2],s);
}
}
