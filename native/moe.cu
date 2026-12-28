// Dropless token-routed BF16 experts, including training, evaluation and decode.
// All launch dimensions depend on static geometry; routing and GEMM shapes stay
// on device. The CUTLASS device-only visitor skips unselected experts entirely.
#include "moe.h"
#include <cuda_runtime.h>
#include <cutlass/cutlass.h>
#include <cutlass/device_kernel.h>
#include <cutlass/gemm/device/gemm_grouped.h>
#include <cutlass/gemm/kernel/default_gemm_grouped.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <stdexcept>
#include <algorithm>
#include <string>

namespace moe {
namespace {
using c16=cutlass::bfloat16_t;
using RM=cutlass::layout::RowMajor;
using CM=cutlass::layout::ColumnMajor;
using namespace cutlass::gemm;
constexpr int MAX=16,TH=256;
struct MNK {int m,n,k;};
static_assert(sizeof(MNK)==sizeof(GemmCoord));
static_assert(sizeof(bf)==sizeof(c16));
struct Problem {
    MNK dims[MAX];
    c16* a[MAX];c16* b[MAX];void* c[MAX];
    int64_t lda[MAX],ldb[MAX],ldc[MAX];
};
enum Jobs { UP,DOWN,DOWN_DW,DOWN_DX,UP_DW,UP_DX,JOBS };
struct Layout {
    int begin[MAX+1];        // token offsets of the individual GEMMs
    Problem job[JOBS];
};
using WarpMMA=GemmShape<16,8,16>;
#ifndef MOE_FWD_M
#define MOE_FWD_M 128
#define MOE_FWD_N 128
#define MOE_STAGES 2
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
        typename K::Arguments a(reinterpret_cast<GemmCoord*>(p.dims),e,ctas,{1.f,Dw?1.f:0.f},
            p.a,p.b,(T**)p.c,(T**)p.c,p.lda,p.ldb,p.ldc,p.ldc);
        typename K::Params params(a);
        cutlass::Kernel<K><<<ctas,K::kThreadCount,smem,s>>>(params);
    }
};
using Forward=Group<false,false>;
using DataGrad=Group<true,false>;
using WeightGrad=Group<false,true>;

struct Route {int expert,slot;float gate;};
struct Buffers {
    Layout* grid;
    Route *route;
    bf *xs,*ys,*score;
    int *bins;
    bf *dy,*df,*dx,*ds;
    size_t state_size,scratch_size;
    Buffers(Shape cfg,int n,int d,void* state,void* scratch) {
        auto alloc=[](uintptr_t &a,size_t bytes){uintptr_t p=a;a+=(bytes+255)&~size_t(255);return p;};
        uintptr_t a=(uintptr_t)state, b=(uintptr_t)scratch;
        size_t m=size_t(n)*cfg.top;
        grid=(Layout*)alloc(a,sizeof(Layout));
        route=(Route*)alloc(a,m*sizeof(Route));
        xs=(bf*)alloc(a,m*d*2);ys=(bf*)alloc(a,m*d*2);
        state_size=a-uintptr_t(state);
        bins=(int*)alloc(b,((n+31)/32)*cfg.top*cfg.experts*sizeof(int));
        score=(bf*)alloc(b,n*cfg.experts*2);
        dy=(bf*)alloc(b,m*d*2);
        dx=(bf*)alloc(b,m*d*2);
        df=(bf*)alloc(b,m*cfg.width*2);
        ds=(bf*)alloc(b,n*cfg.experts*2);
        scratch_size=b-uintptr_t(scratch);
    }
};
__device__ float warp_sum(float v){
    #pragma unroll
    for(int h=16;h;h>>=1)v+=__shfl_xor_sync(0xffffffff,v,h);
    return v;
}
__device__ float gate(float v){return 2.f/(1.f+__expf(-v));}
__device__ float2 pair(const bf* x,int j){
    return __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(x)[j]);
}
__device__ void setpair(bf* x,int j,float a,float b){
    reinterpret_cast<__nv_bfloat162*>(x)[j]=__floats2bfloat162_rn(a,b);
}
template<int E,int K,bool Pack>
__global__ void select(int n,const bf* score,const float* bias,Route* targets,int* bins){
    int t=blockIdx.x*TH+threadIdx.x,w=t/32,lane=t%32;
    if(w*32>=n)return;
    float s0=-INFINITY,s1=-INFINITY;
    int a=0,b=1;
    if(t<n){
        #pragma unroll
        for(int j=0;j<E;j++){
            float f=float(score[t*E+j])+bias[j];
            if(f>s0){s1=s0;b=a;s0=f;a=j;}
            else if(f>s1){s1=f;b=j;}
        }
    }
    const int batch=(n+31)/32*K;
    #pragma unroll
    for(int j=0;j<K;j++){
        int e=t<n?(j?b:a):E;
        int p=0;
        if constexpr(Pack){
            if(lane<E)bins[lane*batch+w*K+j]=0;
            unsigned matches=__match_any_sync(0xffffffff,e);
            p=__popc(matches&((1u<<lane)-1u));
            __syncwarp();
            if(!p&&e<E)bins[e*batch+w*K+j]=__popc(matches);
        }
        if(t<n)targets[t*K+j]={e,p,gate(float(score[t*E+e]))/K};
    }
}
// Each expert's input is a contiguous run of exactly its assigned rows. Inactive
// problems have M=0 even for dW, so their accumulated parameter gradient is untouched.
__device__ void problem(Problem& p,int e,int m,int n,int k,
                         const bf* a,const bf* b,void* dest,int lda,int ldb){
    p.dims[e]={m,n,k};p.a[e]=(c16*)a;p.b[e]=(c16*)b;p.c[e]=dest;
    p.lda[e]=lda;p.ldb[e]=ldb;p.ldc[e]=n;
}

__global__ void prefix(Buffers p, Shape c, int n, int d, Weights w, Batch batch,bool train){
    const int e=threadIdx.x>>5,lane=threadIdx.x&31,groups=(n+31)/32*c.top;
    __shared__ int start[MAX+1];
    int sum=0;
    for(int x=0;x<groups;x+=32){
        int i=x+lane;
        int v=i<groups?p.bins[e*groups+i]:0;
        int z=v;
        #pragma unroll
        for(int t=1;t<32;t*=2){
            int a=__shfl_up_sync(0xffffffff,z,t);
            if(lane>=t)z+=a;
        }
        if(i<groups)p.bins[e*groups+i]=sum+z-v;
        sum+=__shfl_sync(0xffffffff,z,31);
    }
    if(!lane)start[e]=sum;
    __syncthreads();
    if(!threadIdx.x){
        int b=0;
        for(int j=0;j<c.experts;j++){int x=start[j];start[j]=b;b+=x;}
        start[c.experts]=b;
    }
    __syncthreads();
    if(lane)return;
    int first=start[e],f=c.width,z=e*d*f;
    Layout* g=p.grid;g->begin[e]=first;
    if(!e)g->begin[c.experts]=n*c.top;
    problem(g->job[UP],e,sum,f,d,p.xs+first*d,w.up+z,batch.pre+first*f,d,d);
    problem(g->job[DOWN],e,sum,d,f,batch.act+first*f,w.down+z,p.ys+first*d,f,f);
    if(!train)return;
    problem(g->job[DOWN_DX],e,sum,f,d,p.dy+first*d,w.down+z,p.df+first*f,d,f);
    problem(g->job[DOWN_DW],e,sum?d:0,f,sum,p.dy+first*d,batch.act+first*f,w.dv+z,d,f);
    problem(g->job[UP_DX],e,sum,d,f,p.df+first*f,w.up+z,p.dx+first*d,f,d);
    problem(g->job[UP_DW],e,sum?f:0,d,sum,p.df+first*f,p.xs+first*d,w.du+z,f,d);
}
template<int K>
__global__ void pack(const bf* x,Buffers p,int n,int d){
    int a=(blockIdx.x*TH+threadIdx.x)/32, lane=threadIdx.x%32;
    if(a>=n*K)return;
    Route r=p.route[a];
    int idx=r.slot+p.grid->begin[r.expert]+p.bins[r.expert*((n+31)/32*K)+(a/K/32)*K+a%K];
    __syncwarp();
    if(!lane)p.route[a].slot=idx;
    for(int j=lane;j<d/8;j+=32)
        ((uint4*)p.xs)[idx*(d/8)+j]=((const uint4*)x)[(a/K)*(d/8)+j];
}
__global__ void relu(bf* act,const bf* pre,int n,bool gradient){
    int i=blockIdx.x*TH+threadIdx.x;
    if(i>=n/2)return;
    float2 x=pair(pre,i);
    x.x=fmaxf(x.x,0);x.y=fmaxf(x.y,0);
    if(gradient){
        float2 d=pair(act,i);
        setpair(act,i,2*x.x*d.x,2*x.y*d.y);
    }else setpair(act,i,x.x*x.x,x.y*x.y);
}
template<int K>
__global__ void combine(Buffers p,bf* out,int n,int d,bool grad){
    int i=blockIdx.x*TH+threadIdx.x;
    if(i>=n*d/2)return;
    int t=i/(d/2),j=i%(d/2);
    float2 x=grad?pair(out,i):make_float2(0,0);
    #pragma unroll
    for(int r=0;r<K;r++){
        Route q=p.route[t*K+r];
        float2 y=pair(grad?p.dx:p.ys,q.slot*(d/2)+j);
        float k=grad?1.f:q.gate;
        x.x+=k*y.x;x.y+=k*y.y;
    }
    setpair(out,i,x.x,x.y);
}

// Hard selection uses only the local hidden state and the previous update's
// bias. The active sigmoid(s) supply a differentiable gate to the router.
template<int K>
__global__ void route_grad(Buffers p,const bf* dy,int n,int d,int experts){
    int t=(blockIdx.x*TH+threadIdx.x)/32,lane=threadIdx.x%32;
    if(t>=n)return;
    if(lane<experts)p.ds[t*experts+lane]=bf(0);
    __syncwarp();
    #pragma unroll
    for(int j=0;j<K;j++){
        Route r=p.route[t*K+j];
        float sum=0.f;
        for(int i=lane;i<d/2;i+=32){
            int u=r.slot*(d/2)+i;
            float2 g=pair(dy,t*(d/2)+i),v=pair(p.ys,u);
            sum+=g.x*v.x+g.y*v.y;
            setpair(p.dy,u,g.x*r.gate,g.y*r.gate);
        }
        sum=warp_sum(sum);
        if(!lane)p.ds[t*experts+r.expert]=bf(sum*r.gate*(1.f-.5f*K*r.gate));
    }
}
// Feedback is a separate optimizer signal, never a batch-dependent forward
// adjustment. The global all-reduce happens before Adam changes any bias.
__global__ void balance(Layout* grid,int e,int k,int n,float* db,float inv_local){
    int i=threadIdx.x;
    if(i<e){
        float count=float(grid->begin[i+1]-grid->begin[i]);
        db[i]+=.01f*inv_local*(count/k-float(n)/e);
    }
}
void gemm(cublasHandle_t h,bool at,bool bt,int m,int n,int k,const bf* a,const bf* b,void* z,bool add=false){
    float one=1.f,beta=add?1.f:0.f;
    auto status=cublasGemmEx(h,at?CUBLAS_OP_T:CUBLAS_OP_N,bt?CUBLAS_OP_T:CUBLAS_OP_N,
            m,n,k,&one,a,CUDA_R_16BF,at?k:m,b,CUDA_R_16BF,bt?n:k,&beta,z,
            add?CUDA_R_32F:CUDA_R_16BF,m,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if(status)throw std::runtime_error("MoE router GEMM "+std::to_string(int(status)));
}
// Use the same ordered BF16 tensor-core reduction as the grouped CUTLASS
// FFN. Four rows per warp keep enough resident warps for a single token.
__device__ inline float one_row(const bf* input,const bf* weight,int k) {
    int t=threadIdx.x&3;
    const auto *w=(const unsigned*)weight+t, *x=(const unsigned*)input+t;
    float a=0,b=0,c=0,d=0;
    #pragma unroll 4
    for(int j=0;j<k/2;j+=8){
        unsigned lo=w[j],hi=w[j+4];
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%4,%5,%5}, {%6,%7}, {%0,%1,%2,%3};"
                     : "+f"(a),"+f"(b),"+f"(c),"+f"(d)
                     : "r"(lo),"r"(hi),"r"(x[j]),"r"(x[j+4]));
    }
    return float(bf(a));
}
template<int K>
__global__ void decode(const bf* input,const bf* w,bf* out,const Route* route,int rows,int m,int k){
    int row=((blockIdx.x*TH+threadIdx.x)/32)*4+(threadIdx.x%16)/4;
    if(row>=rows*m)return;
    int c=row%m,t=row/m;
    if constexpr(K==0){ float v=one_row(input+t*k,w+c*k,k); if(!(threadIdx.x&19))out[row]=bf(v);return; }
    float total=0;
    #pragma unroll
    for(int j=0;j<K;j++){
        int r=t*K+j;
        Route q=route[r];
        total+=one_row(input+r*k,w+(q.expert*m+c)*k,k)*q.gate;
    }
    if(!(threadIdx.x&19))out[row]=bf(total);
}
void check(bool ok){if(!ok)throw std::runtime_error("invalid sparse FFN request");}

// For very short queries, a CTA recomputes the tiny router projection in
// registers. The CTA reads just one expert's assigned output rows. Independently
// each CTA makes the same choice with the same BF16 inputs and reduction tree.
// One such tile publishes its choice to the second decode kernel.
__device__ __forceinline__ float gate_score(const bf* x,const bf* w,int d,int lane) {
    float y=0;
    for(int i=lane;i<d/2;i+=32){
        float2 a=pair(x,i),b=pair(w,i);
        y+=a.x*b.x+a.y*b.y;
    }
    return float(bf(warp_sum(y)));
}
template<int E>
__global__ void router(const bf* x,const bf* r,bf* z,int n,int d){
    int m=(blockIdx.x*TH+threadIdx.x)/32;
    if(m>=n*E)return;
    int t=m/E,lane=threadIdx.x%32;
    float y=gate_score(x+t*d,r+(m%E)*d,d,lane);
    if(!lane)z[m]=bf(y);
}

template<int E,int K>
__global__ void tiny(const bf* x,Weights w,Route* route,bf* act,int m,int d){
    constexpr int warps=TH/32;
    __shared__ float score[E];
    __shared__ int chosen[K];
    int t=blockIdx.y,lane=threadIdx.x%32,h=threadIdx.x/32;
    x+=t*d;
    #pragma unroll
    for(int e=h;e<E;e+=warps) {
        float y=gate_score(x,w.route+e*d,d,lane);
        if(!lane)score[e]=y;
    }
    __syncthreads();
    if(!threadIdx.x){
        int a=0,b=1;float ma=-INFINITY,mb=-INFINITY;
        #pragma unroll
        for(int e=0;e<E;e++) {
            float v=score[e]+w.bias[e];
            if(v>ma){mb=ma;b=a;ma=v;a=e;}
            else if(v>mb){mb=v;b=e;}
        }
        chosen[0]=a;
        if constexpr(K==2)chosen[1]=b;
        if(!blockIdx.x)for(int j=0;j<K;j++){
            int i=chosen[j];route[t*K+j]={i,0,gate(score[i])/K};
        }
    }
    __syncthreads();
    int row=(blockIdx.x*warps+h)*4+(lane%16)/4;
    int e=chosen[row/m];
    const bf* a=w.up+(e*m+row%m)*d;
    float v=fmaxf(0.f,one_row(x,a,d));
    if(!(lane&19))act[t*K*m+row]=bf(v*v);
}

template<int K>
void forward_k(cublasHandle_t h,cudaStream_t s,Scratch a,Shape c,int n,int d,Weights w,Batch b,
               const bf* x,bf* out,bool train){
    Buffers p(c,n,d,b.state,a.shared);
    int e=c.experts,f=c.width;
    int dim=(n+TH-1)/TH;
    if(!train&&n<=8){
        dim3 grid(f*K/(TH/8),n);
        if(e==8)tiny<8,K><<<grid,TH,0,s>>>(x,w,p.route,b.act,f,d);
        else tiny<16,K><<<grid,TH,0,s>>>(x,w,p.route,b.act,f,d);
        decode<K><<<(n*d+31)/32,TH,0,s>>>(b.act,w.down,out,p.route,n,d,f);
        return;
    }
    if(e==8)router<8><<<n,TH,0,s>>>(x,w.route,p.score,n,d);
    else router<16><<<2*n,TH,0,s>>>(x,w.route,p.score,n,d);
    if(e==8)select<8,K,true><<<dim,TH,0,s>>>(n,p.score,w.bias,p.route,p.bins);
    else select<16,K,true><<<dim,TH,0,s>>>(n,p.score,w.bias,p.route,p.bins);
    prefix<<<1,32*e,0,s>>>(p,c,n,d,w,b,train);
    pack<K><<<(n*K+7)/8,TH,0,s>>>(x,p,n,d);
    Forward::run(p.grid->job[UP],e,a.fwd_ctas,s);
    relu<<<(n*K*f/2+TH-1)/TH,TH,0,s>>>(b.act,b.pre,n*K*f,false);
    Forward::run(p.grid->job[DOWN],e,a.fwd_ctas,s);
    combine<K><<<(n*d/2+TH-1)/TH,TH,0,s>>>(p,out,n,d,false);
}
} // namespace

size_t state_bytes(Shape c,int n,int d){return Buffers(c,n,d,nullptr,nullptr).state_size;}
size_t shared_bytes(Shape c,int n,int d){return Buffers(c,n,d,nullptr,nullptr).scratch_size;}
void prepare(Scratch& w){
    w.fwd_ctas=Forward::prepare();
    w.dx_ctas=DataGrad::prepare();
    w.dw_ctas=WeightGrad::prepare();
}
void forward(cublasHandle_t h,cudaStream_t s,Scratch a,Shape c,int n,int d,Weights w,Batch b,
             const bf* x,bf* out,bool train){
    if(!c.experts){
        const int f=c.width;
        if(n==1&&!train)decode<0><<<(f+31)/32,TH,0,s>>>(x,w.up,b.pre,nullptr,1,f,d);else gemm(h,true,false,f,n,d,w.up,x,b.pre);
        relu<<<(n*f/2+TH-1)/TH,TH,0,s>>>(b.act,b.pre,n*f,false);
        if(n==1&&!train)decode<0><<<(d+31)/32,TH,0,s>>>(b.act,w.down,out,nullptr,1,d,f);else gemm(h,true,false,d,n,f,w.down,b.act,out);
        return;
    }
    check(c.valid()&&n>0&&n<=65536&&d>=64&&d%64==0&&a.shared&&a.fwd_ctas&&b.state&&b.pre&&b.act);
    if(c.top==1)forward_k<1>(h,s,a,c,n,d,w,b,x,out,train);
    else forward_k<2>(h,s,a,c,n,d,w,b,x,out,train);
}
void backward(cublasHandle_t h,cudaStream_t s,Scratch a,Shape c,int n,int d,Weights w,Batch b,
              const bf* x,const bf* dy,bf* dx,float inv_local){
    if(!c.experts){
        // dW consumes the last live activation. Reuse its storage for dHidden.
        const int f=c.width;
        gemm(h,false,true,f,d,n,b.act,dy,w.dv,true);
        gemm(h,false,false,f,n,d,w.down,dy,b.act);
        relu<<<(n*f/2+TH-1)/TH,TH,0,s>>>(b.act,b.pre,n*f,true);
        gemm(h,false,true,d,f,n,x,b.act,w.du,true);
        gemm(h,false,false,d,n,f,w.up,b.act,dx);
        return;
    }
    Buffers p(c,n,d,b.state,a.shared);
    int e=c.experts,f=c.width,k=c.top;
    balance<<<1,32,0,s>>>(p.grid,e,k,n,w.db,inv_local);
    if(k==1)route_grad<1><<<(n+7)/8,TH,0,s>>>(p,dy,n,d,e);
    else route_grad<2><<<(n+7)/8,TH,0,s>>>(p,dy,n,d,e);
    gemm(h,false,true,d,e,n,x,p.ds,w.dr,true);
    gemm(h,false,false,d,n,e,w.route,p.ds,dx);
    WeightGrad::run(p.grid->job[DOWN_DW],e,a.dw_ctas,s);
    DataGrad::run(p.grid->job[DOWN_DX],e,a.dx_ctas,s);
    relu<<<(n*k*f/2+TH-1)/TH,TH,0,s>>>(p.df,b.pre,n*k*f,true);
    WeightGrad::run(p.grid->job[UP_DW],e,a.dw_ctas,s);
    DataGrad::run(p.grid->job[UP_DX],e,a.dx_ctas,s);
    if(k==1)combine<1><<<(n*d/2+TH-1)/TH,TH,0,s>>>(p,dx,n,d,true);
    else combine<2><<<(n*d/2+TH-1)/TH,TH,0,s>>>(p,dx,n,d,true);
}
} // namespace moe
