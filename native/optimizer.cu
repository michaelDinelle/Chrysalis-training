// Single-stream CUDA optimizer. The step is capturable; no host reads of the clock.
// References: NorMuon (arXiv:2510.05491), Polar Express (arXiv:2505.16932),
// and the twin momentum and polynomial experiments of modded-nanogpt PR #360.
#include "optimizer.h"
#include <cublasLt.h>
#include <math_constants.h>
#include <algorithm>
#include <cmath>
#include <climits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace v3opt {
using bf = __nv_bfloat16;
constexpr int NT = 256, TILE = NT*8;
constexpr size_t WORK = 16ull<<20;
inline int divup(int n, int d) { return 1+(n-1)/d; }

struct Tensor {
    float *p, *g, *m, *v, *energy;
    bf* copy;
    int rows, cols, kind;
    float lr, wd;
};
struct Tile { int id, offset; };
struct Scale {
    float norm, factor, lr, mom, fast, mix, m_cor, v_cor, v_cor_aux;
    float decay_scale,k,k_aux,k_lane;
    int bad;
};

template<int N> __device__ __forceinline__ float sum(float x) {
    __shared__ float partial[N/32];
    for (int j=16; j; j>>=1) x += __shfl_down_sync(0xffffffff,x,j);
    if ((threadIdx.x&31)==0) partial[threadIdx.x>>5]=x;
    __syncthreads();
    x = threadIdx.x < N/32 ? partial[threadIdx.x] : 0.f;
    if (threadIdx.x < 32)
        for (int j=16; j; j>>=1) x+=__shfl_down_sync(0xffffffff,x,j);
    __syncthreads();
    return x; // only lane 0 of warp 0 needs the result
}

__global__ void partial_norm(const Tensor* __restrict__ ts,const Tile* __restrict__ tiles,float* __restrict__ tmp) {
    const Tile t=tiles[blockIdx.x];
    const Tensor p=ts[t.id];
    int left=p.rows*p.cols-t.offset;
    float s=0;
    const float* __restrict__ g=p.g+t.offset;
    if(left>=TILE && (uintptr_t(g)&15)==0){
        #pragma unroll
        for(int j=0;j<TILE/4;j+=NT){
            float4 a=reinterpret_cast<const float4*>(g)[j+threadIdx.x];
            s=fmaf(a.x,a.x,s);s=fmaf(a.y,a.y,s);
            s=fmaf(a.z,a.z,s);s=fmaf(a.w,a.w,s);
        }
    } else {
        for(int j=threadIdx.x;j<min(TILE,left);j+=NT)s=fmaf(g[j],g[j],s);
    }
    s=sum<NT>(s);
    if (!threadIdx.x) tmp[blockIdx.x]=s;
}

__global__ void finish_norm(const float* tmp,int n,const V3OptStep* clock,
                            float clip,Scale* out) {
    float s=0;
    for (int i=threadIdx.x;i<n;i+=NT) s+=tmp[i];
    s=sum<NT>(s);
    if (threadIdx.x) return;
    const V3OptStep c=*clock;
    float norm=sqrtf(s)*fabsf(c.grad_scale);
    int bad=!(isfinite(norm) && isfinite(c.lr_mult) && c.lr_mult>=0.f &&
              c.progress>=0.f && c.progress<=1.f && c.step>=1);
    float factor=clip>0.f?fminf(1.f,clip/(norm+1e-6f)):1.f;
    float mom=.85f+.08f*fminf(1.f,fminf(c.progress*5.f,(1.f-c.progress)*20.f));
    out->norm=bad?CUDART_INF_F:norm;
    out->bad=bad;
    out->factor=bad?0.f:factor*c.grad_scale;
    out->lr=c.lr_mult;
    out->mom=mom;
    out->fast=c.progress<.43f?mom:.85f;
    out->mix=c.progress<.43f?1.f:.4385f;
    out->m_cor=1.f/(1.f-powf(.9f,c.step));
    // Keep momentum on the dense tick. Match second-moment half-lives
    // and weight decay in positions across the warm-up cadence change.
    float f=1.f/c.slices;
    float age=c.slices==1?float(c.step):INNER_COLD+float(c.step-INNER_COLD)*f;
    out->decay_scale=f;
    out->k=c.slices==1?.05f:1.f-powf(.95f,f);
    out->k_aux=c.slices==1?.01f:1.f-powf(.99f,f);
    out->k_lane=c.slices==1?.10f:1.f-powf(.90f,f);
    out->v_cor=1.f/(1.f-powf(.95f,age));
    out->v_cor_aux=1.f/(1.f-powf(.99f,age));
}

__device__ __forceinline__ void adam_one(float& w,float& m,float& v,float grad,float factor,
                                           float k,float corr,float rate,float shrink) {
    float g=grad*factor;
    m=fmaf(.1f,g-m,m);
    v=fmaf(k,g*g-v,v);
    w=fmaf(-rate*m,1.f/(sqrtf(v*corr)+1.e-10f),w*shrink);
}

__global__ void adam(const Tensor* __restrict__ ts,const Tile* __restrict__ tiles,
                     const Scale* __restrict__ s) {
    const Tile t=tiles[blockIdx.x];
    const Tensor p=ts[t.id];
    int left=p.rows*p.cols-t.offset;
    float* __restrict__ g=p.g+t.offset;
    if(s->bad) {
        for(int j=threadIdx.x;j<min(TILE,left);j+=NT) g[j]=0;
        return;
    }
    const bool aux=p.kind==V3_SCALAR;
    const float lr=p.lr*s->lr,rate=lr*s->m_cor,factor=s->factor;
    const float k=aux?s->k_aux:s->k,corr=aux?s->v_cor_aux:s->v_cor;
    const float shrink=1.f-lr*(p.wd*s->decay_scale);
    float* __restrict__ m=p.m+t.offset;
    float* __restrict__ v=p.v+t.offset;
    float* __restrict__ w=p.p+t.offset;
    bf* __restrict__ b=p.copy?p.copy+t.offset:nullptr;
    const uintptr_t misaligned=(uintptr_t(w)|uintptr_t(g)|uintptr_t(m)|uintptr_t(v)|(uintptr_t(b)<<1))&15;
    if(left>=TILE && !misaligned){
        #pragma unroll
        for(int j=0;j<TILE/4;j+=NT){
            int a=j+threadIdx.x;
            float4 grad=reinterpret_cast<float4*>(g)[a];
            float4 mean=reinterpret_cast<float4*>(m)[a];
            float4 var=reinterpret_cast<float4*>(v)[a];
            float4 weight=reinterpret_cast<float4*>(w)[a];
            reinterpret_cast<float4*>(g)[a]=make_float4(0,0,0,0);
            adam_one(weight.x,mean.x,var.x,grad.x,factor,k,corr,rate,shrink);
            adam_one(weight.y,mean.y,var.y,grad.y,factor,k,corr,rate,shrink);
            adam_one(weight.z,mean.z,var.z,grad.z,factor,k,corr,rate,shrink);
            adam_one(weight.w,mean.w,var.w,grad.w,factor,k,corr,rate,shrink);
            reinterpret_cast<float4*>(m)[a]=mean;
            reinterpret_cast<float4*>(v)[a]=var;
            reinterpret_cast<float4*>(w)[a]=weight;
            if(b) {
                reinterpret_cast<__nv_bfloat162*>(b)[2*a] = __floats2bfloat162_rn(weight.x,weight.y);
                reinterpret_cast<__nv_bfloat162*>(b)[2*a+1] = __floats2bfloat162_rn(weight.z,weight.w);
            }
        }
    }else{
        for(int j=threadIdx.x;j<min(TILE,left);j+=NT){
            float a=w[j],u=m[j],r=v[j];
            adam_one(a,u,r,g[j],factor,k,corr,rate,shrink);
            g[j]=0;w[j]=a;m[j]=u;v[j]=r;
            if (b) b[j]=__float2bfloat16_rn(a);
        }
    }
}

template<bool Twin>
__global__ void momentum(const Tensor* __restrict__ ts,int n,const Scale* __restrict__ s,
                         bf* __restrict__ x) {
    const Tensor p=ts[blockIdx.y];
    float* __restrict__ graw=p.g;
    float* __restrict__ fast=p.m;
    float* __restrict__ slow=p.v;
    #pragma unroll
    for (int j=0;j<TILE;j+=NT) {
        int i=blockIdx.x*TILE+j+threadIdx.x;
        if (i>=n) break;
        float g=graw[i]*s->factor;
        graw[i]=0.f;
        bf value=__float2bfloat16(0.f);
        if (!s->bad) {
            float fm=fast[i];
            fast[i]=fm=fmaf(1.f-(Twin?s->fast:s->mom),g-fm,fm);
            if (Twin) {
                float sm=slow[i];
                slow[i]=sm=fmaf(.02f,g-sm,sm);
                fm=fmaf(s->mix,fm-sm,sm);
            }
            value=__float2bfloat16_rn(fmaf(s->mom,fm-g,g));

        }
        x[blockIdx.y*n+i]=value;
    }
}

// The trace of the first Gram is the squared Frobenius norm. A rank-one
// direction has ||Gram||_F^2 == trace^2. Damp it before the high-slope
// polynomial can magnify bfloat16 roundoff into many spurious directions.
__global__ void gram_power(const bf* __restrict__ g,int n,float* __restrict__ tmp) {
    float sq=0.f;
    const int first=blockIdx.y*n;
    #pragma unroll
    for(int j=0;j<TILE;j+=NT){
        int i=blockIdx.x*TILE+j+threadIdx.x;
        if(i<n){
            float t=__bfloat162float(g[first+i]);
            sq=fmaf(t,t,sq);
        }
    }
    sq=sum<NT>(sq);
    if(!threadIdx.x) tmp[blockIdx.y*gridDim.x+blockIdx.x]=sq;
}
__global__ void inv_norm(const bf* g,const float* parts,int chunks,int rank,
                         float margin,float* inv) {
    float power=0.f,trace=0.f;
    for(int i=threadIdx.x;i<chunks;i+=NT) power+=parts[blockIdx.x*chunks+i];
    for(int i=threadIdx.x;i<rank;i+=NT) trace+=__bfloat162float(g[blockIdx.x*rank*rank+i*(rank+1)]);
    power=sum<NT>(power);
    trace=sum<NT>(trace);
    if(!threadIdx.x) {
        if(power>.98f*trace*trace) margin=16.f;
        inv[blockIdx.x]=1.f/(margin*sqrtf(trace)+1.e-10f);
    }
}
__global__ void normalize(bf* __restrict__ x,int n,bf* __restrict__ g,int gg,
                           const float* __restrict__ inv) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float k=inv[blockIdx.y];
    if(i<n) {
        bf* t=x+blockIdx.y*n+i;
        *t=__float2bfloat16_rn(__bfloat162float(*t)*k);
    }
    if(i<gg) {
        bf* t=g+blockIdx.y*gg+i;
        *t=__float2bfloat16_rn(__bfloat162float(*t)*(k*k));
    }
}

__device__ __forceinline__ void lane(const Tensor* ts,float2* stats,int r,int col,
                                     float power,const Scale* s) {
    float* v=ts[blockIdx.y].energy+col;
    float q=fmaf(s->k_lane,power-*v,*v);
    if (!s->bad) *v=q;
    stats[blockIdx.y*r+col]=make_float2(power,rsqrtf(fmaxf(q,1.e-10f)));
}

// One short-axis lane per block on wide matrices.
__global__ void rows_power(const bf* x,int r,int l,const Tensor* ts,float2* stats,const Scale* s) {
    float z=0.f;
    const bf* row=x+(blockIdx.y*r+blockIdx.x)*l;
    for (int j=threadIdx.x;j<l;j+=128) {
        float w=__bfloat162float(row[j]);
        z=fmaf(w,w,z);
    }
    z=sum<128>(z);
    if(!threadIdx.x) lane(ts,stats,r,blockIdx.x,z/l,s);
}

// Thirty-two adjacent columns per block on tall matrices; coalesced reads.
__global__ void cols_power(const bf* x,int r,int l,const Tensor* ts,float2* stats,const Scale* s) {
    __shared__ float buf[8][32];
    int j=threadIdx.x&31,w=threadIdx.x>>5,col=blockIdx.x*32+j;
    float z=0.f;
    if (col<r) {
        x+=blockIdx.y*r*l+col;
        for(int i=w;i<l;i+=8) {
            float t=__bfloat162float(x[i*r]);
            z=fmaf(t,t,z);
        }
    }
    buf[w][j]=z;
    __syncthreads();
    if (!w && col<r) {
        float a=0.f;
        #pragma unroll
        for(int k=0;k<8;k++) a+=buf[k][j];
        lane(ts,stats,r,col,a/l,s);
    }
}

__global__ void renorm(const float2* stats,float* gain,int r,int l) {
    const int base=blockIdx.x*r;
    __shared__ float k;
    float a=0.f,b=0.f;
    for (int j=threadIdx.x;j<r;j+=NT) {
        float2 d=stats[base+j];
        a+=d.x; b+=d.x*d.y*d.y;
    }
    a=sum<NT>(a);
    b=sum<NT>(b);
    if (!threadIdx.x) k=sqrtf(l*a/fmaxf(b,1.e-20f));
    __syncthreads();
    for(int j=threadIdx.x;j<r;j+=NT) gain[base+j]=k*stats[base+j].y;
}

template<bool Twin,bool Tall>
__global__ void apply_matrix(const Tensor* __restrict__ ts,const bf* __restrict__ x,
                             const float* __restrict__ gain,int rows,int cols,const Scale* __restrict__ s) {
    if (s->bad) return;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=rows*cols) return;
    const Tensor p=ts[blockIdx.y];
    int r=Tall?cols:rows;
    int j=Tall?i%cols:i/cols;
    float delta=__bfloat162float(x[blockIdx.y*rows*cols+i])*gain[blockIdx.y*r+j];
    float w=p.p[i],align=Twin?p.v[i]:delta;
    float decay=align*w>0.f ? p.wd*s->decay_scale*s->lr*w : 0.f;
    float fresh=fmaf(-p.lr*s->lr,delta+decay,w);
    p.p[i]=fresh;
    if(p.copy) p.copy[i]=__float2bfloat16_rn(fresh);
}

static inline void check(cudaError_t e) {
    if (e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
static inline void check(cublasStatus_t st) {
    if (st!=CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLASLt status "+std::to_string(int(st)));
}
inline void require(bool ok,const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class T> static void alloc(T*& p, size_t n) {
    if(n) check(cudaMalloc(reinterpret_cast<void**>(&p),sizeof(T)*n));
}
// All cuBLASLt descriptors and heuristics are built once, never inside capture.
struct Gemm {
    cublasLtMatmulDesc_t desc{};
    cublasLtMatrixLayout_t a{},b{},out{};
    cublasLtMatmulPreference_t pref{};
    cublasLtMatmulAlgo_t algo{};
    ~Gemm(){
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (out) cublasLtMatrixLayoutDestroy(out);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (desc) cublasLtMatmulDescDestroy(desc);
    }
    static void layout(cublasLtMatrixLayout_t& t,int rows,int cols,int count) {
        check(cublasLtMatrixLayoutCreate(&t,CUDA_R_16BF,rows,cols,rows));
        if(count>1) {
            int64_t s=int64_t(rows)*cols;
            check(cublasLtMatrixLayoutSetAttribute(t,CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,&count,sizeof(count)));
            check(cublasLtMatrixLayoutSetAttribute(t,CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,&s,sizeof(s)));
        }
    }
    void plan(cublasLtHandle_t handle,int m,int n,int k,bool ta,bool tb,int count) {
        check(cublasLtMatmulDescCreate(&desc,CUBLAS_COMPUTE_32F,CUDA_R_32F));
        cublasOperation_t oa=ta?CUBLAS_OP_T:CUBLAS_OP_N,ob=tb?CUBLAS_OP_T:CUBLAS_OP_N;
        check(cublasLtMatmulDescSetAttribute(desc,CUBLASLT_MATMUL_DESC_TRANSA,&oa,sizeof(oa)));
        check(cublasLtMatmulDescSetAttribute(desc,CUBLASLT_MATMUL_DESC_TRANSB,&ob,sizeof(ob)));
        layout(a,ta?k:m,ta?m:k,count);
        layout(b,tb?n:k,tb?k:n,count);
        layout(out,m,n,count);
        check(cublasLtMatmulPreferenceCreate(&pref));
        check(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&WORK,sizeof(WORK)));
        cublasLtMatmulHeuristicResult_t choice[8]{};
        int got=0,device=0,major=0;
        check(cublasLtMatmulAlgoGetHeuristic(handle,desc,a,b,out,out,pref,8,choice,&got));
        require(got>0 && choice[0].state==CUBLAS_STATUS_SUCCESS,"no cuBLASLt algorithm for matrix bank");
        algo=choice[0].algo;
        check(cudaGetDevice(&device));
        check(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,device));
        // On SM120 the heuristic often picks 16x16 for the dominant tall Gram.
        // Measured faster alternatives from this shape's valid non-split candidates.
        if (major==12 && count>1) {
            const int tile=tb && k>m ? CUBLASLT_MATMUL_TILE_64x256 : CUBLASLT_MATMUL_TILE_64x64;
            for(int i=0;i<got;i++){
                if(choice[i].state!=CUBLAS_STATUS_SUCCESS) continue;
                int t=0, split=0;
                auto f=&choice[i].algo;
                if(cublasLtMatmulAlgoConfigGetAttribute(f,CUBLASLT_ALGO_CONFIG_TILE_ID,&t,sizeof(t),nullptr)==CUBLAS_STATUS_SUCCESS &&
                   t==tile && cublasLtMatmulAlgoConfigGetAttribute(f,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,&split,sizeof(split),nullptr)==CUBLAS_STATUS_SUCCESS &&
                   split<=1) {algo=*f;break;}
            }
        }
    }
    void run(cublasLtHandle_t handle, cudaStream_t stream, void* ws, float alpha,
             const bf* A,const bf* B,float beta,const bf* C,bf* D) const {
        check(cublasLtMatmul(handle,desc,&alpha,A,a,B,b,&beta,C,out,D,out,&algo,ws,WORK,stream));
    }
};

struct Bank {
    int rows,cols,n,rank,longer,num,tiles;
    Tensor* ts;
    Gemm gram,poly,rotate;
    void plan(cublasLtHandle_t handle,int m,int k,int z,Tensor* tensors) {
        rows=m; cols=k; n=m*k; rank=std::min(m,k); longer=std::max(m,k);
        num=z; ts=tensors; tiles=divup(n,TILE);
        // Row-major W is a column-major W^T. Form its smaller Gram.
        gram.plan(handle,rank,rank,longer,m<k,m>=k,num);
        poly.plan(handle,rank,rank,rank,false,false,num);
        rotate.plan(handle,cols,rows,rank,false,false,num);
    }
};

struct Poly {float a,b,c;};
constexpr Poly polar[]={
    {8.156554525f,-22.48329293f,15.87876992f},
    {4.042929935f,-2.808917466f,0.5000178451f},
    {3.891667802f,-2.772484153f,0.5060648179f},
    {3.285753658f,-2.368129493f,0.4644902423f},
    {2.346541326f,-1.709782838f,0.4232355117f},
};
constexpr Poly anvil[]={
    {3.923798039f,-6.095026865f,3.905234618f},
    {3.278126714f,-3.328923386f,0.9891272870f},
    {3.505298394f,-5.137358782f,1.968325561f},
    {2.815058592f,-3.685181240f,1.417196498f},
    {2.245503932f,-2.443826980f,0.9630917105f},
    {2.256537145f,-2.166840097f,0.9295012532f},
};
} // namespace v3opt

struct V3Opt {
    int mode=0;
    float clip=0;
    cudaStream_t stream{};
    cublasLtHandle_t handle{};
    std::vector<v3opt::Tensor> params;
    std::vector<std::unique_ptr<v3opt::Bank>> groups;
    std::string error;
    int tiles=0, adam_tiles=0;
    v3opt::Tensor* tensors=nullptr;
    v3opt::Tile* index=nullptr;
    v3opt::Scale* scale=nullptr;
    float *state=nullptr,*tmp=nullptr,*inv=nullptr,*gain=nullptr;
    float2* stats=nullptr;
    v3opt::bf *x=nullptr,*y=nullptr,*gram=nullptr,*poly=nullptr;
    char* work=nullptr;
    size_t floats=0;
    bool prepared=false;
    V3Opt(int m,float c,cudaStream_t s):mode(m),clip(c),stream(s){}
    ~V3Opt(){
        groups.clear();
        if(handle) cublasLtDestroy(handle);
        cudaFree(work);cudaFree(gram);cudaFree(poly);cudaFree(x);cudaFree(y);
        cudaFree(gain);cudaFree(stats);cudaFree(inv);cudaFree(tmp);
        cudaFree(state);cudaFree(scale);cudaFree(index);cudaFree(tensors);
    }
};

namespace v3opt {
static void prepare(V3Opt* o) {
    require(!o->tensors && !o->prepared && !o->params.empty(),"empty or previously prepared optimizer");
    using Group=std::pair<int,int>;
    std::map<Group,std::vector<Tensor>> map;
    constexpr Group adam_key{0,0};
    size_t size=0;
    for(auto p:o->params) {
        bool muon=p.kind==V3_MUON && o->mode!=V3_ADAM_ONLY;
        map[muon?Group{p.rows,p.cols}:adam_key].push_back(p);
        size+=size_t(p.rows)*p.cols*((muon && o->mode==V3_NORMUON)?1:2);
        if(muon) size+=std::min(p.rows,p.cols);
    }
    // Keep wide AdamW allocations aligned even if scalars are registered first.
    if (auto it=map.find(adam_key);it!=map.end()) {
        auto& a=it->second;
        std::stable_partition(a.begin(),a.end(),[](const Tensor& t){return (t.rows*t.cols)%4==0;});
    }
    alloc(o->tensors,o->params.size());alloc(o->state,size);o->floats=size;
    alloc(o->scale,1);
    check(cudaMemsetAsync(o->scale,0,sizeof(Scale),o->stream));
    check(cudaMemsetAsync(o->state,0,size*sizeof(float),o->stream));
    std::vector<Tensor> ordered;
    std::vector<Tile> tiles;
    float* next=o->state;
    size_t mx=0,mr=0,mg=0,ml=0;
    for(auto& item:map) {
        const bool dense=item.first!=adam_key;
        const size_t count=item.second.size();
        if (dense) {
            if (!o->handle) check(cublasLtCreate(&o->handle));
            int m=item.first.first,n=item.first.second,r=std::min(m,n);
            require(count<=65535 && count*m*n<=INT_MAX,"matrix bank exceeds CUDA indexing range");
            o->groups.push_back(std::make_unique<Bank>());
            o->groups.back()->plan(o->handle,m,n,int(count),o->tensors+ordered.size());
            mx=std::max(mx,count*m*n);mr=std::max(mr,count);
            mg=std::max(mg,count*r*r);ml=std::max(ml,count*r);
        }
        for (auto p:item.second) {
            const int n=p.rows*p.cols;
            p.m=next;next+=n;
            if(!dense || o->mode==V3_ANVIL) {p.v=next;next+=n;}
            if(dense) {p.energy=next;next+=std::min(p.rows,p.cols);}
            int id=int(ordered.size());
            ordered.push_back(p);
            for(int j=0;j<divup(n,TILE);++j) tiles.push_back({id,j*TILE});
        }
        if(!dense)o->adam_tiles=int(tiles.size());
    }
    require(size_t(next-o->state)==size,"invalid optimizer state layout");
    o->tiles=int(tiles.size());
    alloc(o->index,tiles.size());alloc(o->tmp,tiles.size());alloc(o->inv,mr);
    alloc(o->gain,ml);alloc(o->stats,ml);
    alloc(o->x,mx);alloc(o->y,mx);alloc(o->gram,mg);alloc(o->poly,mg);
    if(!o->groups.empty())alloc(o->work,WORK);
    check(cudaMemcpyAsync(o->tensors,ordered.data(),sizeof(Tensor)*ordered.size(),cudaMemcpyHostToDevice,o->stream));
    check(cudaMemcpyAsync(o->index,tiles.data(),sizeof(Tile)*tiles.size(),cudaMemcpyHostToDevice,o->stream));
    check(cudaStreamSynchronize(o->stream));
    o->prepared=true;
}

template<bool Twin> static void project(V3Opt* o,const Bank& g) {
    auto s=o->stream;
    const dim3 grid(g.tiles,g.num),full(divup(g.n,NT),g.num);
    momentum<Twin><<<grid,NT,0,s>>>(g.ts,g.n,o->scale,o->x);
    int gg=g.rank*g.rank,chunks=divup(gg,TILE);
    g.gram.run(o->handle,s,o->work,1.f,o->x,o->x,0.f,o->gram,o->gram);
    gram_power<<<dim3(chunks,g.num),NT,0,s>>>(o->gram,gg,o->tmp);
    inv_norm<<<g.num,NT,0,s>>>(o->gram,o->tmp,chunks,g.rank,Twin?1.08f:1.025f,o->inv);
    normalize<<<full,NT,0,s>>>(o->x,g.n,o->gram,gg,o->inv);
    bf* x=o->x; bf* y=o->y;
    const bool tall=g.rows>=g.cols;
    for(int j=0;j<(Twin?6:5);j++) {
        const Poly c=Twin?anvil[j]:polar[j];
        if(j) g.gram.run(o->handle,s,o->work,1.f,x,x,0.f,o->gram,o->gram);
        g.poly.run(o->handle,s,o->work,c.c,o->gram,o->gram,c.b,o->gram,o->poly);
        g.rotate.run(o->handle,s,o->work,1.f,tall?o->poly:x,tall?x:o->poly,c.a,x,y);
        std::swap(x,y);
    }
    if (tall) {
        cols_power<<<dim3(divup(g.rank,32),g.num),256,0,s>>>(x,g.rank,g.longer,g.ts,o->stats,o->scale);
    } else {
        rows_power<<<dim3(g.rank,g.num),128,0,s>>>(x,g.rank,g.longer,g.ts,o->stats,o->scale);
    }
    renorm<<<g.num,NT,0,s>>>(o->stats,o->gain,g.rank,g.longer);
    if(tall) apply_matrix<Twin,true><<<full,NT,0,s>>>(g.ts,x,o->gain,g.rows,g.cols,o->scale);
    else apply_matrix<Twin,false><<<full,NT,0,s>>>(g.ts,x,o->gain,g.rows,g.cols,o->scale);
}
} // namespace v3opt

namespace v3opt {
template<class Fn> int guard(V3Opt* o, Fn fn) {
    if (!o) return -1;
    try { o->error.clear(); fn(); return 0; }
    catch(const std::exception& e) { o->error=e.what(); return -1; }
    catch(...) { o->error="unknown optimizer error"; return -1; }
}
}
extern "C" V3Opt* v3opt_create(int mode,float clip,cudaStream_t stream) {
    if(mode<0 || mode>V3_ADAM_ONLY || !std::isfinite(clip) || clip<0) return nullptr;
    return new(std::nothrow) V3Opt(mode,clip,stream);
}
extern "C" int v3opt_add(V3Opt* o,float* master,__nv_bfloat16* model,float* grad,
                         int rows,int cols,int kind,float lr,float wd) {
    return v3opt::guard(o,[&]{
        v3opt::require(!o->tensors && !o->prepared && master && grad && master!=grad &&
                       rows>0 && cols>0 && rows<=INT_MAX/cols &&
                       kind>=V3_MUON && kind<=V3_SCALAR &&
                       std::isfinite(lr) && lr>=0 && std::isfinite(wd) && wd>=0,
                       "invalid tensor registration");
        for(auto& x:o->params)
            v3opt::require(master!=x.p && grad!=x.g && master!=x.g && grad!=x.p &&
                           (!model || model!=x.copy),"duplicate tensor registration");
        o->params.push_back({master,grad,nullptr,nullptr,nullptr,model,rows,cols,kind,lr,wd});
    });
}
extern "C" int v3opt_prepare(V3Opt* o) {
    return v3opt::guard(o,[&]{v3opt::prepare(o);});
}
extern "C" int v3opt_step(V3Opt* o,const V3OptStep* step) {
    using namespace v3opt;
    return v3opt::guard(o,[&]{
        require(o->prepared && step,"prepare optimizer and supply device clock");
        auto s=o->stream;
        partial_norm<<<o->tiles,NT,0,s>>>(o->tensors,o->index,o->tmp);
        finish_norm<<<1,NT,0,s>>>(o->tmp,o->tiles,step,o->clip,o->scale);
        if(o->adam_tiles) adam<<<o->adam_tiles,NT,0,s>>>(o->tensors,o->index,o->scale);
        for(auto& bank:o->groups) {
            if(o->mode==V3_ANVIL) project<true>(o,*bank);
            else project<false>(o,*bank);
        }
        check(cudaPeekAtLastError());
    });
}
extern "C" const float* v3opt_grad_norm(V3Opt* o) {
    return o && o->prepared ? &o->scale->norm : nullptr;
}
extern "C" size_t v3opt_bytes(V3Opt* o) {
    return o && o->prepared ? sizeof(float)*o->floats : 0;
}
extern "C" int v3opt_save(V3Opt* o,void* host,size_t n) {
    return v3opt::guard(o,[&]{
        v3opt::require(o->prepared && host && n==v3opt_bytes(o),"wrong optimizer save size");
        v3opt::check(cudaMemcpyAsync(host,o->state,n,cudaMemcpyDeviceToHost,o->stream));
        v3opt::check(cudaStreamSynchronize(o->stream));
    });
}
extern "C" int v3opt_load(V3Opt* o,const void* host,size_t n) {
    return v3opt::guard(o,[&]{
        v3opt::require(o->prepared && host && n==v3opt_bytes(o),"wrong optimizer load size");
        v3opt::check(cudaMemcpyAsync(o->state,host,n,cudaMemcpyHostToDevice,o->stream));
        v3opt::check(cudaStreamSynchronize(o->stream));
    });
}
extern "C" const char* v3opt_error(V3Opt* o) { return o?o->error.c_str():"null optimizer"; }
extern "C" void v3opt_destroy(V3Opt* o) { delete o; }
