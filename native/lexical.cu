// Signed hashed features, after the trainable n-gram channel in modded-nanogpt.
// A row is updated once per touched step, in global position order. Sparse
// adjoints never require a dense vocabulary-sized gradient or master copy.
#include "lexical.h"
#include "frames.h"
#include <string>
#include <cerrno>
#include "distributed.h"
#include <cub/device/device_radix_sort.cuh>
#include <algorithm>
#include <cmath>
#include <math_constants.h>
#include <cstdio>
#include <cstdint>
#include <new>

namespace lex {
using U = uint32_t;
using B = __nv_bfloat16;
constexpr int WIDTH=128, HOT=32, THREADS=256;
constexpr U NONE=0xffffffffu;
constexpr float BETA=.95f;
constexpr size_t CHUNK=16u<<20;

__device__ __host__ inline U mix(U a){
    a ^= a>>16; a *= 0x7feb352du;
    a ^= a>>15; a *= 0x846ca68bu;
    return a^(a>>16);
}

struct Entry { U row,sign; };
struct Pair { Entry channel[2]; };
struct Hot { int start,end; };

// End the n-gram at the final visible member of each bag. Never read another
// packed document or ramp segment. Negative IDs, padding and special IDs break
// context. BOS in the middle of a bag is a boundary too.
__device__ __host__ inline Pair keys(const int* x,int t,int pos,int stride,int bits){
    Pair z={{{NONE,0},{NONE,0}}};
    int end=(t+1)*stride-1;
    if(pos<0||pos>t)return z;
    int first=(t-pos)*stride;
    if(end-first<1||x[end]<16||x[end-1]<16)return z;
    U key=U(x[end])|(U(x[end-1])<<16);
    U half=1u<<(bits-1);
    z.channel[0]={mix(key)&(half-1),mix(key^0x75917389u)};
    if(end-first>=2&&x[end-2]>=16){
        U k=mix(key^0x34d210f1u)^U(x[end-2]);
        z.channel[1]={half+(mix(k)&(half-1)),mix(k^0x629cd9dbu)};
    }
    return z;
}
__device__ __host__ inline U mask(U seed,int lane){
    return mix(seed+U(lane)*0x9e3779b9u);
}
__device__ __host__ inline float signed_gain(U m,int bit,float scalar){
    return (m>>bit&1u)? -scalar:scalar;
}
struct alignas(8) Four { B b[4]; };
struct Row { Four v[32]; };

__global__ void forward(const Row* table,Pair* ids,LexConfig cfg,const int* x,
                        const int* pos,int n,int stride,int d,Four* hidden){
    int t=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
    if(t>=n)return;
    Pair p=keys(x,t,pos[t],stride,cfg.bits);
    if(!lane&&ids)ids[t]=p;
    if(p.channel[0].row==NONE)return;
    Four w0=table[p.channel[0].row].v[lane],w1{};
    if(p.channel[1].row!=NONE)w1=table[p.channel[1].row].v[lane];
    U a=mask(p.channel[0].sign,lane),b=mask(p.channel[1].sign,lane);
    for(int j=0;j*32+lane<d/4;++j){
        int i=t*(d/4)+j*32+lane;
        Four h=hidden[i];
        #pragma unroll
        for(int k=0;k<4;++k){
            float f=float(h.b[k]);
            f=fmaf(signed_gain(a,4*j+k,cfg.gain),float(w0.b[k]),f);
            f=fmaf(signed_gain(b,4*j+k,.5f*cfg.gain),float(w1.b[k]),f);
            h.b[k]=B(f);
        }
        hidden[i]=h;
    }
}

__global__ void make_pairs(const Pair* p,U* row,U* idx,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n){row[i]=p[i/2].channel[i&1].row;idx[i]=i;}
}

struct Work {
    Row *table;
    float2 *stats;
    const Pair *pairs;
    const Four *dy;
    const U *rows,*indices;
    Hot *hot;
    int *num_hot;
    int n,d,world;
    bool context;
    float clip;
    const V3OptStep *clock;
    const float *norm;
    LexConfig cfg;
};
struct Grad { float v[4]; };

__device__ inline Grad collect(Work a,int first,int end,int step){
    int lane=threadIdx.x&31;
    Grad g{};
    for(int i=first;i<end;i+=step){
        int slot=a.indices[i],t=slot/2,h=slot&1;
        if(a.context){
            Four x=a.dy[t*32+lane];
            float w=__uint_as_float(a.pairs[t].channel[h].sign);
            #pragma unroll
            for(int j=0;j<4;j++)g.v[j]=fmaf(w,float(x.b[j]),g.v[j]);
            continue;
        }
        U m=mask(a.pairs[t].channel[h].sign,lane);
        float scale=h?.5f*a.cfg.gain:a.cfg.gain;
        for(int j=0;j*32+lane<a.d/4;++j){
            Four g0=a.dy[t*(a.d/4)+j*32+lane];
            #pragma unroll
            for(int k=0;k<4;++k)
                g.v[k]=fmaf(signed_gain(m,4*j+k,scale),float(g0.b[k]),g.v[k]);
        }
    }
    return g;
}

// A local, bias-corrected RMS clock for each touched row. An inactive row
// receives neither stale-moment decay nor weight decay. The same global dense
// clip multiplier is applied on every rank; lexical rows normalize independently.
__device__ inline void update(Work a,int row,Grad g){
    int lane=threadIdx.x&31;
    float norm=*a.norm, rate=a.cfg.lr*a.clock->lr_mult;
    if(!isfinite(norm)||!(rate>0.f))return;
    float scale=a.clock->grad_scale/a.world;
    if(a.clip>0)scale*=fminf(1.f,a.clip/(norm+1e-6f));
    float r=0.f;
    #pragma unroll
    for(int i=0;i<4;++i){
        g.v[i]*=scale;
        r=fmaf(g.v[i],g.v[i],r);
    }
    #pragma unroll
    for(int j=16;j;j/=2)r+=__shfl_xor_sync(0xffffffff,r,j);
    if(!(r>0.f))return;
    float2 state=a.stats[row];
    state.x=BETA*state.x+(1-BETA)*r/WIDTH;
    state.y=BETA*state.y+(1-BETA);
    float factor=rate/(sqrtf(state.x/state.y)+1.e-10f);
    Four w=a.table[row].v[lane];
    #pragma unroll
    for(int i=0;i<4;++i){
        float x=w.b[i],v=factor*g.v[i];
        w.b[i]=B(x-v-(x*v>0.f?rate*rate*a.cfg.wd*x:0.f));
    }
    if(!lane)a.stats[row]=state;
    a.table[row].v[lane]=w;
}

__device__ inline int upper(const U* a,int begin,int n,U key){
    // Exponential bound then binary search keeps singleton groups cheap.
    int t=1;
    while(begin+t<n&&a[begin+t]==key)t*=2;
    int lo=begin+t/2+1,hi=min(n,begin+t);
    while(lo<hi){int m=(lo+hi)/2;if(a[m]==key)lo=m+1;else hi=m;}
    return lo;
}

__global__ void cold(Work a){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(i>=a.n)return;
    U row=a.rows[i];
    if(row==NONE||(i&&row==a.rows[i-1]))return;
    int end=upper(a.rows,i,a.n,row);
    if(end-i>HOT){
        if(!(threadIdx.x&31))a.hot[atomicAdd(a.num_hot,1)]={i,end};
    }else update(a,row,collect(a,i,end,1));
}

__global__ void hot(Work a){
    constexpr int WARPS=THREADS/32;
    __shared__ Grad partial[WARPS][32];
    int warp=threadIdx.x/32,lane=threadIdx.x%32;
    for(int k=blockIdx.x;k<*a.num_hot;k+=gridDim.x){
        auto h=a.hot[k];
        Grad g=collect(a,h.start+warp,h.end,WARPS);
        partial[warp][lane]=g;
        __syncthreads();
        if(!warp){
            #pragma unroll
            for(int j=1;j<WARPS;j++){
                #pragma unroll
                for(int c=0;c<4;c++)g.v[c]+=partial[j][lane].v[c];
            }
            update(a,a.rows[h.start],g);
        }
        __syncthreads();
    }
}

// Plain metadata precedes the table. Only resume checkpoints include RMS state.
struct Header {
    uint64_t magic,steps;
    LexConfig cfg;
    int d,final;
};
constexpr uint64_t MAGIC=0x43484c4558000001ULL;
} // namespace lex

struct Lex {
    LexConfig cfg{};
    int d,global,local,max_micro,rows,offset;
    bool train,context;
    cudaStream_t s;
    size_t bytes=0,temp_bytes=0;
    lex::Row *table=nullptr;
    float2 *stats=nullptr;
    lex::Pair *cur=nullptr,*pairs=nullptr;
    lex::Four *dy=nullptr;
    lex::U *row=nullptr,*rows_out=nullptr,*index=nullptr,*indices_out=nullptr;
    lex::Hot *hot=nullptr;
    int *num_hot=nullptr;
    unsigned char *temp=nullptr;

    template<class T> bool alloc(T*& p,size_t n){
        bytes+=n*sizeof(T);
        return cudaMalloc(&p,n*sizeof(T))==cudaSuccess;
    }
    cudaError_t sort(){
        return cub::DeviceRadixSort::SortPairs(temp,temp_bytes,row,rows_out,index,indices_out,
                                               global*2,0,cfg.bits+1,s);
    }
    bool init(){
        offset=0;rows=1<<cfg.bits;
        if(!alloc(table,rows)||cudaMemsetAsync(table,0,rows*sizeof(*table),s)!=cudaSuccess)return false;
        if(!train)return true;
        if(!alloc(stats,rows)||cudaMemsetAsync(stats,0,rows*sizeof(*stats),s)!=cudaSuccess)return false;
        if(!alloc(cur,max_micro)||!alloc(pairs,global)||!alloc(dy,size_t(global)*(d/4))||
           !alloc(row,global*2)||!alloc(rows_out,global*2)||!alloc(index,global*2)||
           !alloc(indices_out,global*2)||!alloc(hot,global*2/lex::HOT+1)||!alloc(num_hot,1))return false;
        return sort()==cudaSuccess&&alloc(temp,temp_bytes);
    }
    ~Lex(){
        cudaFree(table);cudaFree(stats);cudaFree(cur);cudaFree(pairs);cudaFree(dy);
        cudaFree(row);cudaFree(rows_out);cudaFree(index);cudaFree(indices_out);
        cudaFree(hot);cudaFree(num_hot);cudaFree(temp);
    }
};

Lex* lex_create(LexConfig cfg,int d,int global,int max_micro,bool train,cudaStream_t s,bool context){
    if(context&&(cfg.bits<19||cfg.bits>21||d!=128))return nullptr;
    if(cfg.bits<4||cfg.bits>25||!(cfg.gain>0&&cfg.gain<=2)||!(cfg.lr>0&&cfg.lr<=2)||
       !(cfg.wd>=0&&cfg.wd<=1)||d<128||d>1024||d%64||global<1||global>(1<<20)||
       max_micro<1||max_micro>global||dist_world()<1||global%dist_world())return nullptr;
    auto* p=new(std::nothrow) Lex;
    if(!p)return nullptr;
    p->cfg=cfg;p->d=d;p->global=global;p->local=global/dist_world();
    p->max_micro=max_micro;p->train=train;p->s=s;p->context=context;
    if(!p->init()){delete p;return nullptr;}
    return p;
}

// A second use of the sparse reducer: token-local top-2 contextual slots.
// The row index uses only the newest visible token. A route's second word
// holds a scalar interpolation weight, instead of a bigram sign pattern.
namespace lex {
constexpr U FULL=0xffffffffu;
__device__ inline U best(float z,int lane){
    // Order-preserving float bits with five tie-breaking bits. The input
    // is BF16, so low bits carry no score information for nonzero inputs.
    U u=__float_as_uint(z==0.f?0.f:z);
    u^=(u&0x80000000u)?0xffffffffu:0x80000000u;
    u=(u&~31u)|U(31-lane);
    return __reduce_max_sync(FULL,u);
}
__global__ void sense_fwd(const Row* table,Pair* out,const int* x,const B* scores,
                          int n,int stride,int slots,float gain,Four* value){
    int t=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
    if(t>=n)return;
    Pair p={{{NONE,0},{NONE,0}}};
    int tok=x[(t+1)*stride-1];
    Four y{};
    if(tok>=16&&tok<65536){
        float z=lane<slots?float(scores[t*slots+lane]):-CUDART_INF_F;
        int i=31-(best(z,lane)&31);
        int j=31-(best(lane==i?-CUDART_INF_F:z,lane)&31);
        float a=__shfl_sync(FULL,z,i), b=__shfl_sync(FULL,z,j);
        float alpha=1.f/(1.f+__expf(b-a));
        U r0=tok*slots+i,r1=tok*slots+j;
        float w0=gain*alpha, w1=gain*(1.f-alpha);
        p={{{r0,__float_as_uint(w0)},{r1,__float_as_uint(w1)}}};
        Four a0=table[r0].v[lane], a1=table[r1].v[lane];
        #pragma unroll
        for(int k=0;k<4;k++) y.b[k]=B(w0*float(a0.b[k])+w1*float(a1.b[k]));
    }
    if(!lane&&out)out[t]=p;
    value[t*32+lane]=y;
}
__global__ void sense_bwd(const Row* table,const Pair* idx,const Four* grad,
                          int n,int slots,float gain,B* grad_scores){
    int t=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
    if(t>=n)return;
    Pair p=idx[t];float g=0.f;
    if(p.channel[0].row!=NONE){
        Entry u=p.channel[0],v=p.channel[1];
        Four a=table[u.row].v[lane],b=table[v.row].v[lane],dy=grad[t*32+lane];
        float diff=0;
        #pragma unroll
        for(int k=0;k<4;k++) diff+=float(dy.b[k])*(float(a.b[k])-float(b.b[k]));
        #pragma unroll
        for(int i=16;i;i>>=1)diff+=__shfl_xor_sync(FULL,diff,i);
        float s=diff*__uint_as_float(u.sign)*__uint_as_float(v.sign)/gain;
        g=lane==(u.row&(slots-1))?s:lane==(v.row&(slots-1))?-s:0.f;
    }
    if(lane<slots)grad_scores[t*slots+lane]=B(g);
}
}

int sense_read(Lex* l,const int* x,const __nv_bfloat16* scores,int n,int stride,__nv_bfloat16* value){
    if(!l||!l->context||!x||!scores||!value||n<=0||n>l->max_micro||
        (stride!=1&&stride!=2&&stride!=4&&stride!=8))return -1;
    int slots=1<<(l->cfg.bits-16);
    lex::sense_fwd<<<(n+7)/8,256,0,l->s>>>(l->table,l->cur,x,scores,n,stride,slots,l->cfg.gain,
                                              reinterpret_cast<lex::Four*>(value));
    return int(cudaGetLastError());
}
int sense_backward(Lex* l,const __nv_bfloat16* grad,int n,__nv_bfloat16* grad_scores){
    if(!l||!l->context||!l->train||!grad||!grad_scores||n<=0||n>l->max_micro)return -1;
    int slots=1<<(l->cfg.bits-16);
    lex::sense_bwd<<<(n+7)/8,256,0,l->s>>>(l->table,l->cur,reinterpret_cast<const lex::Four*>(grad),
                                              n,slots,l->cfg.gain,grad_scores);
    return int(cudaGetLastError());
}

void lex_destroy(Lex* l){delete l;}
size_t lex_parameters(const Lex* l){return l?size_t(l->rows)*lex::WIDTH:0;}
size_t lex_bytes(const Lex* l){return l?l->bytes:0;}
int lex_add(Lex* l,const int* x,const int* pos,int n,int stride,__nv_bfloat16* hidden){
    if(!l)return 0;
    if(l->context||!x||!pos||!hidden||n<=0||n>l->max_micro||
       (stride!=1&&stride!=2&&stride!=4&&stride!=8))return -1;
    lex::forward<<<(n+7)/8,256,0,l->s>>>(l->table,l->cur,l->cfg,x,pos,n,stride,l->d,
                                         reinterpret_cast<lex::Four*>(hidden));
    return int(cudaGetLastError());
}

int lex_record(Lex* l,const __nv_bfloat16* dy,int offset,int n,int slices){
    if(!l)return 0;
    if(!l->train||!dy||offset!=l->offset||n<1||n>l->max_micro||offset>l->local-n)return -1;
    // Sorted globally later, so repeated rows in different micros coalesce.
    if(slices<1||l->local%(n*slices))return -1;
    int span=l->local/slices;
    size_t at=((offset/span)*dist_world()+dist_rank())*span+offset%span;
    if(cudaMemcpyAsync(l->pairs+at,l->cur,n*sizeof(*l->cur),cudaMemcpyDeviceToDevice,l->s)||
       cudaMemcpyAsync(l->dy+at*(l->d/4),dy,size_t(n)*l->d*sizeof(*dy),cudaMemcpyDeviceToDevice,l->s))return -1;
    l->offset+=n;
    return 0;
}

int lex_step(Lex* l,const V3OptStep* clock,const float* norm,float clip,int slices){
    using namespace lex;
    if(!l)return 0;
    if(!l->train||!clock||!norm||l->offset!=l->local)return -1;
    const int world=dist_world(), n=l->global*2;
    if(world>1){
        // Only activations' adjoints and hash descriptors cross the wire.
        // Rank-order allgather and stable radix sort give identical reductions
        // on every replica. Rank-local loss means are divided by world once.
        if(slices<1||l->local%slices)return -1;
        size_t span=l->local/slices;
        for(int i=0;i<slices;i++){
            size_t base=i*span*world,at=base+dist_rank()*span;
            if(dist_allgather(l->pairs+at,l->pairs+base,span*sizeof(Pair),l->s)||
               dist_allgather(l->dy+at*(l->d/4),l->dy+base*(l->d/4),span*l->d*sizeof(B),l->s))return -1;
        }
    }
    make_pairs<<<(n+255)/256,256,0,l->s>>>(l->pairs,l->row,l->index,n);
    if(l->sort()!=cudaSuccess||cudaMemsetAsync(l->num_hot,0,4,l->s))return -1;
    Work w{l->table,l->stats,l->pairs,l->dy,l->rows_out,l->indices_out,l->hot,l->num_hot,
           n,l->d,world,l->context,clip,clock,norm,l->cfg};
    cold<<<(n+7)/8,256,0,l->s>>>(w);
    hot<<<std::min(4096,n/HOT+1),THREADS,0,l->s>>>(w);
    l->offset=0;
    return int(cudaGetLastError());
}

namespace {
bool transfer(FILE* f,void* p,size_t n,bool save){
    unsigned char* buf=nullptr;
    if(cudaMallocHost(&buf,lex::CHUNK))return false;
    bool ok=true;
    for(size_t i=0;i<n&&ok;i+=lex::CHUNK){
        size_t len=std::min(n-i,lex::CHUNK);
        auto* dev=static_cast<unsigned char*>(p)+i;
        if(save)ok=!cudaMemcpy(buf,dev,len,cudaMemcpyDeviceToHost)&&fwrite(buf,1,len,f)==len;
        else ok=fread(buf,1,len,f)==len&&!cudaMemcpy(dev,buf,len,cudaMemcpyHostToDevice);
    }
    cudaFreeHost(buf);return ok;
}
}
int lex_save(Lex* l,const char* path,bool final,uint64_t steps){
    if(!l||!l->train||l->offset||!path||cudaStreamSynchronize(l->s))return -1;
    lex::Header h{lex::MAGIC+uint64_t(l->context),steps,l->cfg,l->d,int(final)};
    if(final&&l->cfg.bits>=24){
        const std::string dst=std::string(path)+".p2.zst";
        FILE* f=fopen(dst.c_str(),"wbx");
        if(!f)return -1;
        bool ok=weights::frames<true>(f,&h,sizeof(h),size_t(l->rows)*sizeof(lex::Row),
            [&](size_t off,unsigned char* out,size_t size){
                return cudaMemcpy(out,reinterpret_cast<unsigned char*>(l->table)+off,size,cudaMemcpyDeviceToHost)==cudaSuccess;
            });
        ok=!fclose(f)&&ok;
        if(!ok)remove(dst.c_str());
        return ok?0:-1;
    }
    FILE* f=fopen(path,"wbx");
    if(!f)return -1;
    bool ok=fwrite(&h,1,sizeof(h),f)==sizeof(h)&&
        transfer(f,l->table,l->rows*sizeof(lex::Row),true)&&
        (final||transfer(f,l->stats,l->rows*sizeof(float2),true));
    ok=!fclose(f)&&ok;
    if(!ok)remove(path);
    return ok?0:-1;
}
int lex_load(Lex* l,const char* path,uint64_t steps,bool final_only){
    if(l&&!l->train)final_only=true;
    if(!l||l->offset||!path||cudaStreamSynchronize(l->s))return -1;
    FILE* f=fopen(path,"rb");
    lex::Header h{};
    if(!f&&errno==ENOENT&&final_only){
        f=fopen((std::string(path)+".p2.zst").c_str(),"rb");
        if(!f)return -1;
        bool ok=weights::frames<false>(f,&h,sizeof(h),size_t(l->rows)*sizeof(lex::Row),
            [&](size_t off,unsigned char* in,size_t size){
                if(!off&&(h.magic!=lex::MAGIC+uint64_t(l->context)||h.steps!=steps||
                   h.cfg.bits!=l->cfg.bits||h.cfg.gain!=l->cfg.gain||h.cfg.lr!=l->cfg.lr||
                   h.cfg.wd!=l->cfg.wd||h.d!=l->d||h.final!=1))return false;
                return cudaMemcpy(reinterpret_cast<unsigned char*>(l->table)+off,in,size,cudaMemcpyHostToDevice)==cudaSuccess;
            });
        return !fclose(f)&&ok?0:-1;
    }
    if(!f)return -1;
    bool ok=fread(&h,1,sizeof(h),f)==sizeof(h)&&h.magic==lex::MAGIC+uint64_t(l->context)&&h.steps==steps&&
        h.cfg.bits==l->cfg.bits&&h.cfg.gain==l->cfg.gain&&h.cfg.lr==l->cfg.lr&&h.cfg.wd==l->cfg.wd&&
        h.d==l->d&&h.final==int(final_only)&&transfer(f,l->table,l->rows*sizeof(lex::Row),false)&&
        (final_only||transfer(f,l->stats,l->rows*sizeof(float2),false))&&fgetc(f)==EOF&&!ferror(f);
    return (!fclose(f)&&ok)?0:-1;
}

int lex_snapshot(Lex* dst,const Lex* src){
    if(!src&&!dst)return 0;
    if(!src||!dst||dst->train||dst->rows!=src->rows||dst->d!=src->d||dst->context!=src->context)return -1;
    return cudaMemcpyAsync(dst->table,src->table,src->rows*sizeof(lex::Row),
                           cudaMemcpyDeviceToDevice,dst->s)==cudaSuccess?0:-1;
}
