#pragma once
#include "tensor.cuh"
#include "recurrent.cuh"
#include <math_constants.h>

// Batch-one inference only. Keep training and held-out scoring on their
// existing packed path. K/V are indexed by execution depth, not weight ID:
// a recurrent layer with tied weights still sees a different hidden state.
namespace kv {
struct Step {
    int last,tail[3],pos[3];
};
enum Mode { Off, Recompute, Prefill, Append };
struct Cache {
    std::vector<int> prefix;
    Step* device=nullptr;
    float2* state=nullptr;
    B* storage=nullptr;
    int capacity=0,start=-1;
    size_t bytes=0,carry_bytes=0;
    float4* summary=nullptr;
    bool enabled=true;

    Cache()=default;
    Cache(const Cache&)=delete;
    ~Cache(){if(storage)cudaFree(storage);}

    void reserve(int need,int depth,int recurrent,int width,Arena& arena,Stream stream) {
        if(!state&&recurrent)state=arena.get<float2>(size_t(recurrent)*width/2);
        if(need<=capacity)return;
        if(!device)device=arena.get<Step>(1);
        // Keep the physical pitch a whole number of 128-token tiles even
        // after multiple 1.5x growth events. All heads use the same stride.
        const int next=std::min(16384,blocks(std::max(need+128,capacity*3/2),256)*256);
        const size_t amount=size_t(2)*depth*next*width*sizeof(B);
        B* grown=nullptr;
        const size_t stride=size_t(width)*8,tiles=blocks(next,hseq::T);
        CU(cudaMalloc(&grown,amount+recurrent*stride*tiles));
        auto* sums=reinterpret_cast<float4*>((char*)grown+amount);
        CU(cudaMemsetAsync(grown,0,amount,stream));
        if(storage){
            if(!prefix.empty()){
                CU(cudaMemcpy2DAsync(grown,next*width*sizeof(B),storage,capacity*width*sizeof(B),
                                    prefix.size()*width*sizeof(B),2*depth,cudaMemcpyDeviceToDevice,stream));
                if(recurrent)CU(cudaMemcpy2DAsync(sums,tiles*stride,summary,blocks(capacity,hseq::T)*stride,
                          blocks(prefix.size(),hseq::T)*stride,recurrent,cudaMemcpyDeviceToDevice,stream));
                CU(cudaStreamSynchronize(stream));
            }
            CU(cudaFree(storage));
        }
        storage=grown;capacity=next;bytes=amount;
        summary=sums;carry_bytes=recurrent*(stride*tiles+width*sizeof(float));
    }
    B* keys(int layer,int d) const{return storage+size_t(2)*layer*capacity*d;}
    B* values(int layer,int d) const{return keys(layer,d)+capacity*d;}
};

__global__ void stage(const Step* step,int* tokens,int* pos,int* which) {
    int j=step->last;
    tokens[j]=step->tail[2];pos[j]=j;which[0]=j;
}
__global__ void write_row(const B* src,B* keys,B* values,const int* last,int d){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int stride=d/8;
    if(i>=2*stride)return;
    auto* dst=reinterpret_cast<float4*>(i<stride?keys:values);
    dst[(*last)*stride+i%stride]=reinterpret_cast<const float4*>(src)[i];
}


__device__ __forceinline__ void mma(float& a,float& b,float& c,float& d,
                                    unsigned w0,unsigned w1,unsigned w2,unsigned w3,
                                    unsigned x0,unsigned x1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(a),"+f"(b),"+f"(c),"+f"(d)
                 : "r"(w0),"r"(w1),"r"(w2),"r"(w3),"r"(x0),"r"(x1));
}

// Fixed k-order for narrow interactive GEMMs. Some implementations of
// gemm() split the k reduction at short prompt lengths but not long ones.
// A cached projection must not change just because the prompt grew.
template<bool Single>
__global__ void thin(const B* w,const B* x,B* y,int rows,int width,int n) {
    int warp=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    int g=(threadIdx.x>>2)&7, t=threadIdx.x&3, r=(Single?8:16)*warp+g;
    if (r>=rows)return;
    int j0=8*blockIdx.y;
    const unsigned *v=(const unsigned*)(x+min(j0+g,n-1)*width)+t;
    const unsigned *p=(const unsigned*)(w+r*width)+t;
    float a=0,b=0,c=0,d=0;
    #pragma unroll 4
    for(int j=0;j<width/2;j+=8) {
        if constexpr(Single)mma(a,b,c,d,p[j],p[j],p[j+4],p[j+4],v[j],v[j+4]);
        else mma(a,b,c,d,p[j],p[j+width*4],p[j+4],p[j+width*4+4],v[j],v[j+4]);
    }
    if constexpr(Single){if(!t)y[r]=B(a);return;}
    int o=j0+2*t;
    if(o<n){y[o*rows+r]=B(a);y[o*rows+r+8]=B(c);}
    if(o+1<n){y[(o+1)*rows+r]=B(b);y[(o+1)*rows+r+8]=B(d);}
}
inline void project(Stream s,const Mat& mat,const B* in,B* out,int n=1){
    if(n==1)thin<true><<<blocks(mat.r,16),64,0,s>>>(mat.w,in,out,mat.r,mat.c,n);
    else thin<false><<<dim3(blocks(mat.r,32),blocks(n,8)),64,0,s>>>(mat.w,in,out,mat.r,mat.c,n);
}

// Store the newest Q/K pair and score only this query. Reuse the regular
// pointer's masking and duplicate-ID aggregation, including the gate-off
// result for an empty prefix.
__global__ void pointer_row(const B* cur,B* rows,float* scores,const int* last){
    using namespace localcp;
    int j=16*(blockIdx.x*2+threadIdx.x/32)+(threadIdx.x%32)/4;
    int lane=threadIdx.x&31,u=lane&3,t=*last,k=t-W+j;
    if(!blockIdx.x && threadIdx.x<32 && cur!=rows+t*QK){
        auto* dst=reinterpret_cast<B2*>(rows+t*QK);
        auto* src=reinterpret_cast<const B2*>(cur);
        dst[lane]=src[lane];dst[D/2+lane]=src[D/2+lane];
    }
    // The ordinary Pointer reserves W zeroed QK entries before its base.
    const unsigned *w=(const unsigned*)(rows+k*QK+D)+u;
    const unsigned *v=(const unsigned*)cur+u;
    float a=0,b=0,c=0,d=0;
    #pragma unroll
    for(int i=0;i<D/2;i+=8)mma(a,b,c,d,w[i],w[i+4*QK],w[i+4],w[i+4*QK+4],v[i],v[i+4]);
    if(!u){scores[t*P+t%T+j]=SCALE*a;scores[t*P+t%T+j+8]=SCALE*c;}
}

inline void copy_pointer(localcp::Pointer& p,Stream s,const B* hidden,int d,int n,bool append,
                         const int* tokens,const int* pos,const int* last,
                         int* ids,float* weights,float* prior) {
    // One query can see at most W previous keys. Apply a fixed-order projection
    // to its visible window on prefill, then update only the new pair.
    int count=append?1:std::min(n,localcp::W+1);
    B* out=append?p.raw:p.qk+(n-count)*localcp::QK;
    project(s,p.projection,hidden-(count-1)*d,p.raw,count);
    rms_warp<localcp::D,false><<<blocks(2*count,8),256,0,s>>>(p.raw,nullptr,nullptr,out,2*count);
    pointer_row<<<localcp::W/32,64,0,s>>>(out+(count-1)*localcp::QK,p.qk,p.scores,last);
    localcp::distribution<<<1,localcp::W,0,s>>>(p.scores,tokens,pos,last,nullptr,nullptr,ids,weights);
    CU(cudaMemsetAsync(prior,0,sizeof(float),s));
}

// A single query cannot saturate FA2's 128-query tiles. Compute scores in
// parallel over keys, preserving the prefill MMA order, then use the same
// reverse-tile softmax recurrence and BF16 probability rounding as FA2.
template<int H,int T>
__global__ void scores(const B* q,const B* k,float* logits,float* maxima,int d,
                       int capacity,const int* last){
    int block=blockIdx.x,head=blockIdx.y, start=block*T;
    if(start>*last)return;
    int g=threadIdx.x/4,t=threadIdx.x%4;
    int row=start+16*(g/8)+(g%8);
    const unsigned *w=(const unsigned*)(k+row*d+head*H)+t;
    const unsigned *x=(const unsigned*)(q+head*H)+t;
    float a=0,b=0,c=0,e=0;
    #pragma unroll
    for(int i=0;i<H/2;i+=8)mma(a,b,c,e,w[i],w[i+4*d],w[i+4],w[i+4*d+4],x[i],x[i+4]);
    if(row>*last)a=-CUDART_INF_F;
    if(row+8>*last)c=-CUDART_INF_F;
    if(!t){logits[head*capacity+row]=a;logits[head*capacity+row+8]=c;}
    float hi=fmaxf(a,c);
    #pragma unroll
    for(int j=16;j>=4;j/=2)hi=fmaxf(hi,__shfl_xor_sync(~0u,hi,j));
    __shared__ float buf[T/16];
    if(!(threadIdx.x&31))buf[threadIdx.x/32]=hi;
    __syncthreads();
    if(!threadIdx.x){
        #pragma unroll
        for(int j=1;j<T/16;j++)hi=fmaxf(hi,buf[j]);
        maxima[head*gridDim.x+block]=hi;
    }
}
template<int T>
__global__ void exponentiate(float* logits,const float* maxima,float* rescale,
                             float scale,const int* last){
    int h=blockIdx.y,b=blockIdx.x,end=*last/T;
    if(b>end)return;
    int at=h*gridDim.x;
    float prev=-CUDART_INF_F;
    for(int i=b+1+threadIdx.x%32;i<=end;i+=32)prev=fmaxf(prev,maxima[at+i]);
    #pragma unroll
    for(int i=16;i;i/=2)prev=fmaxf(prev,__shfl_xor_sync(~0u,prev,i));
    float high=fmaxf(prev,maxima[at+b]);
    if(!threadIdx.x)rescale[at+b]=exp2f((prev-high)*scale);
    int t=(at+b)*T+threadIdx.x;
    logits[t]=exp2f(logits[t]*scale-high*scale);
}

__device__ __forceinline__ unsigned pair(B x,B y){
    B2 v=__halves2bfloat162(x,y);
    return reinterpret_cast<const unsigned&>(v);
}
template<int H,int T>
__global__ void aggregate(const float* prob,const float* rescale,const B* val,B* y,
                          int d,int capacity,const int* last) {
    int head=blockIdx.y,col=blockIdx.x*8;
    int t=threadIdx.x%4,g=threadIdx.x/4;
    float a=0,b=0,c=0,e=0,sum=0;
    int len=*last+1;
    for(int block=(len-1)/T;block>=0;--block){
        int j=head*(capacity/T)+block;
        float f=rescale[j];
        a*=f;b*=f;c*=f;e*=f;sum*=f;
        #pragma unroll
        for(int k=0;k<T;k+=16){
            int r=block*T+k+t*2;
            const B *w=val+r*d+head*H+col+g;
            float2 p=reinterpret_cast<const float2*>(prob+j*T+k)[t];
            float2 q=reinterpret_cast<const float2*>(prob+j*T+k+8)[t];
            unsigned p0=pair(B(p.x),B(p.y)), p1=pair(B(q.x),B(q.y));
            unsigned v0=pair(w[0],w[d]),v1=pair(w[8*d],w[9*d]);
            sum+=p.x;sum+=p.y;sum+=q.x;sum+=q.y;
            mma(a,b,c,e,p0,p0,p1,p1,v0,v1);
        }
    }
    sum+=__shfl_xor_sync(~0u,sum,2);sum+=__shfl_xor_sync(~0u,sum,1);
    float inv=1.f/sum;
    if(!g)put2(y,head*(H/2)+col/2+t,inv*a,inv*b);
}
template<int H,int T>
void attend(Stream s,const B* q,const B* k,const B* v,B* out,B* tmp,int d,int cap,
            const int* last,float scale){
    float* prob=reinterpret_cast<float*>(tmp);
    float* mx=prob+cap*(d/H);
    float* scalars=mx+(cap/T)*(d/H);
    dim3 grid(cap/T,d/H);
    scores<H,T><<<grid,2*T,0,s>>>(q,k,prob,mx,d,cap,last);
    exponentiate<T><<<grid,T,0,s>>>(prob,mx,scalars,scale*1.4426950408889634f,last);
    aggregate<H,T><<<dim3(H/8,d/H),32,0,s>>>(prob,scalars,v,out,d,cap,last);
}
// HSEQ's training scan composes 32-token affine summaries in groups of
// eight. Replay its ordered prefix exactly when crossing a tile boundary.
// Simply carrying h across the boundary is mathematically correct but changes
// the FP32 grouping. The 16,384-token limit is one 512-tile interval.
__device__ inline float2 tile_base(const float4* sums,int tiles,int col,int cols){
    float4 tree[6];
    int groups=tiles/8;
    for(int seen=0;seen<groups;seen++){
        float4 r=make_float4(1,0,1,0);
        int at=(groups-seen-1)*8;
        #pragma unroll
        for(int j=0;j<8;j++)r=hseq::after(sums[(at+j)*cols+col],r);
        int k=0;
        while(seen&(1<<k)){r=hseq::after(tree[k],r);k++;}
        tree[k]=r;
    }
    float2 h=make_float2(0,0);
    #pragma unroll
    for(int k=0;k<6;k++)if(groups&(1<<k))h=hseq::apply(tree[k],h);
    for(int i=groups*8;i<tiles;i++)h=hseq::apply(sums[i*cols+col],h);
    return h;
}

// Distinct carries for every *executed* layer, even when passes share
// weights. Prefill emits h[t-1] in scratch. Complete its last update once,
// before the next layer overwrites that scratch. Append advances only once.
__global__ void carry(const B* raw,const int* position,const float2* before,
                      float2* after,float4* sums,B* out,int cols,bool delay){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=cols)return;
    int t=position[0],tile=t/hseq::T;
    float2 q=get2(raw,j),k=get2(raw,j+cols),v=get2(raw,j+2*cols);
    float bias=float(2*(j&3))*1.5f-6.f;
    float fx=t?hseq::logistic(k.x+bias):0.f,fy=t?hseq::logistic(k.y+bias+1.5f):0.f;
    float4 m=make_float4(sqrtf(fx),sqrtf(1.f-fx)*v.x,sqrtf(fy),sqrtf(1.f-fy)*v.y);
    float2 a=before[j];
    int i=tile*cols+j;
    if(out){
        if(t%hseq::T)sums[i]=hseq::after(m,sums[i]);
        else {a=tile_base(sums,tile,j,cols);sums[i]=m;}
    }
    float2 b=hseq::apply(m,a);
    after[j]=b;
    if(out) {
        float2 z=delay?a:b;
        put2(out,j,2*hseq::logistic(q.x)*z.x,2*hseq::logistic(q.y)*z.y);
    }else if(t<hseq::T)sums[j]=make_float4(0,b.x,0,b.y);
}
} // namespace kv
