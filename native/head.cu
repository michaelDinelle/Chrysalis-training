#include "head.h"
#include <cmath>
#include <cstdint>

// BF16 projections with FP32 accumulation. CE keeps normalized probabilities in
// FP32 and overwrites the chunk with its BF16 logit gradient for the two GEMMs.
namespace {
using bf = __nv_bfloat16;
constexpr int B = 256, C = 2048, S = 8;
struct alignas(16) Eight { bf x[8]; };
inline size_t aligned(size_t n) { return (n + 255) & ~size_t(255); }

__global__ void pack(const int *ids, const Eight *weights, Eight *sub,
                     int *map, int k, int v, int d8) {
    int t = blockIdx.x*B + threadIdx.x;
    for (int j=t; j<k; j+=gridDim.x*B) {
        int id = ids[j];
        if ((unsigned)id >= v || atomicExch(&map[id],j) != -1) atomicExch(&map[v],1);
    }
    for (int i=t; i<k*d8; i+=gridDim.x*B) {
        int row = i/d8, id = ids[row];
        if ((unsigned)id < v) sub[i] = weights[id*d8+i%d8];
    }
}
__global__ void unpack_add(const int *ids, float4 *dw, const float4 *sub,
                           int k, int v, int d4, const int *map) {
    if (map[v] != -1) return;
    for (int i=blockIdx.x*B + threadIdx.x; i<k*d4; i+=gridDim.x*B) {
        int j=ids[i/d4]*d4 + i%d4;
        float4 a=dw[j], b=sub[i];
        dw[j]=make_float4(a.x+b.x,a.y+b.y,a.z+b.z,a.w+b.w);
    }
}

__device__ __forceinline__ float capped(bf x) {
    return 15.0f * tanhf(float(x)*(1.0f/15.0f));
}
__device__ __forceinline__ float slope(float z) {
    float th=z*(1.0f/15.0f);
    return 1.0f-th*th;
}
__device__ __forceinline__ void consider(float x,int i,float& best,int& arg) {
    if (x>best || (x==best && i<arg)) { best=x; arg=i; }
}

// All logits after softcap lie in [-15,15]. Even 65536*exp(15) fits
// comfortably in FP32, so a separate row maximum is unnecessary for CE.
template<bool train, bool top>
__global__ void ce(Head p, int offset, bf *buffer, const int *map) {
    int t=threadIdx.x, lane=t&31, warp=t>>5;
    int n=offset+blockIdx.x;
    bf *row=buffer+size_t(blockIdx.x)*p.k;
    Eight *vec=reinterpret_cast<Eight*>(row);
    float acc=0, best=-1e20f;
    int arg=0;
    for (int i=t; i<p.k/8; i+=B) {
        Eight a=vec[i];
        #pragma unroll
        for (int j=0; j<8; ++j) {
            float z=capped(a.x[j]);
            acc += __expf(z);
            if constexpr(top) consider(z,8*i+j,best,arg);
        }
    }
    #pragma unroll
    for (int i=16; i; i>>=1) {
        acc+=__shfl_xor_sync(0xffffffff,acc,i);
        if constexpr(top)
            consider(__shfl_xor_sync(0xffffffff,best,i),__shfl_xor_sync(0xffffffff,arg,i),best,arg);
    }
    __shared__ float totals[B/32], maxima[B/32], grad[S], norm;
    __shared__ int argmax[B/32], target[S];
    if (!lane) {
        totals[warp]=acc;
        if constexpr(top) { maxima[warp]=best; argmax[warp]=arg; }
    }
    __syncthreads();
    if (t==0) {
        float sum=0;
        #pragma unroll
        for (int i=0; i<B/32; ++i) {
            sum+=totals[i];
            if constexpr(top) consider(maxima[i],argmax[i],best,arg);
        }
        float lse=logf(sum);
        bool mixed=p.gate && (!p.mem_ids || p.mem_ids[n*p.r]>=0);
        float g=mixed?p.gate[n]:0.0f;
        float u=__expf(-fabsf(g));
        float gate=mixed?(g>=0?1.0f:u)/(1.0f+u):0.0f;
        float log_neural=mixed?(-fmaxf(0.0f,g)-log1pf(u)):0.0f;
        float log_memory=mixed?(fminf(0.0f,g)-log1pf(u)):0.0f;
        if constexpr(top) {
            if (mixed) {
                float neural=__expf(log_neural-lse);
                best=neural*__expf(best);
                for(int i=0; i<p.r; ++i){
                    int id=p.mem_ids[n*p.r+i];
                    if((unsigned)id < p.v)
                        consider(neural*__expf(capped(row[id]))+gate*p.mem_probs[n*p.r+i],id,best,arg);
                }
            }
            p.top1[n]=arg;
        }
        int base=n*p.s, count=0;
        bool bad=map && map[p.v]!=-1;
        for (int j=0; j<p.s; ++j) {
            int id=p.y[base+j];
            int c=(unsigned)id<p.v ? (map?map[id]:id) : -1;
            bad |= id!=-1 && c<0;
            target[j]=c;
            count+=(c>=0);
        }
        float mass=0, loss=0, dg=0;
        float inv=count?1.0f/count:0.0f;
        for (int j=0; j<p.s; ++j) {
            int id=target[j];
            float value=0, coef=0;
            if (id>=0) {
                float w=p.weight ? p.weight[base+j] : inv;
                float a=log_neural+capped(row[id])-lse;
                float m=mixed?p.memory[base+j]:0.0f;
                float posterior=1;
                value=a;
                if (m>0) {
                    float b=log_memory+logf(m), q=__expf(-fabsf(a-b));
                    value=fmaxf(a,b)+log1pf(q);
                    posterior=(a>=b?1.0f:q)/(1.0f+q);
                }
                loss-=w*value;
                coef=w*posterior;
                mass+=coef;
                dg+=w*(gate-(1.0f-posterior));
            }
            if (p.logp) p.logp[base+j]=value;
            if constexpr(train) grad[j]=coef;
        }
        p.loss[n]=bad?__int_as_float(0x7fc00000):loss;
        if constexpr(train) {
            if (p.dgate) p.dgate[n]=dg*p.scale;
            norm=mass/sum*p.scale;
            // Only S<=8 positives need subtraction. Combine repeated labels in
            // the row before writing, keeping the dense pass independent of S.
            for(int j=0; j<p.s; ++j) if(target[j]>=0) {
                for(int i=j+1;i<p.s;++i) if(target[i]==target[j]) {
                    grad[j]+=grad[i]; target[i]=-1;
                }
                float z=capped(row[target[j]]);
                grad[j]=(__expf(z)*norm-grad[j]*p.scale)*slope(z);
            }
        }
    }
    if constexpr(train) {
        __syncthreads();
        float scale=norm;
        for (int i=t; i<p.k/8; i+=B) {
            Eight a=vec[i];
            #pragma unroll
            for (int j=0; j<8; ++j) {
                float z=capped(a.x[j]);
                a.x[j]=bf(__expf(z)*scale*slope(z));
            }
            vec[i]=a;
        }
        __syncthreads();
        if (t<p.s && target[t]>=0) row[target[t]]=bf(grad[t]);
    }
}

int gemm(cublasHandle_t h,cublasOperation_t a,cublasOperation_t b,int m,int n,int k,
         const bf* x,int ldx,const bf *y,int ldy,void* z,int ldz,bool fp32,bool add) {
    constexpr float one=1.0f,zero=0.0f;
    auto status=cublasGemmEx(h,a,b,m,n,k,&one,x,CUDA_R_16BF,ldx,y,CUDA_R_16BF,ldy,
                            add?&one:&zero,z,fp32?CUDA_R_32F:CUDA_R_16BF,ldz,
                            CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
    return status == CUBLAS_STATUS_SUCCESS ? 0 : 1000 + int(status);
}
} // namespace

extern "C" size_t head_bytes(int n,int d,int v,int k) {
    size_t rows=n<C?n:C;
    return aligned(rows*k*sizeof(bf))+(k<v ? aligned(size_t(k)*d*sizeof(bf))+
        aligned(size_t(k)*d*sizeof(float))+aligned(size_t(v+1)*sizeof(int)) : 0);
}

extern "C" int head(cublasHandle_t handle,cudaStream_t stream,const Head& p,void* workspace) {
    int n=p.n,k=p.k,d=p.d,v=p.v;
    bool train=p.dh!=nullptr;
    if (!handle || !workspace || !p.h || !p.w || !p.y || !p.loss ||
        n<1 || d<8 || (d&7) || k<8 || (k&7) || k>v || v>65536 ||
        (p.s!=1 && p.s!=2 && p.s!=4 && p.s!=S) || (p.candidates!=nullptr)!=(k<v) ||
        train!=(p.dw!=nullptr) || (train && (p.top1 || p.logp)) || (!train && k!=v) ||
        (p.gate && (!p.memory || (train && !p.dgate) || (p.mem_ids && p.r<=0) ||
          (p.top1 && (!p.mem_ids || !p.mem_probs))))) return -1;
    bf *scratch=static_cast<bf*>(workspace);
    auto *sub=reinterpret_cast<bf*>(static_cast<char*>(workspace)+aligned(size_t(n<C?n:C)*k*sizeof(bf)));
    const bf *w=p.w;
    float *dw=p.dw;
    int *map=nullptr;
    if(k<v) {
        w=sub;
        dw=reinterpret_cast<float*>(reinterpret_cast<char*>(sub)+aligned(size_t(k)*d*sizeof(bf)));
        map=reinterpret_cast<int*>(reinterpret_cast<char*>(dw)+aligned(size_t(k)*d*sizeof(float)));
        auto err=cudaMemsetAsync(map,0xff,(v+1)*sizeof(int),stream);
        if(err!=cudaSuccess) return int(err);
        pack<<<1024,B,0,stream>>>(p.candidates,reinterpret_cast<const Eight*>(p.w),
            reinterpret_cast<Eight*>(sub),map,k,v,d/8);
    }
    // Keep intermediate logits in the 5090 cache when the readout is bandwidth-bound.
    const int chunk=k>=49152 ? (d<=256 ? 512:C) : (k>=28672 ? 1024:C);
    int rc;
    for(int i=0;i<n;i+=chunk) {
        int rows=n-i<chunk?n-i:chunk;
        const bf *x=p.h+size_t(i)*d;
        if ((rc=gemm(handle,CUBLAS_OP_T,CUBLAS_OP_N,k,rows,d,w,d,x,d,scratch,k,false,false))) return rc;
        if (train) {
            ce<true,false><<<rows,B,0,stream>>>(p,i,scratch,map);
            if ((rc=gemm(handle,CUBLAS_OP_N,CUBLAS_OP_N,d,rows,k,w,d,scratch,k,
                         p.dh+size_t(i)*d,d,false,false))) return rc;
            if ((rc=gemm(handle,CUBLAS_OP_N,CUBLAS_OP_T,d,k,rows,x,d,scratch,k,
                         dw,d,true,i!=0 || k==v))) return rc;
        } else if(p.top1) ce<false,true><<<rows,B,0,stream>>>(p,i,scratch,nullptr);
        else ce<false,false><<<rows,B,0,stream>>>(p,i,scratch,nullptr);
    }
    if(k<v)
        unpack_add<<<1024,B,0,stream>>>(p.candidates,reinterpret_cast<float4*>(p.dw),
                                      reinterpret_cast<float4*>(dw),k,v,d/4,map);
    return int(cudaGetLastError());
}
