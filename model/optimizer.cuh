#pragma once
#include "objective.cuh"
#include <mma.h>
namespace first {
struct Rates {
    int step;
    double fraction,mom;
    float lr,clip;
    bool tune;
};
struct AdamSpec {
    float lr,decay,beta1,beta2,epsilon;
    bool cautious;
};
inline AdamSpec hyper(Rule type,Rates v){
    if(v.tune && type!=Bigrams&&type!=Memory)return {v.lr,0,.9f,.95f,1.e-8f,false};
    double lr=.004,wd=.1,b2=.95;
    switch(type){
        case Query:lr=.0004;wd=0;break;
        case Embed:lr=.1;wd=0;break;
        case NoDecay:wd=0;break;
        case Mult:wd=.002;break;
        case Pointer:wd=.005*.004;b2=.99;break;
        case PtrNoDecay:wd=0;b2=.99;break;
        case Memory:lr=.2*std::sqrt(3.);b2=.995;wd=.001;break;
        case Bigrams:lr=.008*70.;wd=.005*5;break;
        default:break;
    }
    if(v.tune)lr=v.lr;
    return {float(lr*(v.tune?1.:v.fraction)),float(wd),.9f,float(b2),1.e-10f,type==Bigrams};
}
template<class T> __global__ void norm_terms(const T* x,int n,float* sums){
    int i=blockIdx.x*blockDim.x+threadIdx.x;float a=0;
    for(;i<n;i+=gridDim.x*blockDim.x){float v=x[i];a+=v*v;}
    float all=total(a);if(!threadIdx.x)sums[blockIdx.x]=all;
}
__global__ void norm_commit(float* data,int n,bool narrow){
    float v=0;
    for(int j=threadIdx.x;j<n;j+=blockDim.x)v+=data[j];
    float z=sqrtf(total(v));
    if(!threadIdx.x)data[0]=narrow?float(B(z)):z;
}
__global__ void combine_norm(float* const* parts,int count,float clip,float* stats){
    float sum=0;for(int j=threadIdx.x;j<count;j+=blockDim.x){float t=*parts[j];sum+=t*t;}
    float value=sqrtf(total(sum));
    if(!threadIdx.x){stats[1]=value;stats[2]=fminf(1.f,clip/(value+1.e-6f));}
}
__global__ void adam(float* w,float* grad,float* mu,float* v,int n,AdamSpec a,float first,float second,const float* scale){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    float g=grad[i]*(scale?*scale:1.f);
    float m=mu[i]+(g-mu[i])*(1.f-a.beta1);
    float q=v[i]*a.beta2+g*g*(1.f-a.beta2);
    w[i]=w[i]*(1.f-a.lr*a.decay)-first*m/(sqrtf(q)/second+a.epsilon);
    mu[i]=m;v[i]=q;grad[i]=0;
}
template<class T,int C>
__global__ void row_opt(T* w,T* grad,float* v,int n,AdamSpec a,float rate,const float* scale){
    int r=blockIdx.x*blockDim.x/32+threadIdx.x/32;
    if(r>=n)return;
    int i=r*C+(threadIdx.x&31);
    float x[C/32],g[C/32],sq=0;
    #pragma unroll
    for(int j=0;j<C/32;j++){
        g[j]=float(T(float(grad[i+j*32])*(scale?*scale:1.f)));sq+=g[j]*g[j];
        x[j]=float(w[i+j*32]);
    }
    float q=v[r]*a.beta2+warp(sq)/C*(a.cautious?.05f:.005f);
    if(!(threadIdx.x&31))v[r]=q;
    #pragma unroll
    for(int j=0;j<C/32;j++){
        float u=g[j]/(sqrtf(q)+a.epsilon)*rate;
        float decay=a.cautious?(u*x[j]>0?a.lr*a.lr*a.decay:0.f):a.lr*a.decay;
        w[i+j*32]=T(x[j]-(u+decay*x[j]));grad[i+j*32]=T(0.f);
    }
}
void adam_step(Context& c,Param& a,Rates r,const float* clip){
    AdamSpec o=hyper(a.rule,r);
    if(a.rule==Memory||a.rule==Bigrams){
        float size=o.lr*sqrtf(1.f-powf(o.beta2,float(r.step)));
        if(a.rule==Bigrams)row_opt<B,D><<<divup(a.n/D,4),128,0,c.s>>>(a.b,a.bg,a.v,a.n/D,o,size,clip);
        else row_opt<float,K><<<divup(a.n/K,4),128,0,c.s>>>(a.w,a.g,a.v,a.n/K,o,size,clip);
        return;
    }
    float first=o.lr/(1.-std::pow(.9,r.step)),second=std::sqrt(1.-std::pow(o.beta2==.99f?.99:.95,r.step));
    adam<<<divup(a.n),256,0,c.s>>>(a.w,a.g,a.m,a.v,a.n,o,first,second,clip);
}
__global__ void mu_start(float* grad,B* m,B* v,B* x,int n,float keep,float k,float a,float bc,float update,const float* clip){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    float g=grad[i]*(clip?*clip:1.f),u=m[i],d=u-g;
    float b=B(__fadd_rn(__fmul_rn(keep,float(v[i])),__fmul_rn(k,d*d)));
    float z=B(fmaf(update,float(B(g))-u,u));
    x[i]=B(__fadd_rn(g,__fmul_rn(a,z))/(sqrtf(bc*b)+1.e-8f));
    m[i]=B(z);v[i]=B(b);grad[i]=0;
}
__global__ void mu_normalize(B* x,int size){
    int base=blockIdx.x*size,j=threadIdx.x;
    float sq=0;
    for(int i=j;i<size;i+=blockDim.x){float u=x[base+i];sq+=u*u;}
    float mag=float(B(float(B(float(B(sqrtf(total(sq))))*1.01f))+1e-7f));
    for(int i=j;i<size;i+=blockDim.x)x[base+i]=B(float(x[base+i])/mag);
}
__global__ void mu_scale(const B* a,B* b,float c,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)b[i]=B(c*float(a[i]));
}
__global__ void mu_axpy(const B* x,B* y,float k,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)y[i]=B(float(y[i])+float(B(k*float(x[i]))));
}
__global__ void mu_done(float* w,const B* y,int n,float scale,float decay,float lr){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    float u=scale*float(y[i]),p=w[i];
    w[i]=p-lr*(u+(u*p>0.f?decay*p:0.f));
}
void bmm(Context& c,bool ta,bool tb,int m,int n,int k,int count,const B* a,const B* b,B* out){
    float one=1,zero=0;
    CUDA1(cublasGemmStridedBatchedEx(c.blas,ta?CUBLAS_OP_T:CUBLAS_OP_N,tb?CUBLAS_OP_T:CUBLAS_OP_N,m,n,k,&one,
        a,CUDA_R_16BF,ta?k:m,m*k,b,CUDA_R_16BF,tb?n:k,n*k,&zero,out,CUDA_R_16BF,m,m*n,count,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
}
constexpr double polynomial[5][3]={
    {8.156554524902461,-22.48329292557795,15.878769915207462},
    {4.042929935166739,-2.808917465908714,.5000178451051316},
    {3.8916678022926607,-2.772484153217685,.5060648178503393},
    {3.285753657755655,-2.3681294933425376,.46449024233003106},
    {2.3465413258596377,-1.7097828382687081,.42323551169305323}
};
// A tall 960 x 256 projection can trigger a split reduction. The
// Newton-Schulz iterations amplify its last-bit drift. Accumulate this
// Gram product in increasing K order and round exactly once.
__global__ void tall_gram(const B* x,B* out,int rows,int cols){
    using namespace nvcuda;
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    int r=blockIdx.y*16,t=blockIdx.x*64+warp*16;
    auto* base=x+blockIdx.z*rows*cols;
    wmma::fragment<wmma::matrix_a,16,16,16,__nv_bfloat16,wmma::col_major> a;
    wmma::fragment<wmma::matrix_b,16,16,16,__nv_bfloat16,wmma::row_major> b;
    wmma::fragment<wmma::accumulator,16,16,16,float> u;
    wmma::fill_fragment(u,0.f);
    for(int k=0;k<rows;k+=16){
        wmma::load_matrix_sync(a,base+k*cols+r,cols);
        wmma::load_matrix_sync(b,base+k*cols+t,cols);
        wmma::mma_sync(u,a,b,u);
    }
    __shared__ float scratch[4][256];
    wmma::store_matrix_sync(scratch[warp],u,16,wmma::mem_row_major);
    __syncwarp();
    for(int i=lane;i<256;i+=32)out[(blockIdx.z*cols+r+i/16)*cols+t+i%16]=B(scratch[warp][i]);
}
void muon_step(Context& c,const vector<Param*>& parameters,Rates rates,const float* clip){
    Scope temps(c.tmp);
    auto s=c.s;
    int rows=parameters[0]->r/parameters[0]->heads,cols=parameters[0]->c;
    int rank=std::min(rows,cols),n=0;
    for(auto* p:parameters)n+=p->n;
    int count=n/(rows*cols),cells=count*rank*rank;
    auto *x=c.tmp.get<B>(n),*tmp=c.tmp.get<B>(n);
    auto *g=c.tmp.get<B>(cells),*u=c.tmp.get<B>(cells),*y=c.tmp.get<B>(cells);
    double b=rates.mom,inv=1./(1.-std::pow(b,rates.step));
    int start=0;
    for(auto* p:parameters){
        mu_start<<<divup(p->n),256,0,s>>>(p->g,p->mb,p->vb,x+start,p->n,b,b*(1.-b),b*inv/(1.-b),inv,1.-b,clip);
        start+=p->n;
    }
    mu_normalize<<<count,512,0,s>>>(x,rows*cols);
    for(const auto& term:polynomial){
        bool tall=rows>cols;
        if(rows==960&&cols==256)tall_gram<<<dim3(cols/64,cols/16,count),128,0,s>>>(x,g,rows,cols);
        else bmm(c,!tall,tall,rank,rank,std::max(rows,cols),count,x,x,g);
        mu_scale<<<divup(cells),256,0,s>>>(g,u,term[2],cells);
        bmm(c,false,false,rank,rank,rank,count,g,u,y);
        mu_axpy<<<divup(cells),256,0,s>>>(g,y,term[1],cells);
        if(tall)bmm(c,true,false,cols,rows,cols,count,y,x,tmp);
        else bmm(c,false,false,cols,rows,rows,count,x,y,tmp);
        mu_axpy<<<divup(n),256,0,s>>>(x,tmp,term[0],n);std::swap(x,tmp);
    }
    int off=0;
    for(auto* p:parameters){
        mu_done<<<divup(p->n),256,0,s>>>(p->w,x+off,p->n,.18*std::sqrt(std::max(rows,cols)),.35*rates.fraction,.004*rates.fraction);
        off+=p->n;
    }
}
inline bool skip_gradient(const Param& p,bool bags){
    return p.rule==Fixed||(bags&&p.name.compare(0,8,"pointer.")==0);
}
void optimize(Network& c,Rates rates,float* results){
    Scope scope(c.tmp);
    auto s=c.s;
    bool bag=c.width==8;
    pull_back(c);
    vector<float*> terms;
    std::map<std::pair<int,int>,vector<Param*>> banks;
    for(auto* w:c.p.ordered){
        auto& a=*w;
        if(skip_gradient(a,bag))continue;
        if(a.rule==Muon&&!rates.tune)banks[{a.r/a.heads,a.c}].push_back(w);
        if(a.rule==Mult&&!rates.tune)continue;
        int grid=std::min(2048,divup(a.n));
        auto* u=c.tmp.get<float>(grid);
        if(a.narrow)norm_terms<<<grid,256,0,s>>>(a.bg,a.n,u);
        else norm_terms<<<grid,256,0,s>>>(a.g,a.n,u);
        norm_commit<<<1,256,0,s>>>(u,grid,a.narrow);terms.push_back(u);
    }
    auto** list=c.tmp.get<float*>(terms.size());upload(list,terms.data(),terms.size(),s);
    combine_norm<<<1,256,0,s>>>(list,terms.size(),rates.clip,results);
    for(auto& entry:banks)muon_step(c,entry.second,rates,results+2);
    for(auto* w:c.p.ordered){
        if(skip_gradient(*w,bag)||(w->rule==Muon&&!rates.tune))continue;
        const float* clip=w->rule==Mult&&!rates.tune?nullptr:results+2;
        auto actual=rates;
        if(!rates.tune&&w->name.compare(0,8,"pointer.")==0)actual.step-=c.bags;
        adam_step(c,*w,actual,clip);
    }
    c.p.sync(s);
    CUDA1(cudaPeekAtLastError());
}
} // namespace first
