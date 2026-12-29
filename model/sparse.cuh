#pragma once
#include "mix.cuh"
#include <cub/device/device_radix_sort.cuh>
namespace first {
size_t grouped_bytes();
void grouped(Stream,void*,const int*,const B*,const B*,void*,int,int,int);
__global__ void sqrelu(const B* x,B* y,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n){float v=fmaxf(0,float(x[i]));y[i]=B(v*v);}
}
struct MLP {
    B *x,*pre,*act,*out;
    B* forward(Context& c,const string& t,B* in){
        int n=c.n*c[t+"up.weight"].r;
        x=in;pre=c.fwd(t+"up.weight",x);
        act=c.slots.get<B>(n);
        sqrelu<<<divup(n),256,0,c.s>>>(pre,act,n);
        out=c.fwd(t+"down.weight",act);
        return out;
    }
    B* backward(Context&,const string&,B*);
};
struct Route {int inverse;float weight;};
__global__ void select_expert(const B* scores,const float* bias,unsigned char* keys,int* arange,Route* route,float* history){
    int t=blockIdx.x, j=threadIdx.x;
    float r=float(scores[t*E+j]),u=sqrtf(r>20.f?r:log1pf(expf(r)));
    if(history&&!(t&3))history[t/4*E+j]=u;
    __shared__ float s[E],undisturbed[E];
    __shared__ int order[A];
    s[j]=u+bias[j];undisturbed[j]=u;
    __syncthreads();
    for(int i=0;i<A;i++){
        float m=s[j];
        #pragma unroll
        for(int k=16;k;k/=2)m=fmaxf(m,__shfl_xor_sync(~0u,m,k));
        __shared__ float z[4];
        if(!(j%32))z[j/32]=m;
        __syncthreads();
        if(!j){
            float high=fmaxf(fmaxf(z[0],z[1]),fmaxf(z[2],z[3]));
            order[i]=E;
            z[0]=high;
        }
        __syncthreads();
        if(s[j]==z[0])atomicMin(order+i,j);
        __syncthreads();
        if(order[i]==j)s[j]=-INFINITY;
        __syncthreads();
    }
    if(j<A){
        int r=t*A+j;
        keys[r]=order[j];arange[r]=r;
        route[r].weight=undisturbed[order[j]]/(undisturbed[order[0]]+undisturbed[order[2]]+undisturbed[order[1]])*2.5f;
    }
}
__global__ void starts(const unsigned char* sorted,int* off,int count,float* load){
    int i=threadIdx.x;
    int a=0,b=count;
    while(a<b){int k=(a+b)/2;if(sorted[k]<i)a=k+1;else b=k;}
    off[i]=a;__syncthreads();
    if(i<E&&load)load[i]+=off[i+1]-a;
}
__global__ void gather_expert(const B* x,const int* order,Route* route,B* y,int rows){
    int i=blockIdx.x*blockDim.x+threadIdx.x,r=i/(D/8);
    if(r>=rows)return;
    int p=order[r];
    if(i%(D/8)==0)route[p].inverse=r;
    reinterpret_cast<float4*>(y)[i]=reinterpret_cast<const float4*>(x)[(p/A)*(D/8)+i%(D/8)];
}
__global__ void combine_expert(const B* outputs,const B* shared,const Route* choices,float* y,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*D)return;
    float v=0;
    #pragma unroll
    for(int k=0;k<A;k++){Route r=choices[i/D*A+k];v+=__fmul_rn(r.weight,float(outputs[r.inverse*D+i%D]));}
    y[i]=v+float(shared[i]);
}
struct Experts {
    B *x,*r,*group,*pre,*act,*values;
    int *order,*off;
    unsigned char* keys;
    Route* route;
    float* out;
    MLP shared;
    void* plan;
    float* forward(Context& c,const string& t,B* in,float* history){
        Scope scope(c.tmp);
        int n=c.n,m=n*A;
        x=in;
        r=c.fwd(t+"router.weight",x);
        auto* un=c.tmp.get<int>(m);
        auto* sorted=c.tmp.get<unsigned char>(m);
        keys=c.slots.get<unsigned char>(m);order=c.slots.get<int>(m);
        off=c.slots.get<int>(E+1);route=c.slots.get<Route>(m);
        select_expert<<<n,E,0,c.s>>>(r,c[t+"bias"].w,keys,un,route,history);
        size_t bytes=0;
        CUDA1(cub::DeviceRadixSort::SortPairs(nullptr,bytes,keys,sorted,un,order,m,0,7,c.s));
        auto* tmp=c.tmp.get<char>(bytes);
        CUDA1(cub::DeviceRadixSort::SortPairs(tmp,bytes,keys,sorted,un,order,m,0,7,c.s));
        starts<<<1,E+1,0,c.s>>>(sorted,off,m,history?c[t+"load"].w:nullptr);
        group=c.slots.get<B>(m*D);pre=c.slots.get<B>(m*FH);act=c.slots.get<B>(m*FH);values=c.slots.get<B>(m*D);
        plan=c.slots.get<char>(grouped_bytes());
        gather_expert<<<divup(m*D/8),256,0,c.s>>>(x,order,route,group,m);
        grouped(c.s,plan,off,group,c[t+"w_gu"].b,pre,FH,D,0);
        sqrelu<<<divup(m*FH),256,0,c.s>>>(pre,act,m*FH);
        grouped(c.s,plan,off,act,c[t+"w_down"].b,values,D,FH,0);
        auto* y=shared.forward(c,t+"shared.",x);
        out=c.slots.get<float>(n*D);
        combine_expert<<<n,D,0,c.s>>>(values,y,route,out,n);
        c.sample(t+"assign",keys,n*3);
#ifdef CHECK_FIRST
        if(!c.trace.empty()){
            auto v=download(route,m,c.s);
            std::ofstream(c.trace+"/"+t+"route",std::ios::binary).write((char*)v.data(),m*sizeof(Route));
            c.sample(t+"outputs",values,m*D);
        }
#endif
        return out;
    }
    B* backward(Context&,const string&,float*);
};
}
