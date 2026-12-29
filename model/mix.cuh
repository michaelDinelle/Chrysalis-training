#pragma once
#include "state.cuh"
namespace first {
// The original autocast path normalizes in FP32. SiLU and the two
// projections are BF16. Keep the two rounding sites separate.
template<int C>
__global__ void norm(const B* x,const float* w,float* y,B* rounded){
    int j=threadIdx.x,i=blockIdx.x*C+j;
    float v=x[i],r=rsqrtf(row_sq<C>(x+blockIdx.x*C)/C+1e-6f);
    float t=(v*r)*float(B(1.f+w[j]));
    if(y)y[i]=t;
    if(rounded)rounded[i]=B(t);
}
__global__ void activate(const B* in,B* out,int len){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<len){float v=in[j];out[j]=B(v*sig(v));}
}
__global__ void mix_gate(const float* h,const B* gate,B* out,int len,float gain){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<len)out[i]=B(h[i]*gain*float(B(sig(float(gate[i])))));
}
struct Gated {
    B *x,*down,*act,*up,*y,*b;
    float* z;
    B* forward(Context& c,const string& t,B* in){
        int n=c.n;
        x=in;b=c.slots.get<B>(n*D);z=c.slots.get<float>(n*D);
        norm<D><<<n,D,0,c.s>>>(in,c[t+"norm.w"].w,z,b);
        c.sample(t+"norm",z,n*D);
        down=c.fwd(t+"down.weight",b);act=c.slots.get<B>(n*32);
        activate<<<divup(n*32),256,0,c.s>>>(down,act,n*32);
        up=c.fwd(t+"up.weight",act);y=c.slots.get<B>(n*D);
        mix_gate<<<n,D,0,c.s>>>(z,up,y,n*D,2);
        return y;
    }
    B* backward(Context&,const string&,B*);
};
__global__ void short_conv(const B* in,const int* pos,const float* w,B* out,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*1536)return;
    int j=i%1536,t=i/1536;
    float v=0;
    #pragma unroll
    for(int k=0;k<4;k++)if(pos[t]>=3-k)v+=float(in[i-(3-k)*1536])*w[4*j+k];
    out[i]=B(v*sig(v));
}
__global__ void normalize_qk(const B* raw,B* q,B* k,B* v){
    int j=threadIdx.x,t=blockIdx.x/12,head=blockIdx.x%12;
    int i=(t*4+head%4)*K+j;
    float u=raw[blockIdx.x*K+j];
    if(head>=8){v[i]=B(u);return;}
    float den=fmaxf(sqrtf(row_sq<K>(raw+blockIdx.x*K)),1.e-12f);
    (head<4?q:k)[i]=B(u/den);
}
__global__ void delta_gate(const B* a,const B* b,const float* bias,const float* al,B* g,B* beta,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*H)return;
    float v=float(a[i])+bias[i%H];
    g[i]=B(-__expf(al[i%H])*(v>20.f?v:log1pf(__expf(v))));
    beta[i]=B(sig(float(b[i])));
}
__global__ void broadcast_h(const float* state,float* h0,size_t n){
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n)h0[i]=state[i%(H*K*K)];
}
struct Delta {
    B *x,*raw,*conv,*q,*k,*v,*a,*b,*g,*beta,*out,*gate,*gated,*A64;
    float *cumulative,*normed;
    void history(Context& c,B* weights,B* updates,B* states,B* values,const string& t){
        Scope scope(c.tmp);
        auto init=c[t+"h0"].w;
        if(c.docs>1){
            size_t count=size_t(c.docs)*H*K*K;
            auto* many=c.tmp.get<float>(count);
            broadcast_h<<<divup(count),256,0,c.s>>>(init,many,count);init=many;
        }
        CUDA1(fl_h(c.s,4,c.docs*4,1,ptr(k),ptr(updates),ptr(weights),ptr(values),ptr(cumulative),0,ptr(states),ptr(init),0,ptr(c.limits),ptr(c.offset),c.n));
    }
    void prepare(Context& c,const string& t,B* states,B* values){
        Scope scope(c.tmp);
        B *w=c.tmp.get<B>(c.n*512),*u=c.tmp.get<B>(c.n*512);
        CUDA1(fl_wy(c.s,c.chunks,4,1,ptr(k),ptr(v),ptr(beta),ptr(w),ptr(u),ptr(A64),ptr(cumulative),ptr(c.limits),ptr(c.index),c.n));
        history(c,w,u,states,values,t);
    }
    B* forward(Context& c,const string& t,B* input){
        int n=c.n;
        x=input;
        raw=c.fwd(t+"qkv.weight",x);
        conv=c.slots.get<B>(n*1536);
        short_conv<<<divup(n*1536),256,0,c.s>>>(raw,c.pos,c[t+"conv.weight"].w,conv,n);
        c.sample(t+"conv",conv,n*1536);
        q=c.slots.get<B>(n*512);k=c.slots.get<B>(n*512);v=c.slots.get<B>(n*512);
        normalize_qk<<<n*12,128,0,c.s>>>(conv,q,k,v);
        b=c.fwd(t+"b.weight",x);a=c.fwd(t+"a.weight",x);
        g=c.slots.get<B>(n*4);beta=c.slots.get<B>(n*4);
        delta_gate<<<divup(n*4),256,0,c.s>>>(a,b,c[t+"dt_bias"].w,c[t+"A_log"].w,g,beta,n);
        cumulative=c.slots.get<float>(n*4);A64=c.slots.get<B>(n*4*64);
        clear(A64,n*4*64,c.s);
        CUDA1(fl_scan(c.s,c.chunks,4,1,ptr(g),ptr(cumulative),1.4426950408889634f,ptr(c.limits),ptr(c.index),n));
        CUDA1(fl_solve(c.s,c.chunks,4,1,ptr(k),ptr(cumulative),ptr(beta),ptr(A64),ptr(c.limits),ptr(c.index),n));
        out=c.slots.get<B>(n*512);
        {
            Scope scope(c.tmp);
            auto* states=c.tmp.get<B>(size_t(c.chunks)*H*K*K);
            auto* values=c.tmp.get<B>(n*512);
            prepare(c,t,states,values);
            CUDA1(fl_o(c.s,2,c.chunks,H,ptr(q),ptr(k),ptr(values),ptr(states),ptr(cumulative),0,ptr(out),ptr(c.limits),ptr(c.index),Scale,n));
        }
        c.sample(t+"q",q,n*512);c.sample(t+"k",k,n*512);c.sample(t+"o_raw",out,n*512);
        gate=c.fwd(t+"gate.weight",x);gated=c.slots.get<B>(n*512);
        normed=c.slots.get<float>(n*512);
        norm<K><<<n*4,K,0,c.s>>>(out,c[t+"onorm.w"].w,normed,nullptr);
        c.sample(t+"onorm",normed,n*512);
        mix_gate<<<divup(n*512),256,0,c.s>>>(normed,gate,gated,n*512,1.f);
        return c.fwd(t+"o.weight",gated);
    }
    B* backward(Context&,const string&,B*);
};
template<class T>
__global__ void canon(const T* x,const int* pos,const float* w,T* y,int n,int pitch,int offset){
    int t=blockIdx.x,j=threadIdx.x;
    if(t>=n)return;
    int i=t*pitch+j+offset;
    float s=0;
    #pragma unroll
    for(int k=1;k<4;k++)if(pos[t]>=k)s=__fadd_rn(s,__fmul_rn(float(x[i-k*pitch]),w[D*k+j]));
    y[t*D+j]=T(__fadd_rn(__fmul_rn(float(x[i]),1.f+w[j]),s));
}
__global__ void first32(const B* x,B* y,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n*32)y[i]=x[(i/32)*D+i%32];
}
__global__ void memory_pick(B* gate,int* choices,float* probs,int n){
    int u=(blockIdx.x*blockDim.x+threadIdx.x)/32,j=threadIdx.x&31;
    if(u>=2*n)return;
    float a=-INFINITY;
    if(j<24)a=gate[u*24+j];
    float weights[2];
    #pragma unroll
    for(int l=0;l<2;l++){
        float m=a;
        for(int s=16;s;s/=2)m=fmaxf(m,__shfl_xor_sync(~0u,m,s));
        int sel=__ffs(__ballot_sync(~0u,a==m))-1;
        weights[l]=1.f/(1.f+expf(-m));
        if(!j)choices[2*u+l]=sel;
        if(j==sel)a=-INFINITY;
    }
    if(!j){
        float sum=weights[0]+weights[1];
        for(int l=0;l<2;l++)probs[2*u+l]=weights[l]/sum;
    }
}
template<int S>
__global__ void memory_add(const int* x,const I64* map,const int* choices,const float* probs,const B* mix,const float* table,
                           const B* qkv,B* values,float* average,float* memory){
    int h=blockIdx.x,r=h/2,j=threadIdx.x;
    float result=0;
    #pragma unroll
    for(int z=0;z<2;z++){
        int slot=choices[h*2+z],count=0;
        float terms[4]={};
        #pragma unroll
        for(int l=0;l<S;l++){
            int id=x[r*S+l];if(id<0)continue;
            terms[l%4]+=table[(map[id]*24+slot)*K+j];count++;
        }
        float a=(terms[0]+terms[1]+terms[2]+terms[3])/max(1,count);
        average[(h*2+z)*K+j]=a;
        result+=__fmul_rn(a,probs[2*h+z]);
    }
    result*=2*(1.f/(1.f+expf(-float(mix[h]))));
    if(memory)memory[h*K+j]=result;
    values[h*K+j]=B(float(qkv[r*1024+768+h%2*K+j])+float(B(result)));
}
__global__ void rope_norm(const B* raw,const B* key,const int* pos,const float* qn,const float* kn,const float2* phases,B* q,B* k){
    int r=blockIdx.x/6,h=blockIdx.x%6,j=threadIdx.x;
    const B* a=h<4?raw+r*1024+h*K:key+r*D+(h-4)*K;
    float v=a[j];
    float inv=rsqrtf(row_sq<K>(a)/K+1.e-6f);
    const float* scale=h<4?qn:kn;
    float u=v*inv*float(B(1.f+scale[j]));
    if(j<64){
        float2 cs=phases[(pos[r]*32)+(j&31)];
        float b=float(a[j^32])*inv*float(B(1.f+scale[j^32]));
        u=__fadd_rn(__fmul_rn(u,cs.x),__fmul_rn(j<32?-b:b,cs.y));
    }
    if(h<4)q[(r*4+h)*K+j]=B(u);else k[(r*2+h-4)*K+j]=B(u);
}
__global__ void sink_gate(B* a,const float* lse,const float* sink,const B* gate,B* y,int n){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n*512)return;
    int h=i/K;
    a[i]=B(float(a[i])*float(B(sig(lse[h]-sink[h%4]))));
    y[i]=B(float(a[i])*float(B(sig(float(gate[i])))));
}
struct Full {
    B *x,*raw,*kc,*gate,*narrow,*pick,*mix,*q,*k,*v,*out,*gated;
    float *prob,*average,*lse;
    int* choices;
    B* forward(Context& c,const string& t,B* input,float2* phases){
        x=input;int n=c.n;
        gate=c.fwd(t+"gate.weight",x);raw=c.fwd(t+"qkv.weight",x);
        kc=c.slots.get<B>(n*D);
        canon<<<n,D,0,c.s>>>(raw,c.pos,c[t+"canon.w"].w,kc,n,1024,512);
        c.sample(t+"canon",kc,n*D);
        narrow=c.slots.get<B>(n*32);
        first32<<<divup(n*32),256,0,c.s>>>(x,narrow,n);
        pick=c.slots.get<B>(n*48);
        c.biased(c[t+"mome.gate.weight"],c[t+"mome.gate.bias"],x,pick);
        mix=c.fwd(t+"mome.mix.weight",narrow);
        choices=c.slots.get<int>(n*4);prob=c.slots.get<float>(n*4);
        memory_pick<<<divup(n*2,8),256,0,c.s>>>(pick,choices,prob,n);
        average=c.slots.get<float>(n*512);
        q=c.slots.get<B>(n*512);k=c.slots.get<B>(n*D);v=c.slots.get<B>(n*D);
        auto* table=c[t+"mome.table"].w;auto* row=c[t+"mome.row_of"].ids;
        auto* mem=c.trace.empty()?nullptr:c.tmp.get<float>(n*D);
        if(c.width==8)memory_add<8><<<2*n,K,0,c.s>>>(c.x,row,choices,prob,mix,table,raw,v,average,mem);
        else memory_add<1><<<2*n,K,0,c.s>>>(c.x,row,choices,prob,mix,table,raw,v,average,mem);
        c.sample(t+"mome",mem,n*D);c.sample(t+"mome.gate",pick,n*48);
        rope_norm<<<n*6,K,0,c.s>>>(raw,kc,c.pos,c[t+"qn.w"].w,c[t+"kn.w"].w,phases,q,k);
        c.sample(t+"q",q,n*512);c.sample(t+"k",k,n*D);c.sample(t+"v",v,n*D);
        out=c.slots.get<B>(n*512);lse=c.slots.get<float>(n*4);
        CUDA1(attention_fwd(c.plan(),c.cu,q,k,v,out,lse));
        c.sample(t+"fa",out,n*512);c.sample(t+"lse",lse,n*4);
        gated=c.slots.get<B>(n*512);
        sink_gate<<<divup(n*512),256,0,c.s>>>(out,lse,c[t+"sink"].w,gate,gated,n);
        c.sample(t+"o_raw",out,n*512);c.sample(t+"o.in",gated,n*512);
        return c.fwd(t+"o.weight",gated);
    }
    B* backward(Context&,const string&,B*);
};
} // namespace first
