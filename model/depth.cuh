#pragma once
#include "state.cuh"

namespace first {
// V1's two residual streams are cross-keyed. Each side attends over depth
// using the opposite side's normalized features, then reads its own values.
struct Dual {
    float *q,*w,*bias,*sc,*keep,*kb,*ks;
    Dual()=default;
    Dual(Params& p,string t,bool derivative=false){
        auto get=[&](string k)->float*{
            auto b=p.entries.find(t+k);
            return b==p.entries.end()?nullptr:(derivative?b->second.g:b->second.w);
        };
        q=get("query");w=get("w");bias=get("bias");sc=get("scale");
        keep=get("keep_w");kb=get("keep_bias");ks=get("keep_scale");
    }
};
struct Depth {
    B *read,*read2,*residual;
    float *stats,*second,*beta,*beta2,*rho,*lse,*saved=nullptr;
    void alloc(Context& c){
        int n=c.n;
        read=c.slots.get<B>(n*D);read2=c.slots.get<B>(n*D);residual=c.slots.get<B>(n*2*D);
        stats=c.slots.get<float>(n*5);second=c.slots.get<float>(n*14);
        beta=c.slots.get<float>(2*n);beta2=c.slots.get<float>(2*n);rho=c.slots.get<float>(n);
        lse=c.slots.get<float>(4*n);
    }
};
// Preserve the legacy accumulation order, including the BF16 rounding
// between attention over depth and reading the next residual stream.
template<int N> struct Tile {
    float a[N];
    template<class T> __device__ void load(const T* p){
        #pragma unroll
        for(int i=0;i<N;i++)a[i]=float(p[i]);
    }
    template<bool Fused=true,class T> __device__ float dot(const T* p)const{
        if constexpr(N==2){return total(fmaf(a[0],float(p[0]),__fmul_rn(a[1],float(p[1]))));}
        else if constexpr(N==4){
            float l=fmaf(a[0],float(p[0]),__fmul_rn(a[2],float(p[2])));
            float r=fmaf(a[1],float(p[1]),__fmul_rn(a[3],float(p[3])));
            return total(l+r);
        }else {
        float z[2];
        #pragma unroll
        for(int i=0;i<2;i++){
            float l=__fmul_rn(a[i+2],float(p[i+2])),r=__fmul_rn(a[i+6],float(p[i+6]));
            if constexpr(Fused){
                l=fmaf(a[i],float(p[i]),l);r=fmaf(a[i+4],float(p[i+4]),r);
            }else{
                l+=__fmul_rn(a[i],float(p[i]));r+=__fmul_rn(a[i+4],float(p[i+4]));
            }
            z[i]=l+r;
        }
        return warp(z[0]+z[1]);
        }
    }
    __device__ float sq()const{return dot(a);}
};
template<int N>
__device__ inline float pairdot(const Tile<N>& x,const Tile<N>& y,const float* w){
    int j=N*threadIdx.x;
    return x.dot(w+j)+y.dot(w+D+j);
}
template<int N>
__device__ inline void read_depth(const Tile<N>& x,const Tile<N>& y,Dual w,B* out,float* b,float* stats){
    int j=N*threadIdx.x;
    float inv=rsqrtf((x.sq()+y.sq())/(2*D)+1e-5f/(2*D));
    float z[4];
    #pragma unroll
    for(int k=0;k<4;k++)z[k]=inv*pairdot(x,y,w.w+2*D*k);
    float l=sig(z[0]*w.sc[0]+w.bias[0]),r=sig(z[1]*w.sc[0]+w.bias[1]);
    #pragma unroll
    for(int i=0;i<N;i++)out[j+i]=B(l*x.a[i]+r*y.a[i]);
    if(!j){
        b[0]=2*sig(z[2]*w.sc[1]+w.bias[2]);b[1]=2*sig(z[3]*w.sc[1]+w.bias[3]);
        stats[0]=inv;for(int k=0;k<4;k++)stats[k+1]=z[k];
    }
}
template<int N> struct Online {
    float m=-INFINITY,z=0;
    Tile<N> y{};
    __device__ void push(float score,float norm,const Tile<N>& v){
        float hi=fmaxf(m,score*norm),a=__expf(m-hi),b=__expf(fmaf(score,norm,-hi));
        z=z*a+b;
        #pragma unroll
        for(int i=0;i<N;i++)y.a[i]=fmaf(y.a[i],a,__fmul_rn(b,v.a[i]));
        m=hi;
    }
    __device__ Tile<N> avg()const{
        Tile<N> out;
        #pragma unroll
        for(int i=0;i<N;i++)out.a[i]=__fdividef(y.a[i],z);
        return out;
    }
    __device__ float lse()const{return m+logf(z);}
};
template<bool End>
__global__ void attend_depth(const B* source,int count,int n,Dual first,const float* q2,Depth h,float* tail,float* probe=nullptr){
    constexpr int N=End?4:8;
    int r=blockIdx.x,j=threadIdx.x*N,i=r*2*D+j;
    Online<N> a,b,c,d;
    for(int k=0;k<count;k++){
        int z=i+k*2*n*D;
        Tile<N> x,y;x.load(source+z);y.load(source+z+D);
        float u=rsqrtf(x.sq()/D+1e-5f),v=rsqrtf(y.sq()/D+1e-5f);
        float g0=y.dot(first.q+j),g1=x.dot(first.q+j+D);
        a.push(g0,v,x);b.push(g1,u,y);
        if constexpr(End){
            if(!j&&h.saved){
                float* buf=h.saved+(r*count+k)*6;
                buf[0]=g0*v;buf[1]=g1*u;buf[4]=u;buf[5]=v;
            }
        }else{
            float g2=y.dot(q2+j),g3=x.dot(q2+j+D);
            c.push(g2,v,x);d.push(g3,u,y);
            if(!j&&(probe||h.saved)){
                float* buf=(probe?probe:h.saved)+(r*count+k)*6;
                buf[0]=g0*v;buf[1]=g1*u;buf[2]=g2*v;buf[3]=g3*u;buf[4]=u;buf[5]=v;
            }
        }
    }
    if constexpr(End){
        auto x=a.avg(),y=b.avg();
        for(int k=0;k<N;k++){tail[i+k]=x.a[k];tail[i+D+k]=y.a[k];}
    }else{
        read_depth(a.avg(),b.avg(),first,h.read+r*D,h.beta+2*r,h.stats+5*r);
        auto x=c.avg(),y=d.avg();
        for(int k=0;k<8;k++){h.residual[i+k]=B(x.a[k]);h.residual[i+D+k]=B(y.a[k]);}
        if(!j){h.lse[4*r+2]=c.lse();h.lse[4*r+3]=d.lse();}
    }
    if(!j){h.lse[4*r]=a.lse();h.lse[4*r+1]=b.lse();}
}
__global__ void partial_depth(const B* mix,Dual w,Depth h){
    int r=blockIdx.x,j=threadIdx.x*2,i=r*2*D+j;
    Tile<2> x,y,u,v;
    u.load(h.residual+i);v.load(h.residual+i+D);
    for(int k=0;k<2;k++){
        float m=mix[r*D+j+k];
        x.a[k]=B(h.beta[2*r]*m);y.a[k]=B(h.beta[2*r+1]*m);
    }
    float xp=x.sq(),yp=y.sq();
    float ix=rsqrtf(xp/D+1e-5f),iy=rsqrtf(yp/D+1e-5f);
    float px=y.dot(w.q+j),py=x.dot(w.q+j+D);
    float l=sig(px*iy-h.lse[4*r+2]),a=sig(py*ix-h.lse[4*r+3]);
    float* st=h.second+r*14;
    for(int k=0;k<2;k++){
        u.a[k]+=l*(x.a[k]-u.a[k]);v.a[k]+=a*(y.a[k]-v.a[k]);
    }
    read_depth(u,v,w,h.read2+r*D,h.beta2+2*r,st);
    float ik=rsqrtf((xp+yp+1e-5f)/(2*D)),zk=pairdot(x,y,w.keep)*ik;
    if(!j){
        h.rho[r]=sig(zk*w.ks[0]+w.kb[0]);
        st[5]=ik;st[6]=zk;st[7]=l;st[8]=a;st[9]=ix;st[10]=iy;st[11]=px;st[12]=py;
    }
}
template<class T> __global__ void write_depth(const B* mix,const T* mlp,Depth h,B* out,int n){
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=n*D)return;
    int r=t/D,j=t%D,i=r*2*D+j;
    float m=mix[t],x=B(h.beta[2*r]*m),y=B(h.beta[2*r+1]*m),g=h.rho[r],v=mlp[t];
    out[i]=B(g*x+(1-g)*y+h.beta2[2*r]*v);
    out[i+D]=B(g*y+(1-g)*x+h.beta2[2*r+1]*v);
}
__device__ inline int pair_id(int x,int prev){
    if(prev<0)return Big-1;
    int h=int((36313u*unsigned(x))^(27191u*unsigned(prev)))%(Big-1);
    return h<0?h+Big-1:h;
}
template<int S>
__global__ void input_rows(const int* x,const int* pos,const float* embed,const B* pairs,const float* scale,B* out,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*D)return;
    int r=i/D,j=i%D;
    float keys[4]={},values[4]={};int count=0;
    #pragma unroll
    for(int k=0;k<S;k++){
        int t=r*S+k,id=x[t];if(id<0)continue;
        int prev=(k||pos[r])?x[t-1]:-1;
        keys[k%4]+=embed[id*D+j];values[k%4]+=float(pairs[pair_id(id,prev)*D+j]);count++;
    }
    float a=keys[0]+keys[1]+keys[2]+keys[3],b=values[0]+values[1]+values[2]+values[3];
    float v=float(B(a/max(count,1)+__fmul_rn(scale[0],b/max(count,1))));
    out[2*D*r+j]=B(v);out[(2*r+1)*D+j]=B(v);
}
__global__ void tail_norm(const float* x,const float* w,float* raw,B* y){
    int i=blockIdx.x*2*D+threadIdx.x,t=blockIdx.x*D+threadIdx.x;
    float v=x[i]+x[i+D];
    float z=0;
    int off=blockIdx.x*2*D+(threadIdx.x%64)*4;
    #pragma unroll
    for(int j=0;j<4;j++){float f=x[off+j]+x[off+j+D];z=fmaf(f,f,z);}
    z=warp(z);
    __shared__ float sum[2];
    if(threadIdx.x<64&&!(threadIdx.x%32))sum[threadIdx.x/32]=z;
    __syncthreads();
    float h=v*rsqrtf((sum[0]+sum[1])/D+1e-6f)*(1+w[threadIdx.x]);
    raw[t]=h;y[t]=B(h);
}
} // namespace first
