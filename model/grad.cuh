#pragma once
#include "readout.cuh"
namespace first {
__global__ void accumulate(float* dst,const B* x,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)dst[i]+=float(x[i]);
}
void Context::back(Param& a,const B* src,const B* dy,B* dx,bool add){
    Scope scope(tmp);
    auto* dw=tmp.get<B>(a.n);
    gemm(false,true,a.c,a.r,n,src,dy,dw);
    accumulate<<<divup(a.n),256,0,s>>>(a.g,dw,a.n);
    auto* z=add?tmp.get<B>(n*a.c):dx;
    gemm(false,false,a.c,n,a.r,a.b,dy,z);
    if(add)vector_add<<<divup(n*a.c),256,0,s>>>(dx,z,n*a.c);
}
template<class T> __global__ void reduce_columns(const T* x,float* out,int rows,int d){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=d)return;
    float sum=0;
    for(int i=blockIdx.y;i<rows;i+=gridDim.y)sum+=float(x[i*d+j]);
    atomicAdd(&out[j],sum);
}
template<class T> void reduce(Context& c,const T* x,float* out,int r,int cols){
    reduce_columns<<<dim3(divup(cols,128),std::min(r,384)),128,0,c.s>>>(x,out,r,cols);
}
__global__ void act_back(const B* x,B* dy,int n,bool square){
    int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=n)return;
    float v=x[i],s=sig(v);
    dy[i]=B(square?(v>0?float(dy[i])*float(B(2.f*v)):0.f):float(dy[i])*s*(1+v*(1-s)));
}
// A weight with a singleton dimension still has one distinct gradient
// per normalized feature. Retain the BF16 cast in the norm's scale.
template<int C> __global__ void norm_back(const B* x,const float* w,const float* dy,const B* extra,
                                          B* dx,float* dw){
    int j=threadIdx.x,i=blockIdx.x*C+j;
    float r=rsqrtf(row_sq<C>(x+blockIdx.x*C)/C+1.e-6f);
    float y=float(x[i])*r;
    float g=dy[i]+(extra?float(extra[i]):0.f);
    float a=g*float(B(1+w[j]));
    float shift=total(a*y)/C;
    dx[i]=B(r*(a-y*shift));dw[i]=g*y;
}
__global__ void gate_adj(const B* gate,const float* h,const B* dy,float* dh,B* dg,int len,float scale){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=len)return;
    float a=B(sig(float(gate[i])));
    dh[i]=float(dy[i])*a*scale;
    dg[i]=B(float(B(float(dy[i])*h[i]*scale))*a*(1-a));
}
__global__ void reduce_norm_grad(const float* rows,float* sum,int cols,int n){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=cols)return;
    float v=0;
    for(int t=blockIdx.y;t<n;t+=gridDim.y)v+=rows[t*cols+j];
    atomicAdd(sum+j,v);
}
template<int C>
void norm_backward(Context& c,const B* x,Param& w,const float* dy,const B* extra,B* dx,int n){
    Scope scope(c.tmp);
    float* dw=c.tmp.get<float>(C*n);
    norm_back<C><<<n,C,0,c.s>>>(x,w.w,dy,extra,dx,dw);
    float* z=c.tmp.get<float>(C);clear(z,C,c.s);
    reduce(c,dw,z,n,C);
    B* db=c.tmp.get<B>(C);
    convert<<<1,C,0,c.s>>>(z,db,C);
    accumulate<<<1,C,0,c.s>>>(w.g,db,C);
}
B* Gated::backward(Context& c,const string& name,B* dy){
    int n=c.n;
    B* dx=c.tmp.get<B>(n*D);
    Scope scope(c.tmp);
    float* dh=c.tmp.get<float>(n*D);
    B* dg=c.tmp.get<B>(n*D);
    B* da=c.tmp.get<B>(n*32);
    gate_adj<<<n,D,0,c.s>>>(up,z,dy,dh,dg,n*D,2);
    c.back(c[name+"up.weight"],act,dg,da);
    act_back<<<divup(n*32),256,0,c.s>>>(down,da,n*32,false);
    c.back(c[name+"down.weight"],b,da,dg);
    norm_backward<D>(c,x,c[name+"norm.w"],dh,dg,dx,n);
    return dx;
}
B* MLP::backward(Context& c,const string& name,B* dy){
    auto& up=c[name+"up.weight"];
    B* dx=c.tmp.get<B>(c.n*D);
    Scope scope(c.tmp);
    B* dz=c.tmp.get<B>(c.n*up.r);
    c.back(c[name+"down.weight"],act,dy,dz);
    act_back<<<divup(c.n*up.r),256,0,c.s>>>(pre,dz,c.n*up.r,true);
    c.back(up,x,dz,dx);
    return dx;
}
template<class T>
__global__ void canon_back(const T* x,const int* pos,const float* w,const T* dy,T* dx,float* dw,int n){
    int j=threadIdx.x;
    float sums[4]={};
    for(int r=blockIdx.x;r<n;r+=gridDim.x){
        int p=r*D+j;
        float g=dy[p],b=g*(1+w[j]);
        sums[0]+=float(x[p])*g;
        #pragma unroll
        for(int k=1;k<4;k++)if(r+k<n&&pos[r+k]>=k){
            float v=dy[p+k*D];
            sums[k]+=float(x[p])*v;b+=w[k*D+j]*v;
        }
        dx[p]=T(b);
    }
    for(int k=0;k<4;k++)atomicAdd(dw+D*k+j,sums[k]);
}
__global__ void conv_back(const B* x,const int* pos,const float* w,const B* dy,B* dx,float* grad,int n){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    float f[4]={};
    for(int i=blockIdx.y;i<n;i+=gridDim.y){
        int row=i*1536+j;
        float val=0;
        #pragma unroll
        for(int t=0;t<4;t++)if(i+t<n&&pos[i+t]>=t){
            float g=dy[row+t*1536];
            val+=w[4*j+3-t]*g;
            f[3-t]+=float(x[row])*g;
        }
        dx[row]=B(val);
    }
    for(int l=0;l<4;l++)atomicAdd(grad+j*4+l,f[l]);
}
__global__ void conv_derivative(const B* x,const int* pos,const float* w,B* dy,int n){
    int p=blockDim.x*blockIdx.x+threadIdx.x;
    if(p>=n*1536)return;
    int j=p%1536,r=p/1536;
    float z=0;
    #pragma unroll
    for(int k=0;k<4;k++)if(pos[r]>=k)z+=float(x[p-k*1536])*w[4*j+3-k];
    float s=sig(z);dy[p]=B(float(dy[p])*s*(1.f+z*(1.f-s)));
}
__global__ void qk_derivative(const B* x,const B* dq,const B* dk,const B* dv,B* draw){
    int j=threadIdx.x,head=blockIdx.x%12,i=blockIdx.x*K+j,t=(blockIdx.x/12*4+head%4)*K+j;
    if(head>=8){draw[i]=dv[t];return;}
    float g=(head<4?dq:dk)[t];
    float n=sqrtf(row_sq<K>(x+blockIdx.x*K)),inv=1.f/fmaxf(n,1.e-12f);
    float y=float(x[i])*inv;
    float z=total(y*g);
    draw[i]=B(inv*(n>1.e-12f?g-y*z:g));
}
__global__ void sum_pair(const B* x,B* y,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)y[i]=B(float(y[i])+float(x[i]));
}
__global__ void sum_gates(const float* a,const float* b,float* dz,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)dz[i]=(a[i]+a[i+n])+b[i];
}
__global__ void delta_derivative(const B* a,const B* b,const float* al,const float* bias,const B* dg,
                                  B* db,B* da,float* dal,float* dt,int n){
    int j=threadIdx.x,i=blockIdx.x*blockDim.x+j;
    if(i>=n*H)return;
    float v=float(a[i])+bias[i%H],p=-expf(al[i%H])*float(dg[i]);
    float f=1.f/(1.f+expf(-float(b[i]))),da0=p*sig(v);
    db[i]=B(float(db[i])*f*(1.f-f));
    da[i]=B(da0);
    atomicAdd(dt+i%H,da0);atomicAdd(dal+i%H,p*(v>20.f?v:log1pf(expf(v))));
}
void delta_adjoint(Context& c,const string& t,Delta& d,B* source,B* dq,B* dk,B* dv,B* dg,B* db){
    Scope scope(c.tmp);
    auto s=c.s;int n=c.n,nt=c.chunks;
    const int size=n*H*K;
    size_t states=size_t(nt)*H*K*K;
    auto* w=c.tmp.get<B>(size);auto* u=c.tmp.get<B>(size);
    auto* h=c.tmp.get<B>(states);auto* value=c.tmp.get<B>(size);
    auto* dh=c.tmp.get<B>(states);auto* dh0=c.tmp.get<float>(size_t(c.docs)*H*K*K);
    auto* da=c.tmp.get<B>(size);auto* da2=c.tmp.get<B>(size);
    auto* dw=c.tmp.get<B>(size);auto* dk2=c.tmp.get<B>(size);
    auto* dg1=c.tmp.get<float>(n*8);auto* dg2=c.tmp.get<float>(n*4);
    auto qq=ptr(d.q),kk=ptr(d.k),vv=ptr(d.v),gg=ptr(d.cumulative),bb=ptr(d.beta);
    auto seq=ptr(c.limits),index=ptr(c.index),mat=ptr(d.A64);
    CUDA1(fl_wy(s,nt,H,1,kk,vv,bb,ptr(w),ptr(u),mat,gg,seq,index,n));
    d.history(c,w,u,h,value,t);
    CUDA1(fl_dv(s,nt,H,1,qq,kk,gg,0,0,ptr(source),ptr(da),seq,index,Scale,n));
    CUDA1(fl_dh(s,4,c.docs*H,1,qq,kk,ptr(w),gg,0,0,ptr(dh0),ptr(source),ptr(dh),ptr(da),
                ptr(da2),seq,ptr(c.offset),Scale,n));
    reduce(c,dh0,c[t+"h0"].g,c.docs,H*K*K);
    CUDA1(fl_dq(s,2,nt,H,qq,kk,ptr(value),gg,0,ptr(h),ptr(source),ptr(dh),ptr(dq),ptr(dk),ptr(dw),ptr(da2),
                ptr(dg1),seq,index,Scale,n));
    CUDA1(fl_dwy(s,nt,H,1,kk,vv,bb,gg,mat,ptr(dw),ptr(da2),ptr(dk2),ptr(dv),ptr(db),ptr(dg2),seq,index,n));
    sum_pair<<<divup(size),256,0,s>>>(dk2,dk,size);
    sum_gates<<<divup(n*H),256,0,s>>>(dg1,dg2,dg1,n*H);
    CUDA1(fl_rev(s,nt,H,1,ptr(dg1),ptr(dg),1.f,seq,index,n));
}
B* Delta::backward(Context& c,const string& t,B* dy){
    auto s=c.s;int n=c.n;
    B* dx=c.tmp.get<B>(n*D);
    Scope frame(c.tmp);
    B* db=c.tmp.get<B>(n*4),*da=c.tmp.get<B>(n*4);
    B* dq=c.tmp.get<B>(n*512),*dk=c.tmp.get<B>(n*512),*dv=c.tmp.get<B>(n*512);
    {
        auto* dout=c.tmp.get<B>(n*512);auto* dg=c.tmp.get<B>(n*H);
        {
            Scope temp(c.tmp);
            auto* dto=c.tmp.get<B>(n*512);auto* dn=c.tmp.get<float>(n*512);
            auto* dgate=c.tmp.get<B>(n*512);
            c.back(c[t+"o.weight"],gated,dy,dto);
            gate_adj<<<divup(n*512),256,0,s>>>(gate,normed,dto,dn,dgate,n*512,1);
            c.back(c[t+"gate.weight"],x,dgate,dx);
            norm_backward<K>(c,out,c[t+"onorm.w"],dn,nullptr,dout,n*4);
        }
        delta_adjoint(c,t,*this,dout,dq,dk,dv,dg,db);
        delta_derivative<<<divup(n*H),256,0,s>>>(a,b,c[t+"A_log"].w,c[t+"dt_bias"].w,dg,db,da,c[t+"A_log"].g,c[t+"dt_bias"].g,n);
    }
    c.back(c[t+"b.weight"],x,db,dx,true);c.back(c[t+"a.weight"],x,da,dx,true);
    auto* dw=c.tmp.get<B>(n*1536),*dr=c.tmp.get<B>(n*1536);
    qk_derivative<<<n*12,K,0,s>>>(conv,dq,dk,dv,dw);
    auto& w=c[t+"conv.weight"];
    conv_derivative<<<divup(n*1536),256,0,s>>>(raw,c.pos,w.w,dw,n);
    conv_back<<<dim3(6,256),256,0,s>>>(raw,c.pos,w.w,dw,dr,w.g,n);
    c.back(c[t+"qkv.weight"],x,dr,dx,true);
    return dx;
}
} // namespace first
