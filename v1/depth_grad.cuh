#pragma once
#include "routed.cuh"
namespace first {
// Keep the gradient path through each delayed residual and through the
// log-normalizer of the second query. Only source gradients round to BF16.
struct ReadGrad {
    float dw[4][2]{};
    __device__ void apply(Dual w,Dual d,const float* st,float x,float y,float dx,const float* db,float& gx,float& gy){
        int j=threadIdx.x;
        float a[4],u[4],g[4];
        #pragma unroll
        for(int k=0;k<4;k++)a[k]=sig(st[1+k]*w.sc[k/2]+w.bias[k]);
        g[0]=total(dx*x)*a[0]*(1-a[0]);g[1]=total(dx*y)*a[1]*(1-a[1]);
        g[2]=db[0]*2*a[2]*(1-a[2]);g[3]=db[1]*2*a[3]*(1-a[3]);
        float dot=0;
        #pragma unroll
        for(int k=0;k<4;k++){
            u[k]=g[k]*w.sc[k/2]*st[0];dot+=u[k]*st[1+k];
            dw[k][0]+=u[k]*x;dw[k][1]+=u[k]*y;
        }
        float v=dot*st[0]/(2*D);
        gx=a[0]*dx-v*x;gy=a[1]*dx-v*y;
        #pragma unroll
        for(int k=0;k<4;k++){gx+=u[k]*w.w[2*k*D+j];gy+=u[k]*w.w[(2*k+1)*D+j];}
        if(j<4)atomicAdd(d.bias+j,g[j]);
        if(j<2)atomicAdd(d.sc+j,g[2*j]*st[2*j+1]+g[2*j+1]*st[2*j+2]);
    }
    __device__ void commit(float* dst){
        for(int k=0;k<4;k++)for(int s=0;s<2;s++)atomicAdd(dst+(2*k+s)*D+threadIdx.x,dw[k][s]);
    }
};
struct Adj {
    B *du,*dz;
    float *db,*db2,*drho,*dl;
    Adj(Context& m){
        auto& a=m.tmp;int n=m.n;du=a.get<B>(n*D);dz=a.get<B>(n*2*D);
        db=a.get<float>(n*2);db2=a.get<float>(n*2);drho=a.get<float>(n);dl=a.get<float>(n*2);
    }
};
template<class T>
__global__ void write_back(Depth h,const B* mix,const T* m,const B* delta,T* dm,Adj g){
    int r=blockIdx.x,j=threadIdx.x,t=r*D+j,s=r*2*D+j;
    float a=delta[s],b=delta[s+D],v=m[t],u=mix[t],rho=h.rho[r];
    float b0=h.beta[2*r],b1=h.beta[2*r+1];
    float x=B(b0*u),y=B(b1*u);
    float p=rho*a+(1-rho)*b,q=rho*b+(1-rho)*a;
    g.du[t]=B(b0*p+b1*q);
    dm[t]=T(h.beta2[r*2]*a+h.beta2[r*2+1]*b);
    float dr=total((a-b)*(x-y)),db0=total(p*u),db1=total(q*u);
    float left=total(a*v),right=total(b*v);
    if(!j){
        g.drho[r]=dr;g.db[2*r]=db0;g.db[2*r+1]=db1;
        g.db2[2*r]=left;g.db2[2*r+1]=right;
    }
}
__global__ void second_back(Depth h,const B* mix,Dual w,Dual d,const B* dx,Adj g,int n){
    int j=threadIdx.x;
    ReadGrad grad;
    float dq0=0,dq1=0,dk0=0,dk1=0,dkb=0,dks=0;
    for(int r=blockIdx.x;r<n;r+=gridDim.x){
        int t=r*D+j,s=r*2*D+j;
        float u=mix[t],b0=h.beta[2*r],b1=h.beta[2*r+1];
        float x=B(u*b0),y=B(u*b1),a=h.residual[s],b=h.residual[s+D];
        const float* st=h.second+14*r;
        float left=st[7],right=st[8],gx,gy;
        grad.apply(w,d,st,a+left*(x-a),b+right*(y-b),float(dx[t]),g.db2+2*r,gx,gy);
        float p=h.rho[r],keep=g.drho[r]*p*(1-p);
        float k=keep*w.ks[0]*st[5],corr=st[5]*k*st[6]/(2*D);
        dk0+=k*x;dk1+=k*y;dkb+=keep;dks+=keep*st[6];
        float dl=total(gx*(x-a))*left*(1-left);
        float dr=total(gy*(y-b))*right*(1-right);
        float ix=st[9],iy=st[10];
        g.dz[s]=B((1-left)*gx);g.dz[s+D]=B((1-right)*gy);
        float px=k*w.keep[j]-corr*x+left*gx+dr*(ix*w.q[D+j]-st[12]*ix*ix*ix*x/D);
        float py=k*w.keep[D+j]-corr*y+right*gy+dl*(iy*w.q[j]-st[11]*iy*iy*iy*y/D);
        dq0+=dl*iy*y;dq1+=dr*ix*x;
        g.du[t]=B(float(g.du[t])+float(B(b0*px+b1*py)));
        float gd0=total(px*u),gd1=total(py*u);
        if(!j){g.dl[2*r]=-dl;g.dl[2*r+1]=-dr;g.db[2*r]+=gd0;g.db[2*r+1]+=gd1;}
    }
    grad.commit(d.w);
    atomicAdd(d.q+j,dq0);atomicAdd(d.q+D+j,dq1);
    atomicAdd(d.keep+j,dk0);atomicAdd(d.keep+D+j,dk1);
    if(!j){atomicAdd(d.kb,dkb);atomicAdd(d.ks,dks);}
}
struct ReverseDepth {
    float q0=0,q1=0;
    float a,b,ca,cb;
    __device__ void init(float x,float y,float dx,float dy,float u=0,float v=0){
        a=dx;b=dy;ca=u-total(a*x);cb=v-total(b*y);
    }
    __device__ void apply(const float* q,const float* h,const float* lse,float x,float y,
                          float ix,float iy,float& dx,float& dy){
        int j=threadIdx.x;
        float l=__expf(h[0]-lse[0]),r=__expf(h[1]-lse[1]);
        float u=l*(total(a*x)+ca),v=r*(total(b*y)+cb);
        dx+=l*a+v*(q[j+D]*ix-h[1]*ix*ix*x/D);
        dy+=r*b+u*(q[j]*iy-h[0]*iy*iy*y/D);
        q0+=u*iy*y;q1+=v*ix*x;
    }
    __device__ void commit(float* dq){
        atomicAdd(dq+threadIdx.x,q0);atomicAdd(dq+threadIdx.x+D,q1);
    }
};
template<bool Tail>
__global__ void depth_grad(const B* path,int count,int n,Depth h,Dual w,Dual d,Dual w2,Dual d2,
                           const B* dx,Adj g,const float* final,B* grads){
    int j=threadIdx.x;
    ReadGrad rd;
    ReverseDepth a,b;
    for(int r=blockIdx.x;r<n;r+=gridDim.x){
        int p=r*2*D+j;
        const float* values=h.saved+r*count*6;
        const float* lse=h.lse+4*r;
        float m=-INFINITY,z=0,o=0,v=-INFINITY,f=0,y=0;
        for(int k=0;k<count;k++){
            int at=p+k*n*2*D;
            float k0=values[k*6],k1=values[k*6+1];
            float hm=fmaxf(k0,m),hv=fmaxf(k1,v);
            float da=__expf(m-hm),db=__expf(v-hv),da0=__expf(k0-hm),db0=__expf(k1-hv);
            o=o*da+da0*float(path[at]);y=y*db+db0*float(path[at+D]);
            m=hm;v=hv;z=z*da+da0;f=f*db+db0;
        }
        o=__fdividef(o,z);y=__fdividef(y,f);
        if constexpr(Tail)a.init(o,y,final[r*D+j],final[r*D+j]);
        else{
            float l,r1;
            rd.apply(w,d,h.stats+5*r,o,y,float(dx[r*D+j]),g.db+2*r,l,r1);
            a.init(o,y,l,r1);
            b.init(h.residual[p],h.residual[p+D],g.dz[p],g.dz[p+D],g.dl[2*r],g.dl[2*r+1]);
        }
        for(int k=0;k<count;k++){
            int at=p+k*2*n*D;
            float l=path[at],r0=path[at+D],dl=0,dr=0;
            const float* h=values+6*k;
            a.apply(w.q,h,lse,l,r0,h[4],h[5],dl,dr);
            if constexpr(!Tail)b.apply(w2.q,h+2,lse+2,l,r0,h[4],h[5],dl,dr);
            grads[at]=B(float(B(dl))+(Tail?0.f:float(grads[at])));
            grads[at+D]=B(float(B(dr))+(Tail?0.f:float(grads[at+D])));
        }
    }
    a.commit(d.q);
    if constexpr(!Tail){b.commit(d2.q);rd.commit(d.w);}
}
__global__ void final_grad(const float* x,const float* w,const B* dy,float* dx,float* dw){
    int j=threadIdx.x,r=blockIdx.x,t=r*D+j,s=r*2*D+j;
    float val=x[s]+x[s+D],inv=rsqrtf(total(val*val)/D+1e-6f),y=val*inv;
    float g=float(dy[t])*(1+w[j]);
    float dot=total(y*g)/D;dx[t]=inv*(g-dot*y);dw[t]=float(dy[t])*y;
}
template<int S>
__global__ void input_grad(const int* x,const int* pos,const B* grad,const B* pairs,const float* scale,
                           float* embed,B* pair_grad,float* gain){
    int r=blockIdx.x,j=threadIdx.x,i=r*2*D+j;
    float g=float(grad[i])+float(grad[i+D]),partial=0;int count=0;
    for(int k=0;k<S;k++)count+=x[r*S+k]>=0;
    g/=max(1,count);
    for(int k=0;k<S;k++){
        int t=r*S+k,id=x[t];if(id<0)continue;
        int prev=(k||pos[r])?x[t-1]:-1;
        int a=pair_id(id,prev)*D+j;
        atomicAdd(embed+id*D+j,g);
        atomicAdd(pair_grad+a,B(g*scale[0]));
        partial+=float(pairs[a])*g;
    }
    float u=total(partial);if(!j)atomicAdd(gain,u);
}
inline void Network::backward(const B* dHidden){
    auto* grads=tmp.get<B>((L+1)*n*2*D);
    int groups=std::min(n,640);
    {
        Scope temp(tmp);
        Dual a{},b{};a.q=p["final_dar"].w;b.q=p["final_dar"].g;
        auto *dx=tmp.get<float>(n*D),*dw=tmp.get<float>(n*D);
        final_grad<<<n,D,0,s>>>(pair,p["norm.w"].w,dHidden,dx,dw);
        reduce(*this,dw,p["norm.w"].g,n,D);
        Adj unused(*this);
        depth_grad<true><<<groups,D,0,s>>>(path,L+1,n,end,a,b,{},{},nullptr,unused,dx,grads);
    }
    for(int i=L-1;i>=0;i--){
        Scope temp(tmp);
        Layer& u=layers[i];auto& h=u.res;
        string t="blocks."+std::to_string(i)+".";
        const B* delta=grads+(i+1)*n*2*D;
        sample("d.blocks."+std::to_string(i),delta,n*2*D);
        Dual a(p,t+"dar1."),b(p,t+"dar1.",true),r(p,t+"dar2."),q(p,t+"dar2.",true);
        Adj g(*this);
        auto& w=p[t+"canon.w"];
        B* df=nullptr;
        if(i%2){
            auto* m=tmp.get<float>(n*D);auto* z=tmp.get<float>(n*D);
            write_back<<<n,D,0,s>>>(h,u.mixed,u.experts,delta,m,g);
            canon_back<<<std::min(n,384),D,0,s>>>(u.moe.out,pos,w.w,m,z,w.g,n);
            df=u.moe.backward(*this,t+"mlp.",z);
        }else{
            auto* m=tmp.get<B>(n*D);auto* z=tmp.get<B>(n*D);
            write_back<<<n,D,0,s>>>(h,u.mixed,u.ffn,delta,m,g);
            canon_back<<<std::min(n,384),D,0,s>>>(u.dense.out,pos,w.w,m,z,w.g,n);
            df=u.dense.backward(*this,t+"mlp.",z);
        }
        auto* dx=u.n2.backward(*this,t+"n2.",df);
        second_back<<<groups,D,0,s>>>(h,u.mixed,r,q,dx,g,n);
        sample("d."+t+"mix",g.du,n*D);
        auto* gu=i%4==3?u.attention.backward(*this,t+"mix.",g.du):u.delta.backward(*this,t+"mix.",g.du);
        auto* dr=u.n1.backward(*this,t+"n1.",gu);
        depth_grad<false><<<groups,D,0,s>>>(path,i+1,n,h,a,b,r,q,dr,g,nullptr,grads);
        CUDA1(cudaPeekAtLastError());
    }
    auto& table=p["bigram.table"];auto& gain=p["bigram.lam"];auto& emb=p["embed.weight"];
    if(width==8)input_grad<8><<<n,D,0,s>>>(x,pos,grads,table.b,gain.w,emb.g,table.bg,gain.g);
    else input_grad<1><<<n,D,0,s>>>(x,pos,grads,table.b,gain.w,emb.g,table.bg,gain.g);
}
} // namespace first
