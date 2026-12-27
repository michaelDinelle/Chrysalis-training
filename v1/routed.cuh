#pragma once
#include "grad.cuh"
namespace first {
// The router uses the equalization offset for selection only. Route
// weights and their gradients use the unshifted softplus scores.
__global__ void route_back(const B* raw,const unsigned char* keys,const Route* order,
                           const B* values,const float* dy,B* expanded,B* ds){
    int j=threadIdx.x,t=blockIdx.x;
    float z[A],g[A],y[A],dot=0;
    for(int k=0;k<A;k++){
        int row=t*A+k;Route q=order[row];
        auto val=float(values[q.inverse*D+j]);
        g[k]=total(dy[t*D+j]*val);
        expanded[q.inverse*D+j]=B(dy[t*D+j]*q.weight);
        y[k]=float(raw[t*E+keys[row]]);
        z[k]=sqrtf(y[k]>20.f?y[k]:log1pf(expf(y[k])));
        dot+=g[k]*z[k];
    }
    float sum=z[0]+z[2]+z[1];
    if(j<A){
        float v=(g[j]-dot/sum)*(2.5f/sum);
        ds[t*E+keys[t*A+j]]=B(v*sig(y[j])/(2.f*z[j]));
    }
}
__global__ void collapse(const Route* picks,const B* x,B* out,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n*D)return;
    float a=0;
    for(int j=0;j<A;j++)a+=float(x[picks[i/D*A+j].inverse*D+i%D]);
    out[i]=B(float(out[i])+float(B(a)));
}
__global__ void weight_finish(const float* part,B* stage,float* result,int n,int micro){
    int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=n)return;
    float v=part[i];
    if(micro>0)v+=float(stage[i]);
    if(micro<0||micro==7)result[i]+=v;
    else stage[i]=B(v);
}
inline void expert_grad(Context& c,Experts& e,Param& w,int rows,int cols,const B* src,const B* dx){
    auto* partial=c.tmp.get<float>(w.n);clear(partial,w.n,c.s);
    grouped(c.s,e.plan,e.off,src,dx,partial,rows,cols,2);
    weight_finish<<<divup(w.n),256,0,c.s>>>(partial,w.stage,w.g,w.n,c.sub);
}
B* Experts::backward(Context& c,const string& t,float* dy){
    auto s=c.s;int n=c.n,rows=n*A;
    auto* dx=c.tmp.get<B>(n*D);
    Scope scope(c.tmp);
    auto* normal=c.tmp.get<B>(n*D);
    convert<<<n,D,0,s>>>(dy,normal,n*D);
    auto* dshared=shared.backward(c,t+"shared.",normal);
    auto* dz=c.tmp.get<B>(rows*D);
    auto* ds=c.tmp.get<B>(n*E);clear(ds,n*E,s);
    route_back<<<n,D,0,s>>>(r,keys,route,values,dy,dz,ds);
    c.back(c[t+"router.weight"],x,ds,dx);
    auto& down=c[t+"w_down"];auto& up=c[t+"w_gu"];
    auto* dpre=c.tmp.get<B>(rows*FH);
    expert_grad(c,*this,down,D,FH,act,dz);
    grouped(s,plan,off,dz,down.b,dpre,FH,D,1);
    act_back<<<divup(rows*FH),256,0,s>>>(pre,dpre,rows*FH,true);
    expert_grad(c,*this,up,FH,D,group,dpre);
    grouped(s,plan,off,dpre,up.b,dz,D,FH,1);
    collapse<<<n,D,0,s>>>(route,dz,dx,n);
    sum_pair<<<n,D,0,s>>>(dshared,dx,n*D);
    return dx;
}
__global__ void reverse_sink(const B* scaled,const float* lse,const float* sink,const B* gate,
                              const B* dy,B* dgate,B* direct,float* dsink){
    int h=blockIdx.x,j=threadIdx.x,t=h*K+j;
    float a=sig(lse[h]-sink[h%H]),b=B(sig(float(gate[t]))),x=scaled[t],g=dy[t];
    float p=B(g*b);direct[t]=B(p*float(B(a)));
    dgate[t]=B(float(B(g*x))*b*(1.f-b));
    float delta=-total(p*x)*(1.f-a);
    if(!j)atomicAdd(dsink+h%H,delta);
}
__global__ void unrotate(const B* source,const B* key,const float* qn,const float* kn,
                          const int* pos,const float2* phase,const B* dq,const B* dk,
                          float* dqn,float* dkn,B* grad,B* dk0){
    int r=blockIdx.x/6,h=blockIdx.x%6,j=threadIdx.x;
    bool isq=h<4;
    const B* row=isq?source+r*1024+h*K:key+r*D+(h-4)*K;
    const B* g=isq?dq+(r*4+h)*K:dk+(r*2+h-4)*K;
    float inv=rsqrtf(row_sq<K>(row)/K+1e-6f),x=float(row[j])*inv;
    float u=g[j];
    if(j<64){
        auto cs=phase[pos[r]*32+(j&31)];
        u=u*cs.x+(j<32?float(g[j^32]):-float(g[j^32]))*cs.y;
    }
    if(isq)dqn[(r*4+h)*K+j]=u*x;
    else dkn[(r*2+h-4)*K+j]=u*x;
    float a=u*float(B(1.f+(isq?qn:kn)[j]));
    float v=inv*(a-x*(total(x*a)/K));
    if(isq)grad[r*1024+h*K+j]=B(v);
    else dk0[r*D+(h-4)*K+j]=B(v);
}
__global__ void slices(const B* raw,const B* dk,const B* dv,B* selected,B* grad){
    int i=blockIdx.x*D+threadIdx.x,j=blockIdx.x*1024+threadIdx.x;
    if(selected)selected[i]=raw[j+512];
    if(dk)grad[j+512]=dk[i];
    if(dv)grad[j+768]=dv[i];
}
template<int S> __global__ void memory_back(const int* tokens,const I64* map,const int* choices,const float* weights,
                           const B* logits,const B* mix,const float* selected,const B* dv,B* dz,B* dm,float* accum){
    int h=blockIdx.x,j=threadIdx.x,row=h/2;
    float g=dv[h*K+j],m=1.f/(1.f+expf(-float(mix[h])));
    float v[2],dw[2],w[2],out=0.f;
    int n=0;
    for(int i=0;i<S;i++)n+=tokens[row*S+i]>=0;
    for(int i=0;i<2;i++){
        int slot=choices[2*h+i];
        w[i]=1.f/(1.f+expf(-float(logits[h*24+slot])));
        v[i]=selected[(h*2+i)*K+j];
        dw[i]=total(2*g*m*v[i]);out+=weights[2*h+i]*v[i];
        float dt=2*g*m*weights[2*h+i]/max(n,1);
        for(int l=0;l<S;l++){
            int id=tokens[row*S+l];
            if(id>=0)atomicAdd(accum+(map[id]*24+slot)*K+j,dt);
        }
    }
    float dg=total(2*g*out)*m*(1.f-m);
    if(!j){
        float dot=dw[0]*weights[2*h]+dw[1]*weights[2*h+1];
        for(int i=0;i<2;i++)dz[h*24+choices[h*2+i]]=B((dw[i]-dot)/(w[0]+w[1])*w[i]*(1-w[i]));
        dm[h]=B(dg);
    }
}
__global__ void scatter32(const B* x,B* dx,int n){
    int t=blockIdx.x*blockDim.x+threadIdx.x;if(t>=n*32)return;
    int i=t/32*D+t%32; dx[i]=B(float(dx[i])+float(x[t]));
}
inline void rounded_reduction(Context& c,const float* rows,Param& p,int count){
    Scope scope(c.tmp);
    auto* sum=c.tmp.get<float>(p.n);clear(sum,p.n,c.s);
    reduce(c,rows,sum,count,p.n);
    auto* bf=c.tmp.get<B>(p.n);
    convert<<<divup(p.n),256,0,c.s>>>(sum,bf,p.n);
    accumulate<<<divup(p.n),256,0,c.s>>>(p.g,bf,p.n);
}
B* Full::backward(Context& c,const string& t,B* dy){
    auto& m=static_cast<Network&>(c);Stream s=c.s;int n=c.n;
    B* dx=c.tmp.get<B>(n*D);
    Scope scope(c.tmp);
    auto temp=[&](int d){return c.tmp.get<B>(n*d);};
    B* d0=temp(512);c.back(c[t+"o.weight"],gated,dy,d0);
    B* dgate=temp(512),*dout=temp(512);
    auto& sink=c[t+"sink"];
    reverse_sink<<<n*4,K,0,s>>>(out,lse,sink.w,gate,d0,dgate,dout,sink.g);
    c.back(c[t+"gate.weight"],x,dgate,dx);
    B *dq=temp(512),*dk=temp(D),*dv=temp(D);
    CUDA1(attention_bwd(c.plan(),c.cu,q,k,v,out,lse,dout,dq,dk,dv));
    auto *qgrad=c.tmp.get<float>(n*512),*kgrad=c.tmp.get<float>(n*D);
    B *dall=temp(1024),*dkey=temp(D),*dlocal=temp(D),*selected=temp(D);
    auto& qn=c[t+"qn.w"];auto& kn=c[t+"kn.w"];
    unrotate<<<n*6,K,0,s>>>(raw,kc,qn.w,kn.w,c.pos,m.phases,dq,dk,qgrad,kgrad,dall,dkey);
    rounded_reduction(c,qgrad,qn,n*4);rounded_reduction(c,kgrad,kn,n*2);
    slices<<<n,D,0,s>>>(raw,nullptr,dv,selected,dall);
    auto& w=c[t+"canon.w"];
    canon_back<<<std::min(384,n),D,0,s>>>(selected,c.pos,w.w,dkey,dlocal,w.g,n);
    slices<<<n,D,0,s>>>(raw,dlocal,nullptr,nullptr,dall);
    c.back(c[t+"qkv.weight"],x,dall,dx,true);
    B *dlogits=temp(48),*dm=temp(2),*small=temp(32);
    clear(dlogits,n*48,s);
    auto* rows=c[t+"mome.row_of"].ids;auto* grad=c[t+"mome.table"].g;
    if(c.width==8)memory_back<8><<<n*2,K,0,s>>>(c.x,rows,choices,prob,pick,mix,average,dv,dlogits,dm,grad);
    else memory_back<1><<<n*2,K,0,s>>>(c.x,rows,choices,prob,pick,mix,average,dv,dlogits,dm,grad);
    c.back(c[t+"mome.gate.weight"],x,dlogits,dx,true);
    auto* gf=c.tmp.get<float>(n*48);
    convert<<<divup(n*48),256,0,s>>>(dlogits,gf,n*48);
    rounded_reduction(c,gf,c[t+"mome.gate.bias"],n);
    c.back(c[t+"mome.mix.weight"],narrow,dm,small);
    scatter32<<<divup(n*32),256,0,s>>>(small,dx,n);
    return dx;
}
} // namespace first
