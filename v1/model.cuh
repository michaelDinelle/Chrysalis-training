#pragma once
#include "sparse.cuh"
#include "depth.cuh"
namespace first {
struct Layer {
    Depth res;
    Gated n1,n2;
    Delta delta;
    Full attention;
    Experts moe;
    MLP dense;
    B* mixed;
    B* ffn;
    float* experts=nullptr;
    float* history=nullptr;
    void forward(Context& c,int i,B* path,float2* phases,int micro){
        Scope scratch(c.tmp);
        const int n=c.n;
        const string tag="blocks."+std::to_string(i),t=tag+".";
        Dual left(c.p,t+"dar1."),right(c.p,t+"dar2.");
        res.alloc(c);
        res.saved=c.train?c.slots.get<float>(n*(i+1)*6):nullptr;
        attend_depth<false><<<n,32,0,c.s>>>(path,i+1,n,left,right.q,res,nullptr);
        string suffix=std::to_string(i);
        c.sample("r"+suffix,res.read,n*D);c.sample("b"+suffix,res.beta,2*n);c.sample("z"+suffix,res.residual,2*n*D);
        auto* in=n1.forward(c,t+"n1.",res.read);
        mixed=i%4==3?attention.forward(c,t+"mix.",in,phases):delta.forward(c,t+"mix.",in);
        c.sample(t+"mix",mixed,n*D);
        partial_depth<<<n,D/2,0,c.s>>>(mixed,right,res);
        c.sample("d2_"+suffix+"_0",res.read2,n*D);c.sample("d2_"+suffix+"_1",res.beta2,n*2);c.sample("d2_"+suffix+"_2",res.rho,n);
        B* x=n2.forward(c,t+"n2.",res.read2);
        auto* dest=path+(i+1)*n*2*D;
        if(i%2){
            float* a=moe.forward(c,t+"mlp.",x,c.train&&history?history+micro*(n/4)*E:nullptr);
            c.sample(t+"mlp",a,n*D);
            experts=c.slots.get<float>(n*D);
            canon<<<n,D,0,c.s>>>(a,c.pos,c[t+"canon.w"].w,experts,n,D,0);
            c.sample(t+"canon",experts,n*D);
            write_depth<<<n,D,0,c.s>>>(mixed,experts,res,dest,n);
        }else{
            B* a=dense.forward(c,t+"mlp.",x);
            ffn=c.slots.get<B>(n*D);
            canon<<<n,D,0,c.s>>>(a,c.pos,c[t+"canon.w"].w,ffn,n,D,0);
            c.sample(t+"canon",ffn,n*D);
            write_depth<<<n,D,0,c.s>>>(mixed,ffn,res,dest,n);
        }
        c.sample(tag,dest,n*2*D);
    }
};
__global__ void frequencies(float2* phases){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=MaxLen*32)return;
    float angle=(i/32)*powf(100000.f,-(i%32)/32.f);
    phases[i]=make_float2(cosf(angle),sinf(angle));
}
struct Network:Context {
    float2* phases;
    B* path;
    Layer layers[L];
    Depth end;
    B* hidden;
    float *pair,*raw;
    void initialize(bool training,bool post=false){
        init(training,post);
        phases=permanent.get<float2>(MaxLen*32);
        frequencies<<<divup(MaxLen*32),256,0,s>>>(phases);
        grouped(s,nullptr,nullptr,nullptr,nullptr,nullptr,0,0,0);
        if(training&&!post)for(int i=1;i<L;i+=2)layers[i].history=permanent.get<float>(Positions/4*E);
        CUDA1(cudaStreamSynchronize(s));
    }
    void forward(int micro=0){
        slots.at=tmp.at=0;
        path=slots.get<B>((L+1)*n*2*D);
        auto& emb=p["embed.weight"];auto& big=p["bigram.table"];
        if(width==8)input_rows<8><<<n,D,0,s>>>(x,pos,emb.eff,big.b,p["bigram.lam"].w,path,n);
        else input_rows<1><<<n,D,0,s>>>(x,pos,emb.eff,big.b,p["bigram.lam"].w,path,n);
        sample("src0",path,n*2*D);
        size_t start=slots.at;
        for(int i=0;i<L;i++){
            layers[i].forward(*this,i,path,phases,micro);
            if(!train)slots.at=start;
        }
        end.saved=train?slots.get<float>(n*(L+1)*6):nullptr;
        end.lse=slots.get<float>(n*4);pair=slots.get<float>(n*2*D);
        Dual output{};output.q=p["final_dar"].w;
        attend_depth<true><<<n,64,0,s>>>(path,L+1,n,output,nullptr,end,pair);
        sample("tailpair",pair,n*2*D);
        raw=slots.get<float>(n*D);hidden=slots.get<B>(n*D);
        tail_norm<<<n,D,0,s>>>(pair,p["norm.w"].w,raw,hidden);
        sample("h",raw,n*D);
        CUDA1(cudaPeekAtLastError());
    }
    void backward(const B* dHidden);
};
}
