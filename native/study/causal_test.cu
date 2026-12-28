// Compiled against the same worker translation unit as training. The test
// cannot write scores. Probe logits at fixed positions in two packed records.
#include "model.cu"
#include <iostream>
int main(){
    uint64_t m[5]{};
    if(ch_init(2)||ch_restore(m,5))return 2;
    constexpr int N=512,D=223,C=313,A=89;
    vector<uint16_t> x(N), y(A);
    vector<int> q(A);
    int ends[]={0,D,N};
    for(int i=0;i<N;i++)x[i]=i==D||!i?0:16+(i*613)%47000;
    for(int j=0;j<A;j++){q[j]=D+1+j;y[j]=16+(j*433)%32000;}
    auto loss=[&](const auto& input){
        vector<float> o(A);
        active->evaluate_block(input.data(),N,ends,2,q.data(),y.data(),A,false,o.data());
        for(auto f:o)if(!std::isfinite(f))throw std::runtime_error("nonfinite score");
        return o;
    };
    auto base=loss(x);
    auto prior=x, future=x,changed=x;
    for(int i=1;i<D;i++)prior[i]=16+i;
    for(int i=C;i<N;i++)future[i]=16384+i;
    for(int i=D+1;i<C;i++)changed[i]=900+i;
    if(base!=loss(future)||base!=loss(prior)||base==loss(changed))return 3;
    int input[]={0,113,72,91,0,462,91,84}, other[]={0,222,312,45,0,462,91,84};
    vector<float> l(VOC),r(VOC),f(VOC);
    if(ch_logits(input,7,l.data())||ch_logits(input,8,l.data())||ch_logits(other,8,r.data())||ch_logits(input+4,4,f.data()))return 4;
    double gap=0;
    for(int i=0;i<VOC;i++){
        if(!std::isfinite(l[i])||!std::isfinite(r[i])||!std::isfinite(f[i]))return 5;
        gap=std::max(gap,double(std::max(fabsf(l[i]-r[i]),fabsf(l[i]-f[i]))));
    }
    std::cout<<"packed suffix and document separation passed, live reset max_logp_gap="<<gap<<std::endl;
    return ch_close()||gap!=0;
}
