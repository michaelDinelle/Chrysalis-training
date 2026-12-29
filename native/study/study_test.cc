// Exercise the real sampler on CPU and the exact dense CUDA path on a free GPU.
// Neither operation loads a checkpoint or performs an optimizer update.
#include "moe.h"
#include "../../model/stream.cuh"
#include <cmath>
#include <iostream>

static void verify_shards(const std::string& dir,Stream& all,int bag,int world,int slices){
    constexpr int rows=8;
    all.slices=slices;
    all.rng=Sampler{};
    all.rng.bag=bag;
    std::unique_ptr<Stream[]> ranks(new Stream[world]);
    for(int r=0;r<world;r++){
        ranks[r].init(dir.c_str(),r,world,rows,bag);
        // Every rank maps the same immutable files. Compare the exact source and
        // offset before any page-in. The all-ranks map checks the masks once.
        for(auto& phase:ranks[r].file)for(auto& f:phase)f.ahead=f.bytes;
        ranks[r].slices=slices;
    }
    for(int i=0;i<16;i++){
        const int phase=i/4, window=i<11?-1:0;
        all.prepare(i,phase,window);
        bool covered[Global]={};
        for(int r=0;r<world;r++){
            auto& rank=ranks[r];rank.prepare(i,phase,window);
            check(!memcmp(&all.rng,&rank.rng,sizeof(Sampler)),"rank RNG differs");
            for(int j=0;j<rank.local;j++){
                const int g=rank.global_row(j);
                check(g>=0&&g<Global&&!covered[g],"missing or duplicate global assignment");
                covered[g]=true;
                const auto& a=all.desc[g]; const auto& b=rank.desc[j];
                check(a.offset==b.offset&&a.window==b.window&&a.hide==b.hide&&rank.stride==all.stride,
                      "rank sees different example metadata");
                int owner=0;
                for(int k=0;k<Sources;k++){
                    const auto& src=all.file[phase][k];
                    auto off=uintptr_t(a.src)-uintptr_t(src.ptr);
                    if(off>=src.bytes)continue;
                    check(off+2*(T+1)*rank.stride<=src.bytes&&
                          uintptr_t(b.src)-uintptr_t(rank.file[phase][k].ptr)==off,"row mismatch");
                    ++owner;
                }
                check(owner==1,"unmapped row");
                const int group=rank.local/rows/slices,m=j/rows;
                check(g/rows==(m/group*world+r)*group+m%group,"global microbatch mismatch");
            }
        }
        for(bool present:covered)check(present,"unassigned global row");
    }
    all.validate(all.rng);
    auto bad=all.rng; ++bad.cursor[0][0];
    try{all.validate(bad);}catch(const std::runtime_error&){return;}
    throw std::runtime_error("corrupted data cursor accepted");
}
using bf=__nv_bfloat16;
template<class T> T* managed(size_t n){
    T* p=nullptr;
    gpu(cudaMallocManaged(&p,n*sizeof(T)));
    std::fill_n(p,n,T(0));return p;
}
static void verify_dense(){
    // Dyadic inputs and fixed, signed one-hot maps keep the full CPU reference
    // exactly representable in BF16. Check every component, including dW +=.
    constexpr int n=16,d=64,f=128;
    auto x=managed<bf>(n*d),y=managed<bf>(n*d),dy=managed<bf>(n*d),dx=managed<bf>(n*d);
    auto up=managed<bf>(d*f),down=managed<bf>(d*f);
    auto du=managed<float>(d*f),dv=managed<float>(d*f);
    moe::Weights w{nullptr,up,down,nullptr,nullptr,du,dv,nullptr};
    moe::Batch b{nullptr,managed<bf>(n*f),managed<bf>(n*f)};
    for(int i=0;i<n*d;i++){x[i]=bf(float((i*7+i/d)%5-2));dy[i]=bf(float((i*5+i/d)%3-1));}
    for(int j=0;j<f;j++){
        up[j*d+(j*3)%d]=bf(j<d?1.f:-1.f);
        down[((j+13)%d)*f+j]=bf(j%2?1.f:-1.f);
    }
    std::fill_n(du,d*f,1.f);std::fill_n(dv,d*f,-1.f);
    cublasHandle_t h;
    check(cublasCreate(&h)==CUBLAS_STATUS_SUCCESS,"cuBLAS initialization failed");
    moe::Shape shape{0,f,1,1};
    moe::forward(h,nullptr,{},shape,n,d,w,b,x,y,true);
    moe::backward(h,nullptr,{},shape,n,d,w,b,x,dy,dx,1.f);
    gpu(cudaDeviceSynchronize());
    std::vector<float> want(n*d),gx(n*d),gu(d*f,1),gv(d*f,-1);
    for(int r=0;r<n;r++)for(int j=0;j<f;j++){
        float z=0,dz=0;
        for(int k=0;k<d;k++){z+=float(x[r*d+k])*float(up[j*d+k]);dz+=float(dy[r*d+k])*float(down[k*f+j]);}
        z=std::max(0.f,z);dz*=2*z;
        for(int k=0;k<d;k++){
            want[r*d+k]+=float(down[k*f+j])*z*z;gx[r*d+k]+=float(up[j*d+k])*dz;
            gu[j*d+k]+=float(x[r*d+k])*dz;gv[k*f+j]+=float(dy[r*d+k])*z*z;
        }
    }
    for(int i=0;i<n*d;i++)check(float(y[i])==want[i]&&float(dx[i])==gx[i],"dense output or input gradient");
    for(int i=0;i<d*f;i++)check(du[i]==gu[i]&&dv[i]==gv[i],"dense parameter gradient");
    cublasDestroy(h);
    for(auto p:{x,y,dy,dx,up,down,b.pre,b.act})gpu(cudaFree(p));
    gpu(cudaFree(du));gpu(cudaFree(dv));
}
int main(int argc,char** argv){
    try{
        if(argc==3){
            Stream all;all.init(argv[1],0,1,8,8);
            first::screened(all,argv[1],argv[2],"");
            for(auto& phase:all.file)for(auto& f:phase)f.ahead=f.bytes;
            for(int bag:{1,8})for(int ranks:{1,2,8})for(int slices:{1,2})verify_shards(argv[1],all,bag,ranks,slices);
            puts("PASS 12 screened CPU sampler configurations, rank assignment, clock and cursor guards");
        }else if(argc==2&&std::string(argv[1])=="gpu"){
            verify_dense();puts("PASS exact dense CUDA forward, input, up and down gradients");
        }else return 2;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
