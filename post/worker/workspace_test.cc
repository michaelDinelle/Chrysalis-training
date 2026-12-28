// Run only on an idle GPU with generated documents in a temporary run root.
// Never write a parent or create an experiment record.
#include <cmath>
#include <chrono>
#include <fstream>
#include <vector>
#include <cstdlib>
#include <filesystem>
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <dlfcn.h>
namespace fs=std::filesystem;
void check(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
struct Engine {
    void* api;
    int (*open)(int);
    int (*close)();
    int (*load)(uint64_t*,size_t);
    int (*logits)(const int*,int,float*);
    int (*step)(const int*,int,const int*,int,const float*,int,float,double*);
    int (*save)(int,const uint64_t*,size_t);
    int (*score)(const uint16_t*,int,const int*,int,const int*,const uint16_t*,int,float*);
    int (*observe)(int);
    int (*sample)(const int*,int,const int*,int,const int*,float,int*);
    Engine(const char* path):api(dlopen(path,RTLD_LOCAL|RTLD_NOW)){
        if(!api)throw std::runtime_error(dlerror());
#define USE(v,name) v=reinterpret_cast<decltype(v)>(dlsym(api,"ch_" name));check(v!=nullptr,name);
        USE(open,"init") USE(close,"close") USE(load,"restore") USE(step,"update")
        USE(logits,"logits") USE(save,"checkpoint") USE(score,"score") USE(observe,"observe") USE(sample,"sample")
#undef USE
    }
    void start(int mode,const fs::path& out,const fs::path& src,int tick=0){
        setenv("CH_OUT",out.c_str(),1);setenv("CH_RESUME",src.c_str(),1);
        unsetenv("CH_AT");unsetenv("CH_POLICY_REF");
        uint64_t state[5];
        check(!open(mode)&&!load(state,5)&&(!tick||state[0]==uint64_t(tick)),"adapter initialization");
    }
    std::vector<float> read(){
        int x[]={0,133,217,516,812,417,777};
        std::vector<float> v(65536);
        check(!logits(x,7,v.data()),"log probability read");
        return v;
    }
    float packet(int prior,int future){
        uint16_t tokens[]={0,uint16_t(prior),781,0,133,217,516,812,417,777,uint16_t(future),829},y=140;
        int cu[]={0,3,12},rows[]={9};
        float n=0;
        check(!score(tokens,12,cu,2,rows,&y,1,&n)&&std::isfinite(n),"packed score");return n;
    }
    void timing(int batch,int length){
        using clock=std::chrono::steady_clock;
        std::vector<int> x(batch*length),cu(batch+1),seeds(batch),output(batch);
        for(int i=0;i<=batch;i++)cu[i]=length*i;
        for(int i=0;i<batch*length;i++)x[i]=(i%length)?16+(i*941)%60612:0;
        std::vector<double> times;
        for(int repeat=0;repeat<47;repeat++){
            auto start=clock::now();
            check(!sample(x.data(),x.size(),cu.data(),batch,seeds.data(),0.f,output.data()),"greedy probe");
            double ms=std::chrono::duration<double,std::milli>(clock::now()-start).count();
            if(repeat>=6)times.push_back(ms);
        }
        std::sort(times.begin(),times.end());
        std::cout<<"batch="<<batch<<" positions="<<length<<" p50_ms="<<times[20]<<" p95_ms="<<times[38]
            <<" next_tokens_per_s="<<batch*1000./times[20]<<"\n";
    }
    double train(int i,int profile){
        std::vector<int> x(256),cu{0,128,256};
        std::vector<float> weights(256);
        for(int j=0;j<256;j++){x[j]=j%128==0?0:32+(j*13+i)%919;weights[j]=(j%128<90||j%128==127)?0.f:1.f;}
        double out[2]{};
        check(!step(x.data(),256,cu.data(),2,weights.data(),i,profile<=11?.001f:.0001f,out),"synthetic gradient");
        check(std::isfinite(out[0])&&std::isfinite(out[1])&&out[1]>0,"nonfinite or absent gradients");
        return out[1];
    }
    int pinned(bool first){
        int x[]={0,44,51,81,109},cu[]={0,5},seed=1,choice;
        check(!observe(first?2:3)&&!sample(x,5,cu,1,&seed,0.f,&choice)&&!observe(0),"policy snapshot");
        return choice;
    }
};
double diff(const std::vector<float>& a,const std::vector<float>& b){
    double d=0;
    for(size_t j=0;j<a.size();j++){
        check(std::isfinite(a[j])&&std::isfinite(b[j]),"nonfinite predictions");
        d=std::max(d,std::abs(double(a[j])-b[j]));
    }
    return d;
}
int main(int argc,char** argv){
    if(argc==4&&std::string(argv[1])=="--time"){
        auto start=std::chrono::steady_clock::now();
        Engine frozen(argv[2]);
        frozen.start(2,argv[3],argv[3]);
        std::cout<<"library_and_checkpoint_ms="<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()<<"\n";
        frozen.timing(1,512);frozen.timing(32,256);
        check(!frozen.close(),"close timing");
        return 0;
    }
    if(argc!=5)return 2;
    fs::path root=argv[4],p=argv[3];
    Engine base(argv[1]),adapter(argv[2]);
    base.start(2,root,p);
    auto v=base.read();float reference=base.packet(230,871);
    check(!base.close(),"close frozen");
    for(int k=1;k<=13;++k){
        auto out=root/std::to_string(k);
        check(fs::create_directories(out/"source"),"temp root must be new");
        fs::create_hard_link(p/"final/model.safetensors",out/"source/foundation.safetensors");
        std::ofstream(out/"source/workspace")<<k<<"\n";
        adapter.start(3,out,p/"final");
        auto w=adapter.read();
        const double gap=diff(w,v);
        std::cout<<"mode="<<k<<" zero_gap="<<gap<<std::flush;
        check(gap<=2e-6&&std::abs(adapter.packet(230,871)-reference)<2.e-6,"initial distribution differs");
        int before=adapter.pinned(true);
        double mag=adapter.train(1,k);
        check(adapter.pinned(false)==before,"pinned state changed");
        auto h=adapter.read();const double learned=diff(h,v);
        check(learned>1.e-5,"unchanged logits");
        const double causal=std::abs(adapter.packet(230,871)-adapter.packet(442,51));
        check(causal<2.e-6,"future or previous document leakage");
        uint64_t meta[]={1,10,256,74,0};
        std::ofstream(out/"recovery.next")<<"synthetic";
        check(!adapter.save(0,meta,5)&&!adapter.save(1,meta,5),"durable save");
        double updated=adapter.train(2,k);
        auto end=adapter.read();
        check(!adapter.close(),"close");
        adapter.start(6,out,out,1);
        check(diff(adapter.read(),h)<2.e-6,"restore changed probabilities");
        adapter.train(2,k);
        double restart=diff(adapter.read(),end);
        check(restart<2.e-5,"recovered optimizer mismatch");
        check(!adapter.close(),"close");
        adapter.start(2,out,out,1);
        double inference=diff(adapter.read(),h);
        check(inference<2.e-6,"inference path changed probabilities");
        check(!adapter.close(),"close");
        std::cout<<" update="<<learned<<" causal="<<causal<<" norm="<<mag<<","<<updated
            <<" resume="<<restart<<" inference="<<inference<<"\n"<<std::flush;
    }
}
