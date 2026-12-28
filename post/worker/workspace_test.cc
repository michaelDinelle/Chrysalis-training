// Run only on an idle GPU with generated documents in a temporary run root.
// Never write a parent or create an experiment record.
#include <cmath>
#include <cstring>
#include <chrono>
#include <fstream>
#include <vector>
#include <cstdlib>
#include <filesystem>
#include <algorithm>
#include <iostream>
#include <iomanip>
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
    decltype(score) ref;
    int (*observe)(int);
    int (*sample)(const int*,int,const int*,int,const int*,float,int*);
    Engine(const char* path):api(dlopen(path,RTLD_LOCAL|RTLD_NOW)){
        if(!api)throw std::runtime_error(dlerror());
#define USE(v,name) v=reinterpret_cast<decltype(v)>(dlsym(api,"ch_" name));check(v!=nullptr,name);
        USE(open,"init") USE(close,"close") USE(load,"restore") USE(step,"update")
        USE(logits,"logits") USE(save,"checkpoint") USE(score,"score") USE(ref,"reference") USE(observe,"observe") USE(sample,"sample")
#undef USE
    }
    void start(int mode,const fs::path& out,const fs::path& src,int tick=0,const fs::path& parent={}){
        setenv("CH_OUT",out.c_str(),1);setenv("CH_RESUME",src.c_str(),1);
        unsetenv("CH_AT");unsetenv("CH_POLICY_REF");
        if(!parent.empty())setenv("CH_POLICY_REF",parent.c_str(),1);
        uint64_t state[5];
        check(!open(mode)&&!load(state,5)&&(!tick||state[0]==uint64_t(tick)),"adapter initialization");
    }
    std::vector<float> read(){
        int x[]={0,133,217,516,812,417,777};
        std::vector<float> v(65536);
        check(!logits(x,7,v.data()),"log probability read");
        return v;
    }
    float packet(int prior,int future,bool frozen=false){
        uint16_t tokens[]={0,uint16_t(prior),781,0,133,217,516,812,417,777,uint16_t(future),829},y=140;
        int cu[]={0,3,12},rows[]={9};
        float n=0;
        check(!(frozen?ref:score)(tokens,12,cu,2,rows,&y,1,&n)&&std::isfinite(n),"packed score");return n;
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
    double projected(int i,bool opposite){
        using Run=int(*)(const int*,int,const int*,int,const float*,const float*,int,float,double*);
        auto fn=reinterpret_cast<Run>(dlsym(api,"ch_workspace_project"));
        check(fn!=nullptr,"no projection worker");
        std::vector<int> x(256),cu{0,128,256};
        std::vector<float> w(256),g(256);
        for(int j=0;j<256;j++){
            x[j]=j%128==0?0:32+(j*13+i)%919;
            g[j]=(j%128<90||j%128==127)?0.f:1.f;
            w[j]=opposite?-g[j]:g[j];
        }
        double out[4]{};
        check(!fn(x.data(),256,cu.data(),2,w.data(),g.data(),i,.0001f,out),"projected update");
        check(std::isfinite(out[2])&&std::isfinite(out[3]),"nonfinite projection");
        if(opposite)check(out[2]>0&&std::abs(out[3])<out[2]*.001,"adversarial direction not projected");
        else check(out[2]<0&&out[3]==out[2],"aligned direction changed");
        std::cout<<" probe["<<i<<"]="<<std::setprecision(12)<<out[1]<<","<<out[2]<<","<<out[3]<<std::flush;
        return out[2]>0?std::abs(out[3]/out[2]):0;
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
// Two identical synthetic full-size updates. Compare a direct continuation,
// a relaunch and a second independent restart at the byte level.
void packed_update(Engine& e,int tick,bool project){
    constexpr int N=16384;
    int lengths[]={17,33,45,74,123,193,319,449,811,957,1139,1537,1859};
    std::vector<int> x(N),cu{0};
    std::vector<float> w(N),keep(N);
    for(int i=0,lo=0;lo<N;i++){
        int n=std::min(N-lo,lengths[(i+tick)%13]);
        if(N-lo-n<16)n=N-lo;
        for(int k=0;k<n;k++){
            int t=lo+k;
            x[t]=(k==0||k+1==n)?0:16+((t*71+(i+1)*347+tick*37)%52643);
            w[t]=(k+1>=n/3&&k+1<n)?.003f*(1+i%5):0.f;
            keep[t]=i%2==0?w[t]:0.f;
        }
        lo+=n;cu.push_back(lo);
    }
    double out[4]{};float rate=1.5e-6f;
    if(project){
        using Method=int(*)(const int*,int,const int*,int,const float*,const float*,int,float,double*);
        auto fn=reinterpret_cast<Method>(dlsym(e.api,"ch_workspace_project"));
        check(fn&&!fn(x.data(),N,cu.data(),cu.size()-1,w.data(),keep.data(),tick,rate,out),"packed projected step");
    }else check(!e.step(x.data(),N,cu.data(),cu.size()-1,w.data(),tick,rate,out),"packed step");
    std::cout<<" step="<<tick<<" grad="<<std::setprecision(12)<<out[1]<<std::flush;
}
void persist_fixture(Engine& e,const fs::path& dir,int step){
    uint64_t counters[]={uint64_t(step),10,uint64_t(step*16384),uint64_t(step*10000),0};
    std::ofstream(dir/"recovery.next")<<"synthetic";
    check(!e.save(0,counters,5),"could not save test batch");
}
void compare_bytes(const fs::path& x,const fs::path& y){
    check(fs::file_size(x)==fs::file_size(y),"optimizer or model size changed");
    std::ifstream a(x,std::ios::binary),b(y,std::ios::binary);
    std::vector<char> left(262144),right(left.size());
    size_t bytes=0;
    while(a&&b){
        a.read(left.data(),left.size());b.read(right.data(),right.size());
        check(a.gcount()==b.gcount() && !std::memcmp(left.data(),right.data(),a.gcount()),"optimizer or model bytes changed");
        bytes+=a.gcount();
    }
    check(bytes==fs::file_size(x),"short fixture read");
}
void packed_check(Engine& e,const fs::path& root,const fs::path& p){
    for(int guarded=0;guarded<=1;guarded++){
        fs::path ref=root/(std::to_string(guarded)+"-0");
        std::vector<float> anchor;
        for(int rep=0;rep<3;rep++){
            auto dir=root/(std::to_string(guarded)+"-"+std::to_string(rep));
            check(fs::create_directories(dir/"source"),"fixture path");
            fs::create_hard_link(p/"final/model.safetensors",dir/"source/foundation.safetensors");
            std::ofstream(dir/"source/workspace")<<"13\n";
            e.start(3,dir,p/"final");
            std::cout<<"guard="<<guarded<<" repeat="<<rep;
            packed_update(e,1,guarded);
            persist_fixture(e,dir,1);
            if(rep){check(!e.close(),"close");e.start(6,dir,dir,1);}
            packed_update(e,2,guarded);
            auto h=e.read();if(rep==0)anchor=h;
            persist_fixture(e,dir,2);
            check(!e.close(),"close");
            check(diff(h,anchor)==0,"full packet restart changed predictions");
            if(rep)for(auto name:{"resume.prev","resume"}){

                for(auto f:{"model.safetensors","optimizer"})compare_bytes(ref/name/f,dir/name/f);
            }
            std::cout<<" exact_parameters_and_moments=1\n";
        }
    }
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
    for(int k=1;k<=16;++k){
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
        std::cout<<" raw_restart="<<restart<<std::flush;
        check(restart<2.e-5,"recovered optimizer mismatch");
        check(!adapter.close(),"close");
        adapter.start(2,out,out,1);
        float anchor=adapter.packet(230,871);
        double inference=diff(adapter.read(),h);
        check(inference<2.e-6,"inference path changed probabilities");
        check(!adapter.close(),"close");
        if(k==13){
            adapter.start(3,out,p/"final");
            adapter.projected(1,false);
            double match=diff(adapter.read(),h);std::cout<<" aligned_gap="<<match<<std::flush;
            check(match<2.e-5,"reference changed an aligned step");
            check(!adapter.close(),"close");
            fs::path probe=root/"projection";
            check(fs::create_directories(probe/"source"),"test origin");
            fs::create_hard_link(p/"final/model.safetensors",probe/"source/foundation.safetensors");
            std::ofstream(probe/"source/workspace")<<"13\n";
            adapter.start(3,probe,p/"final");
            double residual=adapter.projected(1,true);
            auto projected=adapter.read();
            std::ofstream(probe/"recovery.next")<<"synthetic";
            check(!adapter.save(0,meta,5)&&!adapter.save(1,meta,5),"projection save");
            adapter.projected(2,true);auto twice=adapter.read();
            check(!adapter.close(),"close");
            adapter.start(6,probe,probe,1);
            check(diff(adapter.read(),projected)<2.e-6,"projection restore");
            adapter.projected(2,true);
            double projected_gap=diff(adapter.read(),twice);
            std::cout<<" projected_restart="<<projected_gap<<std::flush;
            check(projected_gap<2.e-5,"projected training resumption mismatch");
            check(!adapter.close(),"close");
            std::cout<<" projection_ratio="<<residual;
            fs::path direct=root/"direct";
            check(fs::create_directories(direct/"source"),"direct origin");
            fs::create_hard_link(p/"final/model.safetensors",direct/"source/foundation.safetensors");
            std::ofstream(direct/"source/workspace")<<"13\n";
            adapter.start(3,direct,p/"final",0,p/"final");
            check(diff(adapter.read(),v)<2.e-6&&std::abs(adapter.packet(230,871,true)-reference)<2.e-6,"full policy/reference mismatch");
            adapter.train(1,k);
            check(diff(adapter.read(),h)<2.e-5&&std::abs(adapter.packet(230,871,true)-reference)<2.e-6,"full parent moved");
            std::ofstream(direct/"recovery.next")<<"direct";
            check(!adapter.save(0,meta,5)&&!adapter.save(1,meta,5)&&!adapter.close(),"direct policy save");
            adapter.start(6,direct,direct,1,p/"final");
            check(diff(adapter.read(),h)<2.e-6&&std::abs(adapter.packet(230,871,true)-reference)<2.e-6,"direct reference changed");
            adapter.train(2,k);check(diff(adapter.read(),end)<2.e-5,"direct optimizer changed on recovery");
            check(!adapter.close(),"close");std::cout<<" direct_restore=pass";
            fs::path branch=root/"branch";
            check(fs::create_directories(branch/"source"),"policy test output");
            fs::create_hard_link(out/"source/foundation.safetensors",branch/"source/foundation.safetensors");
            std::ofstream(branch/"source/workspace")<<"13\n";
            auto sft=out/"final";
            adapter.start(3,branch,sft,1,sft);
            check(diff(adapter.read(),h)<2.e-6 && std::abs(adapter.packet(230,871,true)-anchor)<2.e-6,"reference or policy differs from SFT");
            adapter.train(1,k);
            auto policy=adapter.read();
            check(diff(policy,h)>1.e-5 && std::abs(adapter.packet(230,871,true)-anchor)<2.e-6,"policy update moved reference");
            std::ofstream(branch/"recovery.next")<<"synthetic";
            check(!adapter.save(0,meta,5)&&!adapter.save(1,meta,5),"policy save");
            adapter.train(2,k);auto continued=adapter.read();
            check(!adapter.close(),"close");
            adapter.start(6,branch,branch,1,sft);
            check(diff(adapter.read(),policy)<2.e-6 && std::abs(adapter.packet(230,871,true)-anchor)<2.e-6,"wrong policy after restart");
            adapter.train(2,k);
            double policy_gap=diff(adapter.read(),continued);std::cout<<" policy_restart="<<policy_gap<<std::flush;
            check(policy_gap<2.e-5,"continuation differs after restart");
            check(!adapter.close(),"close");
            adapter.start(2,branch,branch,1);
            check(diff(adapter.read(),policy)<2.e-6,"policy deployment differs");
            check(!adapter.close(),"close");
            std::cout<<" policy_restore=pass frozen_parent=pass";
        }
        std::cout<<" update="<<learned<<" causal="<<causal<<" norm="<<mag<<","<<updated
            <<" resume="<<restart<<" inference="<<inference<<"\n"<<std::flush;
    }
    packed_check(adapter,root,p);
}
