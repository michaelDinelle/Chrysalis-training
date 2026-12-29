// Opt-in differential tests. The driver is linked once. LD_LIBRARY_PATH
// selects either the sealed V1 library or a disposable study library.
#include "eval.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
namespace fs=std::filesystem;
using State=std::array<uint64_t,5>;
using Clock=std::chrono::steady_clock;
constexpr int V=65536, positions=262144;
extern "C" {
int ch_init(int);
int ch_close();
int ch_restore(uint64_t*,size_t);
int ch_checkpoint(int,const uint64_t*,size_t);
int ch_v1_open(int,const int*,size_t);
int ch_v1_batch(int,int,int,int,double,double,double,double*,size_t);
int ch_v1_average(int);
int ch_logits(const int*,int,float*);
int ch_measure(const uint16_t*,int,const int*,int,const int*,const uint16_t*,int,int,float*);
int ch_observe(int);
int ch_depth_stats(uint64_t*,size_t) __attribute__((weak));
}
static void check(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
static double seconds(Clock::time_point a){return std::chrono::duration<double>(Clock::now()-a).count();}
static void memory(const char* stage){
    size_t free,total;
    check(cudaDeviceSynchronize()==cudaSuccess && cudaMemGetInfo(&free,&total)==cudaSuccess,"GPU memory");
    std::cout<<stage<<" used_MiB="<<((total-free)>>20)<<" free_MiB="<<(free>>20);
    if(ch_depth_stats){
        uint64_t p[6];
        check(!ch_depth_stats(p,6),"missing measurements");
        std::cout<<" blocks="<<p[0]<<" params="<<p[1]<<" peaks_MiB(store,permanent,tmp,slots)=";
        for(int i=2;i<6;i++)std::cout<<(i==2?"":",")<<((p[i]+1048575)>>20);
    }
    std::cout<<std::endl;
}
static void predictions(std::ofstream& file){
    std::vector<int> ids(2048);
    for(int j=0;j<2048;j++)ids[j]=j?16+((j*331+127)%65472):0;
    std::vector<float> scores(V);
    for(int n:{1,32,257,2048}){
        check(!ch_logits(ids.data(),n,scores.data()),"logits");
        double mass=0;
        for(auto x:scores){check(std::isfinite(x)||x==-INFINITY,"nonfinite prediction");mass+=std::exp(double(x));}
        check(std::abs(mass-1)<1e-3,"invalid probability mass");
        file.write((char*)scores.data(),V*sizeof(float));
    }
}
static int packet(void* ctx,const uint16_t* ids,int n,const int* cu,int k,const int* rows,const uint16_t* y,int count,bool exact,float* out){
    int rc=ch_measure(ids,n,cu,k,rows,y,count,exact,out);
    if(!rc)static_cast<std::ofstream*>(ctx)->write((char*)out,count*sizeof(float));
    return rc;
}
static void replay(std::ofstream& file){
    State m{};
    check(!ch_init(2)&&!ch_restore(m.data(),m.size())&&m[0]&&m[2],"restore frozen model");
    file.write((char*)m.data(),sizeof(m));
    predictions(file);
    double scores[6]{};
    check(!run_eval("data/eval.bin",packet,&file,scores),"full validation and diagnostics");
    file.write((char*)scores,sizeof(scores));
    std::cout<<"step="<<m[0]<<" six";
    for(double s:scores)std::cout<<" "<<std::setprecision(17)<<s;
    std::cout<<std::endl;
    memory("replay");
    check(!ch_close(),"close");
}

// Exercise the real ABI at full batch size. These are finite shape probes,
// deliberately jumping between phases, never scored training trajectories.
static void training(std::ofstream& trace,int blocks,bool init_only){
    check((blocks==8||ch_depth_stats)&&blocks>=4&&blocks<=16&&blocks%4==0,"unsupported depth");
    fs::path dir=std::getenv("CH_OUT");
    check(dir==std::getenv("CH_RESUME")&&fs::is_empty(dir),"disposable test directory required");
    std::vector<int> prefix(V);
    for(int& id:prefix)check(bool(std::cin>>id),"prefix table");
    check(!ch_v1_open(0,prefix.data(),prefix.size()),"pretrain open");
    memory("initialized");
    predictions(trace);
    if(init_only){check(!ch_close(),"close");return;}
    // Live decoding pins a snapshot while optimizer and average remain resident.
    check(!ch_observe(2),"pin live decoder");
    predictions(trace);
    check(!ch_observe(0),"return to training");
    memory("pinned");
    State meta{};
    const uint64_t params=117573250ull+136580462ull*(blocks/4);
    auto batch=[&](int phase,int window,int subset,double lr,double momentum,double lambda){
        double info[7]={};
        auto start=Clock::now();
        check(!ch_v1_batch(meta[0],phase,window,subset,lr,momentum,lambda,info,7),"full training step");
        int slots=positions*(phase?1:8);
        check(info[3]==params&&info[0]>0&&info[1]>0&&info[4]>0&&info[4]<=slots&&info[5]>0,"invalid update");
        for(auto x:info)check(std::isfinite(x),"nonfinite update");
        std::cout<<std::setprecision(10)<<"step "<<meta[0]<<" ph="<<phase<<" candidates="<<info[6]
                 <<" loss="<<info[0]<<" grad="<<info[1]<<" labels="<<info[4]<<" max_load="<<info[5]
                 <<" ms="<<seconds(start)*1000<<std::endl;
        ++meta[0];meta[2]+=slots;meta[3]+=uint64_t(info[4]);meta[4]+=phase==0;
        return std::array<double,4>{info[0],info[1],info[4],info[6]};
    };
    for(int i=0;i<11;i++)batch(0,-1,27648,(i+1.)/19,.85,.25);
    memory("warm");
    for(int i=0;i<3;i++)batch(0,709,27648,1,.98,.25);
    memory("bags");
    for(int i=0;i<3;i++)batch(1,1250,12288,1,.98,.25);
    batch(1,1840,24576,1,.98,.11);
    memory("tokens");
    for(int i=0;i<3;i++)batch(2,0,24576,.5,.98,0);
    memory("decay");
    check(!ch_observe(3),"return to pinned decoder");
    predictions(trace);
    check(!ch_observe(0),"leave pinned decoder");
    auto fp8=[&](int i){
        auto result=batch(3,0,0,.05+(7-i)*.01,.98,0);
        check(!ch_v1_average(i==7),"terminal average");
        return result;
    };
    for(int i=0;i<7;i++)fp8(i);
    memory("fp8");
    // Save the sampler + optimizer + partial average at the most expensive
    // recovery boundary. Compare the same final update with and without restart.
    auto saved=meta;
    std::ofstream(dir/"recovery.next")<<"depth test\n";
    check(!ch_checkpoint(0,meta.data(),meta.size()),"backup");
    auto a=fp8(7);
    memory("averaged");
    check(!ch_observe(1),"validation mode");
    predictions(trace);
    check(!ch_observe(0)&&!ch_close(),"close before restore");
    check(!ch_v1_open(1,prefix.data(),prefix.size()),"recovery open");
    check(!ch_restore(meta.data(),meta.size())&&meta==saved,"restored cursor");
    check(!ch_observe(2)&&!ch_observe(0),"pin after restore");
    auto b=fp8(7);
    for(int i=0;i<4;i++)check(i<2?std::abs(a[i]-b[i])<=1.e-4*std::max(1.,std::abs(a[i])):a[i]==b[i],"next update after restore");
    memory("resumed");
    check(!ch_checkpoint(1,meta.data(),meta.size())&&!ch_close(),"final");
    State final{};
    check(!ch_init(2)&&!ch_restore(final.data(),5)&&final==meta,"frozen reload");
    predictions(trace);
    memory("inference");
    check(!ch_close(),"close");
}

// Compare every prediction with the sealed engine, including the responses
// used by the official evaluator. Parallel sums may differ by a few ulps.
static double difference(std::ifstream& a,std::ifstream& b,size_t n){
    double worst=0;
    std::vector<float> x(65536),y(65536);
    while(n){
        size_t k=std::min(n,x.size());n-=k;
        check(bool(a.read((char*)x.data(),4*k))&&bool(b.read((char*)y.data(),4*k)),"short trace");
        for(size_t j=0;j<k;j++){
            check(std::isfinite(x[j])&&std::isfinite(y[j]),"invalid trace");
            worst=std::max(worst,std::abs(double(x[j])-y[j]));
        }
    }
    return worst;
}
static void compare(const fs::path& ref,const fs::path& study){
    const auto size=fs::file_size(ref);
    const size_t probes=4*V,header=sizeof(State),tail=6*sizeof(double);
    check(size==fs::file_size(study)&&size>header+tail+4*probes&&(size-header-tail)%4==0,"trace lengths");
    std::ifstream a(ref,std::ios::binary),b(study,std::ios::binary);
    State m{},n{};
    a.read((char*)m.data(),header);b.read((char*)n.data(),header);
    check(m==n&&m[0]&&m[2],"checkpoint counters");
    double logits=difference(a,b,probes),items=difference(a,b,(size-header-tail)/4-probes);
    std::cout<<"max_abs_logit="<<logits<<" max_abs_item="<<items<<std::endl;
    check(logits<=1.e-5&&items<=1.e-5,"individual predictions outside tolerance");
    for(int i=0;i<6;i++){
        double x,y;
        check(bool(a.read((char*)&x,sizeof(x)))&&bool(b.read((char*)&y,sizeof(y))),"incomplete evaluation");
        check(std::abs(x-y)<=(i==1?1.e-4:1.e-5),"aggregate score outside V1 replay tolerance");
    }
}
// Resume the same pre-update checkpoint in both engines to isolate the
// gradient and optimizer step from drift along independently sampled runs.
static void fork_step(std::ofstream& trace,bool validate){
    fs::path dir=std::getenv("CH_OUT");
    check(dir!=std::getenv("CH_RESUME")&&fs::is_empty(dir),"fresh fork directory required");
    std::vector<int> prefix(V);
    for(int& id:prefix)check(bool(std::cin>>id),"prefix table");
    State meta{};
    check(!ch_v1_open(1,prefix.data(),prefix.size())&&!ch_restore(meta.data(),5)&&meta[0]==28,"recovery fork");
    if(validate){
        check(!ch_observe(2)&&!ch_observe(0),"retain live decoding snapshot");
    }else{
        std::ofstream(dir/"recovery.next")<<"depth test\n";
        check(!ch_checkpoint(0,meta.data(),5),"round trip");
    }
    double info[7]={};
    check(!ch_v1_batch(meta[0],3,0,0,.05,.98,0,info,7)&&!ch_v1_average(1),"shared final update");
    std::cout<<std::setprecision(14)<<"fork loss="<<info[0]<<" gradient="<<info[1]<<" targets="<<info[4]<<std::endl;
    check(!ch_observe(1),"fork validation");
    predictions(trace);
    if(validate){
        // No leaderboard or release writes. Use the full evaluator with
        // training, pinned decoding, optimizer and average still allocated.
        double scores[6]{};
        memory("before-suite");
        check(!run_eval("data/eval.bin",packet,&trace,scores),"resident evaluation");
        memory("after-suite");
    }
    check(!ch_observe(0)&&!ch_close(),"fork teardown");
}
int main(int argc,char** argv) try{
    if(argc==4&&std::string(argv[1])=="compare"){compare(argv[2],argv[3]);return 0;}
    check(argc==3&&std::getenv("CH_OUT")&&std::getenv("CH_RESUME"),"expected test mode and scratch file");
    check(!fs::exists(argv[2]),"refuse to overwrite evidence");
    std::ofstream trace;
    trace.exceptions(std::ios::badbit|std::ios::failbit);
    trace.open(argv[2],std::ios::binary);
    auto t=Clock::now();
    std::string action=argv[1];
    if(action=="replay")replay(trace);
    else if(action=="fork"||action=="resident")fork_step(trace,action=="resident");
    else if(action=="train-test"||action=="init"){
        check(std::getenv("EXPECTED_BLOCKS"),"expected geometry");
        training(trace,std::stoi(std::getenv("EXPECTED_BLOCKS")),action=="init");
    }else throw std::runtime_error("invalid check");
    trace.close();
    std::cout<<"ok "<<action<<" seconds="<<seconds(t)<<std::endl;
    return 0;
}catch(const std::exception& e){std::cerr<<"depth check: "<<e.what()<<std::endl;return 1;}
