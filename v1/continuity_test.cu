// The default path runs on CPU and writes no production data.
// The explicit GPU check uses temporary artificial packs and the live ABI.
#include "stream.cuh"
#include <iostream>
#include <cassert>
#include <cmath>
#include <iomanip>
namespace fs=std::filesystem;
extern "C" {
int ch_v1_open(int,const int*,size_t);
int ch_v1_batch(int,int,int,int,double,double,double,double*,size_t);
int ch_checkpoint(int,const uint64_t*,size_t);
int ch_restore(uint64_t*,size_t);
int ch_recovery_slot();
int ch_init(int);
int ch_update(const int*,int,const int*,int,const float*,int,float,double*);
int ch_score(const uint16_t*,int,const int*,int,const int*,const uint16_t*,int,float*);
int ch_reference(const uint16_t*,int,const int*,int,const int*,const uint16_t*,int,float*);
int ch_rollout(const int*,int,const int*,int,const int*,float,int*,float*,float*);
int ch_close();
}
template<int W> void cutoff(){
    first::CheckedBatch batch;
    std::vector<uint16_t> raw((T+1)*W,67);
    raw[0]=0;raw[W]=3;raw[2*W]=91;raw[3*W]=4;raw[9*W]=2;raw[10*W]=0;
    Row row{raw.data(),0,T,false};
    batch.fill<W>(&row,1);
    auto* mask=(uint8_t*)(batch.host+raw.size()+T);
    std::vector<uint8_t> original(mask,mask+T);
    for(uint64_t cap:{0,1,2,7,10,31,63,636,1000,50000}){
        std::copy(original.begin(),original.end(),mask);
        auto left=cap;
        auto used=first::cap_batch(batch,1,W,left);
        uint64_t total=0;
        for(int a=0;a<T;a++)for(int b=0;b<W;b++){
            bool keep=(original[a]>>b)&1;
            assert(bool((mask[a]>>b)&1)==(keep&&total<cap));
            if(keep&&raw[(a+1)*W+b]>=16)total++;
        }
        assert(used==std::min(total,cap)&&used+left==cap);
    }
}
static void packs(const fs::path& r){
    for(int ph=0;ph<4;ph++)for(int j=0;j<Sources;j++)if(Mix[std::min(ph,2)][j]){
        auto data=r/"data"/first::key(ph,j), skip=r/"skip"/first::key(ph,j);
        fs::create_directories(data.parent_path());fs::create_directories(skip.parent_path());
        std::ofstream f(data,std::ios::binary);
        int width=(T+1)*(ph?1:8);
        std::vector<uint16_t> row(width);
        uint32_t state=777+j;
        for(int i=0;i<(ph?1:128);i++){
            for(auto& v:row){state=state*1664525+1013904223;v=16+(state>>18);}
            row[0]=0;
            f.write((char*)row.data(),2*width);
        }
        uint64_t bytes=f.tellp();assert(f.good());
        assert(std::ofstream(skip,std::ios::binary).write((char*)&bytes,8));
    }
    setenv("CH_DATA",(r/"data").c_str(),1);setenv("CH_EXCLUSIONS",(r/"skip").c_str(),1);
    setenv("CH_RESUME",r.c_str(),1);setenv("CH_OUT",r.c_str(),1);
    unsetenv("CH_AT");unsetenv("CH_TARGETS");unsetenv("CH_STOCK");
}
using Counters=std::array<uint64_t,5>;
static void save(const fs::path& r,Counters meta){
    std::ofstream(r/"recovery.next")<<"test\n";
    assert(!ch_checkpoint(0,meta.data(),5));
}
static void close_enough(const char* label,double x,double y){
    std::cout<<std::setprecision(10)<<label<<": "<<x<<" restored "<<y<<" delta "<<std::abs(x-y)<<std::endl;
    assert(std::isfinite(x)&&std::isfinite(y)&&std::abs(x-y)<1.e-4*std::max(1.,std::abs(x)));
}
static void gpu_check(const fs::path& r){
    packs(r);
    std::vector<int> prefix(V,-1);
    assert(!ch_v1_open(0,prefix.data(),prefix.size()));
    double first[7]={},a[7]={},b[7]={};
    auto update=[&](int i,double* v){assert(!ch_v1_batch(i,0,-1,27648,(i+1.)/19,.85,0,v,7));};
    update(0,first);
    Counters saved{1,123,Global*T*8,uint64_t(first[4]),1}, restored{};
    save(r,saved);
    update(1,a);assert(!ch_close());
    assert(!ch_v1_open(1,prefix.data(),prefix.size())&&!ch_restore(restored.data(),5));
    assert(restored==saved&&ch_recovery_slot()==0);
    update(1,b);assert(!ch_close());
    assert(a[4]==b[4]&&a[4]==Global*T*8&&a[6]==b[6]);
    close_enough("base loss",a[0],b[0]);close_enough("base gradient norm",a[1],b[1]);

    auto p=r/"post";
    fs::create_directory(p);
    setenv("CH_RESUME",(r/"resume").c_str(),1);setenv("CH_POLICY_REF",(r/"resume").c_str(),1);
    setenv("CH_OUT",p.c_str(),1);
    assert(!ch_init(3)&&!ch_restore(restored.data(),5));
    int x[]={0,45,56,73,0,11,25,16},cu[]={0,4,8},seeds[]={1,2},draw[2];
    float weight[]={0,1,1,0,0,-.25f,-.25f,0},entropy[2],logp[2];
    assert(!ch_rollout(x,8,cu,2,seeds,1,draw,entropy,logp));
    for(int i=0;i<2;i++)assert(draw[i]!=1&&std::isfinite(entropy[i])&&entropy[i]>0&&std::isfinite(logp[i])&&logp[i]<=0);
    uint16_t ids[8],ys[]={56,25};std::copy(x,x+8,ids);
    int rows[]={1,5};float actor[2],ref[2];
    assert(!ch_score(ids,8,cu,2,rows,ys,2,actor)&&!ch_reference(ids,8,cu,2,rows,ys,2,ref));
    for(int i=0;i<2;i++)close_enough("reference NLL",actor[i],ref[i]);
    auto post=[&](int tick,double* out){assert(!ch_update(x,8,cu,2,weight,tick,.00002f,out));};
    post(1,first);
    save(p,{1,42,8,4,0});post(2,a);assert(!ch_close());
    setenv("CH_RESUME",p.c_str(),1);
    assert(!ch_init(6)&&!ch_restore(restored.data(),5)&&restored[0]==1);
    post(2,b);assert(!ch_reference(ids,8,cu,2,rows,ys,2,actor));
    for(int i=0;i<2;i++)close_enough("frozen NLL",actor[i],ref[i]);
    close_enough("signed loss",a[0],b[0]);close_enough("signed gradient norm",a[1],b[1]);
    assert(!ch_close());
}
// Read-only, independent count in the production draw order. The CPU
// exercises the full target budget without loading or updating a model.
static int exposure(){
    std::array<unsigned,V> size{};
    for(int i=0;i<V;i++)check(bool(std::cin>>size[i])&&((i<16)==(size[i]==0)),"token length");
    constexpr uint64_t total=20000000000ULL;
    auto plan=first::read_batches(".cache/production/batches",total);
    Stream d; d.init("data/v4",0,1,Micro,8);
    first::screened(d,"data/v4",".cache/post/omissions",".cache/production");
    uint64_t bytes[4]{},used[4]{},left=total;
    for(int n=0;n<plan.size();++n){
        int ph=plan[n].phase;
        d.prepare(n,ph,0);
        int w=d.stride;
        uint64_t before=left;
        for(int j=0;j<Global&&left;j++){
            const auto* p=d.desc[j].src;
            bool meta=false;
            for(int i=0;i<=T&&left;i++){
                bool bos=false;
                for(int b=0;b<w&&left;b++){
                    int v=*p++;bos|=v==0;meta|=v==3;
                    if(i>0&&v>=16&&!meta&&(w==1||!bos)){left--;bytes[ph]+=size[v];}
                    if(v==4)meta=false;
                }
            }
        }
        check(before-left==plan[n].labels,"exposure differs from masked rehearsal");
        used[ph]+=before-left;
    }
    check(left==0,"missing exposure");d.validate(d.rng);
    uint64_t sum=0;
    for(int i=0;i<4;++i){
        std::cout<<Phase[i]<<" eligible="<<used[i]<<" bytes="<<bytes[i]<<'\n';
        sum+=bytes[i];
    }
    std::cout<<"total="<<total<<" bytes="<<sum<<'\n';
    return 0;
}
int main(int argc,char** argv){
    if(argc==2&&std::string(argv[1])=="--exposure")return exposure();
    cutoff<1>();cutoff<8>();
    std::cout<<"Masked terminal targets, metadata and bag boundaries: PASS"<<std::endl;
    if(argc==1)return 0;
    if(argc!=3||std::string(argv[1])!="--gpu"||!fs::create_directory(argv[2]))return 2;
    gpu_check(argv[2]);
    std::cout<<"Isolated V1 and signed post-training restart: PASS"<<std::endl;
}
