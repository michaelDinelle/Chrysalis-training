// Distributed smoke test. Exercise the actual CUDA worker only on synthetic rows.
// No evaluator, project files, source text or model weights are required.
#include "distributed.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
namespace fs=std::filesystem;
using namespace std;
using Tick=chrono::steady_clock;
extern "C" {
int ch_init(int),ch_rank(),ch_world(),ch_micros(),ch_begin(int,int,int,double,double),ch_micro(int),ch_end(double*,size_t);
int ch_checkpoint(int,const uint64_t*,size_t),ch_restore(uint64_t*,size_t),ch_close();
uint64_t ch_clock(uint64_t),ch_params();
}
static void demand(bool ok,const char* msg){if(!ok)throw runtime_error(msg);}
static void fixture(){
    // Paths come from the native loader at build time. Only the relative pool
    // names and lengths enter the fixture. Recreate each row locally.
    string pool;
    int n=0;
    while(cin>>pool){
        const auto cut=pool.find('/');
        demand(cut!=string::npos&&pool.find('/',cut+1)==string::npos&&pool.find("..")==string::npos&&
            cut>0&&pool.find_first_not_of("abcdefghijklmnopqrstuvwxyz_./0123456789")==string::npos,"pool");
        fs::create_directories("rows/"+pool.substr(0,cut));
        fs::create_directories("masks/"+pool.substr(0,cut));
        ofstream data("rows/"+pool,ios::binary),mask("masks/"+pool,ios::binary);
        uint32_t u=31u+ ++n;
        for(int r=0;r<768;r++){
            uint16_t line[2049];
            for(int i=0;i<=2048;i++){
                u=u*1664525u+1013904223u;
                line[i]=(i%256==0)?0:16+((u>>16)%2048);
            }
            data.write((char*)line,sizeof line);
        }
        uint64_t bytes=data.tellp();
        mask.write((char*)&bytes,8);
        data.close();mask.close();
        demand(data&&mask&&bytes==2*768*2049,"synthetic data");
    }
    demand(n==72,"expected 72 files");
}
static void collectives(){
    cudaStream_t stream;
    float* p=nullptr;
    const int n=ch_world();
    vector<float> cpu(n);
    demand(cudaStreamCreate(&stream)==0&&cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(float))==0,"allocate");
    float a=ch_rank()+1.f;
    demand(!cudaMemcpy(p,&a,4,cudaMemcpyHostToDevice)&&!dist_average(p,1,stream)&&!dist_sync(stream),"mean");
    demand(!cudaMemcpy(cpu.data(),p,4,cudaMemcpyDeviceToHost)&&cpu[0]==(n+1)*.5f,"incorrect mean");
    demand(!cudaMemcpy(p+ch_rank(),&a,4,cudaMemcpyHostToDevice)&&!dist_allgather(p+ch_rank(),p,4,stream)&&
        !dist_sync(stream)&&!cudaMemcpy(cpu.data(),p,4*n,cudaMemcpyDeviceToHost),"gather");
    for(int i=0;i<n;i++)demand(cpu[i]==i+1,"rank order");
    demand(ch_clock(ch_rank()+777)==777,"clock broadcast");
    cudaFree(p);cudaStreamDestroy(stream);
}
static void run(bool restart){
    demand(!ch_init(restart?1:0),"init");
    collectives();
    uint64_t st[5]={};
    if(restart)demand(!ch_restore(st,5)&&st[0]==16,"restart");
    const int r=ch_rank(),world=ch_world();
    double v[5]{},time=0;
    for(int i=st[0];i<32;i++){
        int phase=i<12?0:i<20?1:i<26?2:3;
        double p=i<11?0.:(i-11)/21.;
        auto begin=Tick::now();
        demand(!ch_begin(i,phase,i<11?-1:256,p,.5),"batch");
        for(int j=0;j<ch_micros();j++)demand(!ch_micro(j),"microbatch");
        demand(!ch_end(v,5)&&isfinite(v[0])&&isfinite(v[1])&&v[4]==262144&&v[3]==double(ch_params()),"update");
        ++st[0];st[4]=st[1];st[1]=ch_clock(i<11?0:(i-10)*1000000ULL);
        st[2]+=262144;st[3]+=phase==0;
        if(i>=16)time+=chrono::duration<double>(Tick::now()-begin).count();
        if(!r)cout.precision(12);
        if(!r)cout<<"tick "<<i<<" "<<v[0]<<" "<<v[1]<<endl;
        if(i==15)demand(!ch_checkpoint(0,st,5),"save");
    }
    demand(!ch_checkpoint(1,st,5),"final");
    if(!r)cout<<"world="<<world<<" resume="<<restart<<" P="<<ch_params()<<" positions/s="<<16*262144/time<<" memory_GB="<<v[2]<<" last_loss="<<v[0]<<endl;
    demand(!ch_close(),"close");
}
static void compare(const char* one,const char* other,uint64_t count){
    ifstream a(one,ios::binary),b(other,ios::binary);
    demand(count>0&&count<200000000&&fs::file_size(one)==fs::file_size(other)&&fs::file_size(one)>=4*count,"extent");
    for(auto f:{&a,&b})f->seekg(-streamoff(4*count),ios::end);
    float x[8192],y[8192];
    double base=0,sum=0,mx=0;
    for(size_t j=0;j<count;j+=8192){
        int n=int(min<size_t>(count-j,8192));
        demand(a.read((char*)x,4*n)&&b.read((char*)y,4*n),"vector read");
        for(int k=0;k<n;k++){
            double delta=double(x[k])-y[k];
            base+=double(x[k])*x[k];sum+=delta*delta;mx=max(mx,abs(delta));
        }
    }
    demand(base>0&&isfinite(sum),"invalid model");
    cout<<"relative_L2="<<sqrt(sum/base)<<" max_abs="<<mx<<endl;
}
int main(int argc,char** argv){
    try{
        if(argc==2&&string(argv[1])=="fixture")fixture();
        else if(argc==2&&string(argv[1])=="start")run(false);
        else if(argc==2&&string(argv[1])=="resume")run(true);
        else if(argc==5&&string(argv[1])=="compare")compare(argv[2],argv[3],stoull(argv[4]));
        else return 2;
    }catch(const exception& e){cerr<<e.what()<<endl;return 1;}
    return 0;
}
