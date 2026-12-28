// Fixed-token latency and consistency check. No sampling, Internet, or tasks.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace std;
using Clock=chrono::steady_clock;
static double since(Clock::time_point start){
    return chrono::duration<double,milli>(Clock::now()-start).count();
}
static void require(bool ok,const char* message){if(!ok)throw runtime_error(message);}
template<class T> T symbol(void* handle,const char* name){
    auto fn=reinterpret_cast<T>(dlsym(handle,name));require(fn,name);return fn;
}
static double quantile(vector<double> x,double p){
    sort(x.begin(),x.end());return x.at(size_t(ceil(x.size()*p))-1);
}
int main(int argc,char** argv){
    if(argc!=3)return 2;
    try{
        void* so=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
        if(!so)throw runtime_error(dlerror());
        auto init=symbol<int(*)(int)>(so,"ch_init");
        auto load=symbol<int(*)(uint64_t*,size_t)>(so,"ch_restore");
        auto predict=symbol<int(*)(const int*,int,float*)>(so,"ch_logits");
        auto close_model=symbol<int(*)()>(so,"ch_close");
        vector<int> ids(2048);
        for(int i=1;i<2048;++i)ids[i]=16+(i*5653+7)%65000;
        vector<float> row(65536);
        vector<double> pre,decode;
        vector<vector<float>> reference;
        string root=argv[2];
        setenv("CH_RESUME",argv[2],1);setenv("CH_OUT",argv[2],1);
        auto forward=[&](const int* x,int n){
            auto t=Clock::now();
            require(!predict(x,n,row.data()),"predict");return since(t);
        };
        size_t total=0,free=0,peak=0;
        double error=0,variation=0;
        int same=0;
        uint64_t state[5]{};
        for(int cache=0;cache<2;cache++){
            setenv("CH_KV",cache?"1":"0",1);
            require(!init(2)&&!load(state,5)&&state[0]>0,"read-only restore");
            for(int i=0;i<33;i++){
                forward(ids.data(),512+i);
                double mass=0,l1=0;
                for(int j=0;j<65536;j++){
                    require(isfinite(row[j]),"invalid probability");
                    double p=exp(double(row[j]));mass+=p;
                    if(cache)l1+=abs(p-exp(double(reference[i][j])));
                }
                require(abs(mass-1)<1e-3,"normalization");
                if(!cache)reference.push_back(row);
                else{
                    same+=max_element(row.begin(),row.end())-row.begin()==max_element(reference[i].begin(),reference[i].end())-reference[i].begin();
                    variation=max(variation,l1/2);
                }
            }
            if(cache){
                for(int round=0;round<=5;round++){
                    auto latency=forward(ids.data(),2048);
                    if(round)pre.push_back(latency);
                    forward(ids.data(),512);
                    for(int i=1;i<=64;i++){
                        auto dt=forward(ids.data(),512+i);if(round)decode.push_back(dt);
                    }
                }
                require(cudaMemGetInfo(&free,&total)==cudaSuccess,"memory");
                peak=total-free;
                forward(ids.data(),512);
                for(int j=0;j<65536;j++)error=max(error,double(abs(row[j]-reference[0][j])));
                require(error<1e-5,"prefix rewind");
            }
            require(!close_model(),"close");
        }
        cout<<"step="<<state[0]<<" prefill2048_ms="<<quantile(pre,.5)
            <<" decode_ms="<<quantile(decode,.5)<<" p95_ms="<<quantile(decode,.95)
            <<" device_bytes="<<peak<<" top1="<<same<<"/33 max_TV="<<variation<<" rewind="<<error<<endl;
        dlclose(so);
    }catch(const exception& e){cerr<<e.what()<<endl;return 1;}
}
