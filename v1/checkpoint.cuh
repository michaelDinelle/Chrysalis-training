#pragma once
#include "optimizer.cuh"
#include <iomanip>
#include <sstream>
#include <unistd.h>

namespace first {
using Counters=std::array<uint64_t,5>;
template<class T> __global__ void moving(const T* w,float* accum,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)accum[i]+=float(w[i]);
}
template<class T> __global__ void finalize(T* w,const float* acc,int n,int count){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)w[i]=T(float(w[i])*.5f+acc[i]*(.5f/count));
}
struct Average {
    float* sum=nullptr;
    int count=0;
    void allocate(Network& c){
        sum=c.p.store.get<float>(c.p.size);
        clear(sum,c.p.size,c.s);
    }
    void take(Network& c,bool end){
        require(sum&&count<8,"V1 weight average is complete");
        ++count;
        size_t off=0;
        for(auto* a:c.p.ordered){
            if(a->rule==Fixed)continue;
            if(a->narrow)moving<<<divup(a->n),256,0,c.s>>>(a->b,sum+off,a->n);
            else moving<<<divup(a->n),256,0,c.s>>>(a->w,sum+off,a->n);
            if(end){
                if(a->narrow)finalize<<<divup(a->n),256,0,c.s>>>(a->b,sum+off,a->n,count);
                else finalize<<<divup(a->n),256,0,c.s>>>(a->w,sum+off,a->n,count);
            }
            off+=a->n;
        }
        require(off==c.p.size,"incomplete weight average");
        if(end)c.p.sync(c.s);
    }
};
inline string tensor_header(const Params& bank){
    std::ostringstream out;out<<"{";
    size_t at=0;
    for(auto& [k,a]:bank.entries){
        if(at)out<<',';
        out<<'"'<<k<<"\":{\"dtype\":\""<<(a.narrow?"BF16":a.index?"I64":"F32")<<"\",\"shape\":[";
        for(size_t j=0;j<a.shape.size();++j)out<<(j?",":"")<<a.shape[j];
        out<<"],\"data_offsets\":["<<at<<","<<(at+a.bytes())<<"]}";
        at+=a.bytes();
    }
    out<<"}";string text=out.str();text.resize(pad(text.size(),8),' ');return text;
}
inline void write_weights(Network& c,const fs::path& dir,Counters meta){
    string header=tensor_header(c.p);
    uint64_t len=header.size();
    vector<char> buff(16<<20);
    std::ofstream f;
    f.exceptions(std::ios::badbit|std::ios::failbit);
    f.open(dir/"model.safetensors",std::ios::binary);
    f.write((const char*)&len,8);f.write(header.data(),len);
    for(auto& entry:c.p.entries){
        auto& a=entry.second;
        for(size_t off=0;off<a.bytes();off+=buff.size()){
            size_t n=std::min(a.bytes()-off,buff.size());
            CUDA1(cudaMemcpyAsync(buff.data(),(char*)a.data()+off,n,cudaMemcpyDeviceToHost,c.s));
            CUDA1(cudaStreamSynchronize(c.s));
            f.write(buff.data(),n);
        }
    }
    f.close();
    std::ofstream description;
    description.exceptions(std::ios::failbit|std::ios::badbit);
    description.open(dir/"meta.json");
    description<<"{\"step\":"<<meta[0]<<",\"tokens_seen\":"<<meta[2]<<",\"config\":{\"d\":256,\"layers\":8,\"d_ff\":640},"
               <<"\"train_ns\":"<<meta[1]<<",\"targets\":"<<meta[3]<<",\"bag_updates\":"<<meta[4]<<"}\n";
    description.close();
}
inline Counters load_counters(const string& dir){
    auto text=read<char>(dir+"/meta.json");text.push_back(0);
    std::unique_ptr<json_object,decltype(&json_object_put)> doc(json_tokener_parse(text.data()),json_object_put);
    require(bool(doc),"malformed checkpoint metadata");
    auto* cfg=json_object_object_get(doc.get(),"config");require(cfg,"missing model configuration");
    auto val=[](json_object* obj,const char* k)->uint64_t{
        auto* v=json_object_object_get(obj,k);if(!v)return 0;
        int64_t n=json_object_get_int64(v);require(n>=0,"bad checkpoint counters");return uint64_t(n);
    };
    require(val(cfg,"layers")==8&&val(cfg,"d")==D&&val(cfg,"d_ff")==640,"wrong checkpoint geometry");
    Counters meta{val(doc.get(),"step"),val(doc.get(),"train_ns"),val(doc.get(),"tokens_seen"),
                  val(doc.get(),"targets"),val(doc.get(),"bag_updates")};
    require(meta[0]>0&&meta[2]>0,"empty V1 checkpoint");
    return meta;
}
inline Counters load_weights(Network& c,const string& dir){
    auto meta=load_counters(dir);
    c.p.load(dir+"/model.safetensors",c.s);c.p.sync(c.s);CUDA1(cudaStreamSynchronize(c.s));
    return meta;
}
// A recovery point retains full-precision weights, the two optimizer
// clocks, all moments, the sampler cursor and the partial terminal average.
// Reconstructible BF16 projections and zeroed gradients are not persisted.
template<bool Save> void moments(Network& c,Average& average,const fs::path& directory){
    std::fstream f;
    f.exceptions(std::ios::badbit|std::ios::failbit);
    f.open(directory/"optimizer",std::ios::binary|(Save?std::ios::out:std::ios::in));
    vector<char> temp(16<<20);
    auto transfer=[&](void* gpu,size_t bytes){
        for(size_t off=0;off<bytes;off+=temp.size()){
            size_t take=std::min(bytes-off,temp.size());
            if constexpr(!Save)f.read(temp.data(),take);
            if constexpr(Save)CUDA1(cudaMemcpyAsync(temp.data(),(char*)gpu+off,take,cudaMemcpyDeviceToHost,c.s));
            else CUDA1(cudaMemcpyAsync((char*)gpu+off,temp.data(),take,cudaMemcpyHostToDevice,c.s));
            CUDA1(cudaStreamSynchronize(c.s));
            if constexpr(Save)f.write(temp.data(),take);
        }
    };
    uint64_t stamp=0x43485231524D0001ULL;
    auto word=[&](auto& v){
        if constexpr(Save)f.write((char*)&v,sizeof(v));else f.read((char*)&v,sizeof(v));
    };
    word(stamp);word(average.count);
    require(stamp==0x43485231524D0001ULL&&average.count>=0&&average.count<=8,"unknown V1 recovery point");
    if(average.count&&average.count<8)transfer(average.sum,c.p.size*4);
    for(auto* a:c.p.ordered){
        if(a->rule==Fixed)continue;
        if(a->mb){transfer(a->mb,2*a->n);transfer(a->vb,2*a->n);}
        else if(a->m){transfer(a->m,4*a->n);transfer(a->v,4*a->n);}
        else transfer(a->v,4*(a->n/a->c));
    }
    if constexpr(!Save)require(f.peek()==EOF,"trailing optimizer bytes");
    f.close();
}
} // namespace first
