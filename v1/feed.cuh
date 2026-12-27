#pragma once
// Use the same immutable PCG64 stream, masks and bag packing as the
// rebaseline. V1 also needs every supervised prefix in its candidate set.
#include "../native/data.cu"
#include "objective.cuh"
#include "masks.h"
namespace first {
struct Feed {
    ::Data d;
    vector<int> prefix;
    vector<I64> bounds,index,offset;
    int* candidates=nullptr;
    void open(Context& c,const string& dir,const int* prefixes,const string& omissions){
        prefix.assign(prefixes,prefixes+V);
        for(int v:prefix)require(v==-1||(v>=16&&v<V),"invalid prefix id");
        upload(c.prefix,prefix.data(),V,c.s);
        candidates=c.permanent.get<int>(V);
        d.open(dir.c_str(),0,1,16);
        int loaded=0;
        for(int phase=0;phase<4;phase++)for(int i=0;i<Sources;i++){
            auto& mapping=d.file[phase][i];if(!mapping.ptr)continue;
            apply_exclusions(omissions+"/"+Name[i]+"/"+Phase[phase]+".bin",mapping.ptr,mapping.bytes,(phase?1:8)*2049);
            loaded++;
        }
        require(loaded==72,"incomplete V1 input set");
        require(d.rng.bag==8&&d.count==8,"V1 needs eight 16-row microbatches");
        bounds.reserve(Width+1);offset.reserve(Width+1);index.reserve(2*Width);
    }
    void begin(int step,int phase,int window){d.begin(step,phase,window,0);}
    void next(Context& c,Task& task,int count){
        c.slots.at=c.tmp.at=0;
        c.sub=d.used;c.width=d.stride;c.n=Width;
        c.train=true;
        int m=d.next(c.x,c.y,c.pos,c.cu,nullptr,c.s);
        auto& b=d.slots[c.sub];
        require(m>=1&&m<=Width,"invalid stream packet");
        bounds.clear();index.clear();offset.clear();offset.push_back(0);
        bounds.push_back(0);int longest=0;
        for(int j=0;j<m&&b.cu[j]!=Width;j++){
            int k=b.cu[j+1]-b.cu[j];
            require(k>0&&k<=2048,"invalid sequence length");
            longest=std::max(longest,k);
            for(int i=0;i<divup(k,64);i++){index.push_back(j);index.push_back(i);}
            offset.push_back(index.size()/2);
            bounds.push_back(b.cu[j+1]);
        }
        require(bounds.back()==Width,"incomplete packed batch");
        c.docs=int(bounds.size())-1;c.chunks=int(index.size()/2);c.seq=bucket(longest);
        upload(c.limits,bounds.data(),bounds.size(),c.s);
        upload(c.offset,offset.data(),offset.size(),c.s);upload(c.index,index.data(),index.size(),c.s);
        if(count>0){
            const Labels old=b.labels;
            for(int k=0;k<V/64;k++)for(uint64_t u=old.bits[k];u;u&=u-1){
                int id=prefix[k*64+__builtin_ctzll(u)];if(id>=0)b.labels.add(id);
            }
            task.size=d.candidates(candidates,count,c.s);
            task.candidates=task.size<V?candidates:nullptr;
        }else{task.candidates=nullptr;task.size=V;}
    }
};
} // namespace first
