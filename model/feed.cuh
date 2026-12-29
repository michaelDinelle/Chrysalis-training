#pragma once
// Use the same immutable PCG64 stream, masks and bag packing as the
// rebaseline. V1 also needs every supervised prefix in its candidate set.
#include "stream.cuh"
#include "objective.cuh"
#include "masks.h"
namespace first {
struct Feed {
    ::Data d;
    std::vector<PlannedBatch> plan;
    uint64_t remaining=0;
    bool capped=false;
    vector<int> prefix;
    vector<I64> bounds,index,offset;
    int* candidates=nullptr;
    void open(Context& c,const string& dir,const int* prefixes,const string& omissions){
        prefix.assign(prefixes,prefixes+V);
        for(int v:prefix)require(v==-1||(v>=16&&v<V),"invalid prefix id");
        upload(c.prefix,prefix.data(),V,c.s);
        candidates=c.permanent.get<int>(V);
        d.open(dir.c_str(),0,1,16);
        const auto stock=getenv1("CH_STOCK");
        screened(d,dir,omissions,stock);
        if(!stock.empty()){
            remaining=std::stoull(getenv1("CH_TARGETS"));
            plan=read_batches(stock+"/batches",remaining);
        }
        require(d.rng.bag==8&&d.count==8,"V1 needs eight 16-row microbatches");
        bounds.reserve(Width+1);offset.reserve(Width+1);index.reserve(2*Width);
    }
    void begin(int step,int phase,int window){
        if(!plan.empty()){
            require(size_t(step)<plan.size() && plan[step].phase==unsigned(phase),"phase differs from dry run");
            capped=size_t(step+1)==plan.size();
            if(capped)require(phase==3&&remaining==plan[step].labels,"unverified terminal batch");
        }
        d.begin(step,phase,window,0);
    }
    void account(int step,uint64_t actual){
        if(plan.empty())return;
        require(plan.at(step).labels==actual,"actual targets differ from dry run");
        if(capped)require(!remaining,"incomplete terminal mask");
        else {require(actual<remaining,"unexpected target crossing");remaining-=actual;}
    }
    void resume(int step,uint64_t seen){
        if(plan.empty())return;
        uint64_t n=0;
        for(int i=0;i<step;i++)n+=plan.at(i).labels;
        require(n==seen&&n<=remaining,"restored targets differ from dry run");
        remaining-=n;
    }
    void next(Context& c,Task& task,int count){
        c.slots.at=c.tmp.at=0;
        c.sub=d.used;c.width=d.stride;c.n=Width;
        c.train=true;
        if(capped){
            require(!count&&c.width==1,"terminal update must use the ungrouped full vocabulary");
            std::unique_lock<std::mutex> lock(d.mutex);
            d.ready.wait(lock,[this]{return d.produced>d.used;});
            cap_batch(d.slots[d.used],d.rows,d.stride,remaining);
        }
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
