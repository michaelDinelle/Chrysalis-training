// A live window uses the entire frozen pack. The authoritative evaluator
// supplies its initial values and every checkpoint, unchanged. A refresh
// replaces intact questions only. It never interpolates or reads a label
// into model inputs.
#include "eval.h"
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <array>
#include <algorithm>
#include <stdexcept>
extern "C" int ch_measure(const uint16_t*,int,const int*,int,const int*,const uint16_t*,int,int,float*);
namespace {
void require(bool b){if(!b)throw std::runtime_error("invalid metric packet");}
struct Packet {
    std::vector<uint16_t> x,y;
    std::vector<int> cu,rows;
    std::vector<unsigned> spans;
};
struct Unit {int group;std::vector<Packet> packets;double total=0;};
struct Group {
    unsigned kind,count,bytes;double chance,total=0;
    unsigned pending=0,hit=0,best=0,option=0,items=0;
    float minimum=0;
    // Same FP32 answer means and first-minimum tie rule as CVE3.
    double grade(const Packet& p,const float* scores){
        int at=0;
        double value=0;
        for(size_t k=0;k<p.spans.size();k+=3){
            unsigned n=p.spans[k];
            if(!pending){pending=p.spans[k+1];hit=p.spans[k+2];option=0;}
            require(pending&&hit==p.spans[k+2]&&at+n<=p.rows.size());
            double sum=0;
            for(unsigned j=0;j<n;j++){
                float v=scores[at++];require(std::isfinite(v));sum+=v;
            }
            if(kind==1){
                float loss=n?float(sum/n):NAN;
                if(!option||loss<minimum){minimum=loss;best=option;}
            }else if(kind==2)value+=(sum==n);
            else {require(kind==3&&n);value+=double(float(sum/n))*n;}
            ++option;
            if(!--pending){if(kind==1)value+=(best==hit);++items;}
        }
        require(at==int(p.rows.size()));
        return value;
    }
};
struct Window {
    Group group[26]{};
    std::vector<Unit> units[26];
    int current=-1,left=0;
    std::vector<std::array<unsigned,2>> order;
    size_t cursor=0;
    unsigned bpb=0,at[4]{};
    void packet(const uint16_t* x,int n,const int* cu,int k,const int* rows,const uint16_t* y,int nt,const float* scores){
        // CVE3 supplies the packet arrays as adjacent mapped slices. Copy
        // their descriptors here before the protected reader unmaps them.
        const unsigned char* h=reinterpret_cast<const unsigned char*>(x)-16;
        if(left==0){
            ++current;
            uint32_t header[6];std::memcpy(header,h-24,24);
            left=header[2];require(current<46&&left>0);
            if(current>=20){
                auto& g=group[current-20];
                g.kind=header[0];g.count=header[1];g.bytes=header[3];
                std::memcpy(&g.chance,header+4,8);
            }
        }
        --left;if(current<20)return;
        auto& g=group[current-20];auto& list=units[current-20];
        if(!g.pending)list.push_back(Unit{current-20,{}});
        uint32_t spans;std::memcpy(&spans,h+12,4);require(spans<=16384);
        auto* parts=reinterpret_cast<const unsigned*>(rows+nt);
        auto& u=list.back();
        u.packets.push_back({{x,x+n},{y,y+nt},{cu,cu+k+1},{rows,rows+nt},{parts,parts+3*spans}});
        double tally=g.grade(u.packets.back(),scores);
        u.total+=tally;g.total+=tally;
        if(!left)require(!g.pending&&g.items==g.count);
    }
    void read(double* out)const{
        double core=0;
        for(int i=0;i<22;i++){
            auto& g=group[i];
            core+=(double(float(g.total)/float(g.count))-g.chance)/(1-g.chance);
        }
        out[1]=core/22;
        for(int i=22;i<26;i++)out[i-20]=group[i].total/std::log(2.0)/group[i].bytes;
    }
    void prepare(const double* reference){
        require(current==45&&left==0);
        double out[6]{};read(out);
        for(int i=1;i<6;i++)require(std::abs(out[i]-reference[i])<1.e-10);
        // Interleave whole units across tasks. A question split between
        // GPU packets stays together on one weight snapshot.
        for(unsigned i=0;i<22;i++)for(unsigned j=0;j<units[i].size();j++)order.push_back({i,j});
        std::stable_sort(order.begin(),order.end(),[&](auto a,auto b){
            return (2*a[1]+1)*units[b[0]].size()<(2*b[1]+1)*units[a[0]].size();
        });
    }
    int update(int channel,double* out){
        require(!order.empty());
        unsigned i,j;
        if(!channel){auto ix=order[cursor++%order.size()];i=ix[0];j=ix[1];}
        else {i=22+(bpb++%4);j=at[i-22]++%units[i].size();}
        auto& u=units[i][j];auto& g=group[i];double sum=0;
        g.items=0;g.pending=0;
        for(auto& p:u.packets){
            float scores[16384];
            int status=ch_measure(p.x.data(),p.x.size(),p.cu.data(),p.cu.size()-1,p.rows.data(),
                p.y.data(),p.rows.size(),g.kind==2,scores);
            if(status)return -1;
            sum+=g.grade(p,scores);
        }
        require(!g.pending&&g.items>0);
        g.total+=sum-u.total;u.total=sum;
        read(out);
        return i<22?10:int(i)-11;
    }
};
thread_local Window live;
// A checkpoint already measured the holdout for per-source reporting.
// The cached scores live only within this pass on the same pinned model.
// Compare every CVE3 byte (including targets and spans) before reusing them.
struct Pass {
    Window next;
    const unsigned char* prefix=nullptr;
    const float* loss=nullptr;
    size_t bytes=0,remaining=0;
    void reuse(const uint16_t* x,const int* rows,int t,float* out){
        const auto* start=reinterpret_cast<const unsigned char*>(x)-16;
        uint32_t spans;std::memcpy(&spans,start+12,4);
        require(spans>0&&spans<=16384);
        if(!next.left)start-=24;
        auto end=reinterpret_cast<const unsigned char*>(rows+t+spans*3);
        size_t size=end-start;
        require(size<=bytes&&size_t(t)<=remaining&&!std::memcmp(prefix,start,size));
        std::copy_n(loss,t,out);
        prefix+=size;bytes-=size;loss+=t;remaining-=t;
    }
};
int score(void* ctx,const uint16_t* x,int n,const int* cu,int k,const int* rows,
          const uint16_t* y,int t,bool exact,float* out) try {
    auto& pass=*static_cast<Pass*>(ctx);
    auto& next=pass.next;
    const int group=next.current+(!next.left);
    if(pass.prefix&&group<20){
        require(!exact);
        pass.reuse(x,rows,t,out);
    }else{
        require(!pass.bytes&&!pass.remaining);
        int rc=ch_measure(x,n,cu,k,rows,y,t,exact,out);
        if(rc)return rc;
    }
    next.packet(x,n,cu,k,rows,y,t,out);
    return 0;
}catch(...){
    // Keep failures inside the callback so run_eval can unmap the pack.
    return -1;
}
}
extern "C" int ch_suite(const unsigned char* prefix,int bytes,const float* loss,int count,double out[6]){
    try{
        const char* path=std::getenv("CH_EVAL");if(!path)return -1;
        Pass pass;
        require(bytes>=0&&count>=0&&(bytes==0)==(count==0));
        if(bytes){
            require(prefix&&loss);
            pass.prefix=prefix;pass.loss=loss;pass.bytes=bytes;pass.remaining=count;
        }
        int rc=run_eval(path,score,&pass,out);if(rc)return rc;
        require(!pass.bytes&&!pass.remaining);
        auto& next=pass.next;
        next.prepare(out);
        next.cursor=live.cursor;next.bpb=live.bpb;
        for(int i=0;i<4;i++)next.at[i]=live.at[i];
        live=std::move(next);return 0;
    }catch(...){return -1;}
}
extern "C" int ch_refresh(int channel,double out[6]){
    try{return live.update(channel,out);}catch(...){return -1;}
}
