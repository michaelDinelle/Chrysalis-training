#pragma once
// This is the production reader used both by the host-only rehearsal and
// by the CUDA trainer. Stream, Sampler and Batch::fill are the original
// protected reader. A reserve is a continuation of its own source only.
#include "../native/data.cu"
#include "masks.h"
#include <fstream>
#include <filesystem>
#include <limits>
#include <sstream>
namespace first {
struct PlannedBatch { uint64_t labels,phase; };
inline std::string key(int ph,int src) {
    return std::string(Name[src])+"/"+Phase[ph]+".bin";
}
inline void screened(::Stream& d,const std::string& dir,const std::string& omissions,const std::string& stock){
    int loaded=0;
    for(int ph=0;ph<4;ph++)for(int i=0;i<Sources;i++){
        auto& m=d.file[ph][i];if(!m.ptr)continue;
        std::string name=key(ph,i);
        const int w=ph?1:8;
        const size_t base=m.bytes;
        auto ext=stock+"/extra/"+name;
        if(!stock.empty()&&std::filesystem::exists(ext)){
            Mapping tail;tail.map(ext,w);
            apply_exclusions(stock+"/omissions/"+name,tail.ptr,tail.bytes,(T+1)*w);
            // Reserve one contiguous virtual range. Only the extra rows and
            // the shared file's final partial page need private memory.
            size_t total=m.bytes+tail.bytes;
            auto* joined=(char*)mmap(nullptr,total,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
            check(joined!=MAP_FAILED,"cannot reserve extension address space");
            int fd=open((dir+"/"+name).c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
            if(fd<0){munmap(joined,total);throw std::runtime_error("source unavailable");}
            auto* first=mmap(joined,m.bytes,PROT_READ|PROT_WRITE,MAP_FIXED|MAP_PRIVATE,fd,0);
            close(fd);
            if(first!=joined){munmap(joined,total);throw std::runtime_error("source mapping failed");}
            memcpy(joined+m.bytes,tail.ptr,tail.bytes);
            if(mprotect(joined,total,PROT_READ)){munmap(joined,total);throw std::runtime_error("unable to protect stream");}
            munmap((void*)m.ptr,m.bytes);m.ptr=(const uint16_t*)joined;m.bytes=total;
        }
        apply_exclusions(omissions+"/"+name,m.ptr,base,(T+1)*w);
        loaded++;
    }
    check(loaded==72,"incomplete V1 input set");
}
inline uint64_t cap_batch(Batch& b,int rows,int width,uint64_t& remaining){
    const int n=rows*T;
    auto* masks=(uint8_t*)(b.host+(T+1)*rows*width+n);
    uint64_t start=remaining;
    for(int j=0;j<n;j++){
        auto& mask=masks[j];
        if(!remaining){mask=0;continue;}
        if(mask==0)continue;
        const auto* p=b.host+(j+j/T+1)*width;
        for(int i=0;i<width;i++){
            if(!remaining){mask&=(1u<<i)-1;break;}
            if((mask&(1u<<i))&&p[i]>=16)remaining--;
        }
    }
    return start-remaining;
}
inline std::vector<PlannedBatch> read_batches(const std::string& file,uint64_t expected){
    std::ifstream f(file,std::ios::binary|std::ios::ate);
    auto bytes=f.tellg();
    check(f&&bytes>0&&bytes<64*1024*1024&&bytes%sizeof(PlannedBatch)==0,"missing or truncated sampler rehearsal");
    std::vector<PlannedBatch> v(size_t(bytes)/sizeof(PlannedBatch));
    f.seekg(0);
    check(bool(f.read((char*)v.data(),bytes)),"short sampler rehearsal");
    uint64_t used=0,prev=0;
    for(auto x:v){
        check(x.phase>=prev && x.phase<=prev+1 && x.phase<4&&x.labels&&x.labels<=Global*T*(x.phase?1:8),"invalid rehearsal row");
        check(used<expected,"excess rehearsal rows");
        used+=x.labels;prev=x.phase;
    }
    check(used==expected&&prev==3&&v[0].phase==0,"wrong production target");
    return v;
}
}

// CPU-only path. It allocates neither a CUDA context nor model weights.
// Live updates consume the same Stream::prepare and Batch::fill methods.
namespace first {
struct CheckedBatch : Batch {
    std::vector<uint16_t> words;
    std::vector<int> offsets;
    CheckedBatch():words(Micro*((T+1)*8+T*2)),offsets(Micro*T+1) {
        host=words.data();cu=offsets.data();
    }
    ~CheckedBatch(){host=nullptr;cu=nullptr;}
};
struct Rehearsal {
    ::Stream d; CheckedBatch b;
    std::string folder;
    std::vector<PlannedBatch> rows;
    uint64_t total=0, seen=0, slots=0,positions=0;
    uint64_t targets[4]{};
    // Size *additional* packs using the observed one-hour V1 geometry.
    // Exact approval still requires a complete second traversal with masks.
    static void reserve(const std::string& root,uint64_t rowsByPhase[4]){
        ::Stream original;
        original.init((root+"/data/v4").c_str(),0,1,Micro,8);
        screened(original,root+"/data/v4",root+"/.cache/post/omissions","");
        Sampler rng;
        const auto file=root+"/.cache/production/required";
        std::ofstream request(file+".pending");
        for(int ph=0;ph<4;++ph){
            int w=ph==0?8:1,len=w*(T+1);
            for(uint64_t j=0;j<rowsByPhase[ph]*Global;j++)++rng.cursor[ph][rng.source(ph)];
            for(int i=0;i<Sources;i++){
                auto& f=original.file[ph][i];if(!f.ptr)continue;
                uint64_t actual=f.bytes/(2*len),demand=rng.cursor[ph][i],count=0;
                for(size_t off=0;off<f.bytes/2;off+=len){
                    auto* p=f.ptr+off;bool meta=false;
                    for(int j=0;j<len;j+=w){
                        bool bos=false;
                        for(int b=0;b<w;b++){
                            int x=p[j+b];bos|=x==0;meta|=x==3;
                            if(j>0&&x>=16&&!meta&&(w==1||!bos))++count;
                            if(x==4)meta=false;
                        }
                    }
                }
                uint64_t wanted=demand+(ph==0?32:std::max<uint64_t>(150,ph==3?demand/22:demand/80));
                auto more=(wanted>actual?wanted-actual:0)*T*w;
                request<<Name[i]<<" "<<ph<<" "<<actual<<" "<<demand<<" "<<count<<" "<<more<<"\n";
            }
        }
        request.close();check(bool(request),"unable to stage reserve requirements");
        if(std::filesystem::exists(file)){
            std::ifstream a(file),b(file+".pending");
            check(std::string(std::istreambuf_iterator<char>(a),{})==std::string(std::istreambuf_iterator<char>(b),{}),
                  "changed source geometry: rebuild reserve in a fresh staging area");
            std::filesystem::remove(file+".pending");
        }else std::filesystem::rename(file+".pending",file);
    }
    void open(const std::string& root,uint64_t n){
        folder=root+"/.cache/production";total=n;
        check(n>0,"empty budget");
        d.init((root+"/data/v4").c_str(),0,1,Micro,8);
        screened(d,root+"/data/v4",root+"/.cache/post/omissions",folder);
    }
    void step(int t,int phase,int window,uint64_t* out) {
        check(phase>=0&&phase<=3&&t>=0&&size_t(t)==rows.size()&&seen<total,"invalid dry cursor");
        d.prepare(t,phase,window);
        const int w=d.stride;
        uint64_t left=total-seen;
        for(int j=0;j<Global;j+=Micro){
            if(w==8)b.fill<8>(d.desc+j,Micro);else b.fill<1>(d.desc+j,Micro);
            check(b.nseq>0 && b.nseq<=Micro*T && b.cu[b.nseq]==Micro*T,"invalid document boundaries");
            cap_batch(b,Micro,w,left);
        }
        auto labels=total-left-seen;
        check(labels>0,"empty training update");
        rows.push_back({labels,uint64_t(phase)});
        seen+=labels;targets[phase]+=labels;positions+=Global*T;slots+=Global*T*w;
        out[0]=labels;out[1]=seen;out[2]=slots;out[3]=positions;
    }
    void finish() {
        check(total==seen&&!rows.empty()&&rows.back().phase==3,"incomplete budget");
        d.validate(d.rng);
        std::ostringstream log;
        log<<"phase\tsource\tused_rows\tavailable_rows\tunused_rows\n";
        int files=0;
        for(int p=0;p<4;p++) {
            check(targets[p]>0,"missing phase");
            for(int i=0;i<Sources;i++) {
                auto cap=d.file[p][i].bytes/(2u*(T+1)*(p?1:8));
                auto used=d.rng.cursor[p][i];
                if(!cap){check(!used,"unavailable source selected");continue;}
                check(used>0&&used<=cap,"unsatisfied demand");
                log<<Phase[p]<<"\t"<<Name[i]<<"\t"<<used<<"\t"<<cap<<"\t"<<(cap-used)<<"\n";++files;
            }
        }
        check(files==72,"incomplete supply");
        std::ofstream stats(folder+"/supply.pending");stats<<log.str();stats.close();check(bool(stats),"supply report");
        auto target=folder+"/batches";
        std::ofstream f(target+".pending",std::ios::binary);
        f.write((const char*)rows.data(),rows.size()*sizeof(PlannedBatch));f.close();
        check(bool(f),"dry-run output");
        auto tmp=read_batches(target+".pending",total);
        check(tmp.size()==rows.size()&&!memcmp(tmp.data(),rows.data(),tmp.size()*sizeof(PlannedBatch)),"bad dry-run evidence");
        std::filesystem::rename(folder+"/supply.pending",folder+"/supply");
        std::filesystem::rename(target+".pending",target);
    }
};
} // namespace first
