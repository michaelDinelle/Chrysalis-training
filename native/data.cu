#include "data.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {
constexpr int T=2048, Global=128, V=65536, Sources=20, Micro=16;
constexpr char const *Phase[]={"bag","tok","decay_meta","decay"};

// Numeric source IDs are also the order for the normal and decay phases.
// In the bag phase math, code and reasoning follow finepdfs directly.
constexpr char const *Name[]={"climbmix","dclm","finephrase_faq","finephrase_tutorial",
   "finephrase_table","finephrase_math","ufw_qa","finepdfs","math","tpt","code_py",
   "code","reason_web","reason_omi2","reason_stem","reason_nmath","reason_ncode",
   "nemo_mc","nemo_gen","nemo_fact"};
constexpr int Mix[][Sources]={
   {200,160,40,40,50,50,70,70,120,0,0,150,15,15,8,6,6},
   {200,160,40,40,50,50,70,70,80,40,80,70,15,15,8,6,6},
   {100,100,30,30,30,40,50,100,100,60,100,80,30,30,20,20,20,20,20,20}
};
void check(bool ok, const char *msg) { if(!ok) throw std::runtime_error(msg); }
void gpu(cudaError_t r) { check(r==cudaSuccess, cudaGetErrorString(r)); }
int ceilpow2(int n) { int b=1; while(b<n) b*=2; return b; }

// NumPy default_rng(0) PCG64 state after seed expansion. Advance before XSL-RR.
// random() takes the high 53 bits of each 64-bit word.
struct Sampler {
    uint64_t lo=0x09585eb7a69561e3ULL, hi=0x1aa1b5345996452dULL;
    uint64_t cursor[4][Sources]{};
    uint32_t step=0, bag=8;
    uint32_t updates[4]{};
    uint64_t take(int phase,int source,size_t rows) {
        auto& next=cursor[phase][source];
        if(next>=rows)throw std::runtime_error("training input exhausted: "+
            std::string(Name[source])+"/"+Phase[phase]+" at row "+std::to_string(next)+
            " of "+std::to_string(rows)+"; cannot replay");
        return next++;
    }
    uint64_t next() {
        using U=unsigned __int128;
        constexpr U mult=(U(0x2360ed051fc65da4ULL)<<64)|0x4385df649fccf645ULL;
        constexpr U inc=(U(0x418ddadb3af71a82ULL)<<64)|0x588133bc447873a9ULL;
        U value=((U(hi)<<64)|lo)*mult+inc;
        lo=uint64_t(value); hi=uint64_t(value>>64);
        unsigned r=hi>>58;
        return ((lo^hi)>>r)|((lo^hi)<<((-r)&63));
    }
    int source(int ph) {
        const int *w=Mix[std::min(ph,2)];
        int total=0; for(int n=0;n<Sources;++n) total+=w[n];
        double u=double(next()>>11)*0x1p-53*total;
        int top=0;
        // The decay mixture draws code_py, code, then tpt (unlike the token phase).
        constexpr int order[]={0,1,2,3,4,5,6,7,8,10,11,9,12,13,14,15,16,17,18,19};
        for(int j=0;j<Sources;++j) {
            int n=ph>=2?order[j]:j;
            if(u<(top+=w[n]))return n;
        }
        throw std::runtime_error("invalid training mix");
    }
};
struct Mapping {
    const uint16_t *ptr=nullptr; size_t bytes=0;
    // The virtual mapping spans a stream. Page in a small sequential window
    // per active source. Lookahead is advisory and never advances a cursor.
    size_t ahead=0;
    void prefetch(size_t at) {
        constexpr size_t block=2u<<20;
        if(ahead>at+block || ahead>=bytes)return;
        const size_t start=at/block*block;
        ahead=std::min(bytes,start+2*block);
        madvise((void*)(ptr+start/2),ahead-start,MADV_WILLNEED);
    }
    void map(const std::string &path,int s) {
        int fd=::open(path.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
        if(fd<0) throw std::runtime_error("cannot open "+path);
        struct stat st{};
        if(fstat(fd,&st)||!S_ISREG(st.st_mode)||st.st_size<=0||st.st_size%(2*s*(T+1))) {
            ::close(fd);throw std::runtime_error("bad training row width "+path);
        }
        bytes=st.st_size;
        void *p=mmap(nullptr,bytes,PROT_READ,MAP_PRIVATE,fd,0);
        ::close(fd);
        if(p==MAP_FAILED) throw std::runtime_error("cannot map "+path);
        ptr=(const uint16_t*)p;
        madvise(p,bytes,MADV_SEQUENTIAL);
    }
    ~Mapping(){if(ptr) munmap((void*)ptr,bytes);}
};
struct Row { const uint16_t *src; int offset, window; bool hide; };
struct Stream {
    Mapping file[4][Sources];
    Sampler rng;
    int first=0, local=0, rows=0, stride=0;
    // Slice the same 128 draws in global update order before rank sharding.
    int slices=1;
    int global_row(int i) const {
        int n=local/slices;
        return (i/n)*(Global/slices) + first/slices + i%n;
    }
    Row desc[Global];
    double tag_dropout=0;
    void init(const char *dir,int rank,int world,int r,int bag) {
        check(dir&&world>0&&world<=16&&(world&(world-1))==0&&rank>=0&&rank<world,"bad rank/world");
        local=Global/world; first=rank*local; rows=r;
        check(r>0&&local%r==0,"rows must divide the local batch");
        check(bag==8||bag==4||bag==2||bag==1,"V3_BAG must be 1, 2, 4 or 8");
        rng.bag=bag;
        for(int p=0;p<4;++p) for(int n=0;n<Sources;++n) if(Mix[std::min(2,p)][n])
            file[p][n].map(std::string(dir)+"/"+Name[n]+"/"+Phase[p]+".bin",p?1:8);
    }
    void prepare(int step,int ph,int window) {
        check(step>=0&&uint32_t(step)==rng.step&&ph>=0&&ph<4,"nonsequential update or invalid phase");
        check(window>=-1&&window<=T,"invalid context window");
        stride=ph?1:rng.bag;
        const int width=stride*(T+1),split=ph?1:8/stride;
        // Every rank validates all 128 draws before committing this batch.
        Sampler next=rng;
        for(int g=0;g<Global;++g) {
            int n=next.source(ph);
            auto &f=file[ph][n];
            const auto k=next.take(ph,n,f.bytes/(2*width));
            int group=g/(Global/slices),start=(group*Global+first)/slices;
            if(g<start||g>=start+local/slices)continue;
            f.prefetch(k*width*2);
            int w=window;
            if(w==-1) w=int(8+(T-8)*(step*8.0+g/Micro)/8.0/(0.6*760));
            // Stratify over global row number. Do not advance the source RNG.
            bool hide=(ph==1||ph==2)&&(((g*79u+step*47u)&127u)+.5)<tag_dropout*Global;
            desc[group*(local/slices)+g-start]={f.ptr+k*width,int(k%split)*width,w>0?w:T,hide};
        }
        ++next.step;++next.updates[ph];
        rng=next;
    }
    void validate(const Sampler& s) const {
        check(s.bag==rng.bag,"incompatible sampler width");
        // Reconstruct the seeded draw sequence, including the four phase
        // boundaries. A swapped cursor with the right total is still invalid.
        Sampler expected;
        uint64_t steps=0;
        for(int p=0;p<4;p++){
            steps+=s.updates[p];
            check(steps<=s.step,"invalid sampler phase clock");
            for(uint64_t j=0;j<uint64_t(s.updates[p])*Global;j++){
                int n=expected.source(p);
                expected.take(p,n,file[p][n].bytes/(2*(T+1)*(p?1:s.bag)));
            }
        }
        check(steps==s.step&&s.lo==expected.lo&&s.hi==expected.hi&&
              !memcmp(s.cursor,expected.cursor,sizeof(s.cursor)),"inconsistent sampler state");
    }
};
struct Labels {
    uint64_t bits[V/64];
    int count;
    void add(unsigned t) {
        auto &word=bits[t>>6];const uint64_t bit=1ULL<<(t&63);
        count+=!(word&bit);word|=bit;
    }
    void clear(){memset(bits,0,sizeof bits);count=0;add(1);}
    int sorted(int *out,int requested,uint64_t micro) const {
        if(!requested||requested==V)return V;
        check(requested>0&&requested<V,"invalid candidate size");
        auto set=*this;
        const int sweep=requested/4;
        int k=(std::max(requested,count+sweep)+4095)&~4095;
        if(k>=V)return V;
        for(uint64_t j=micro*sweep;set.count<k;++j) set.add((j*20011)&(V-1));
        int at=0;
        for(int i=0;i<V/64;++i) for(uint64_t v=set.bits[i];v;v&=v-1)
            out[at++]=64*i+__builtin_ctzll(v);
        return k;
    }
};

// The CPU scans each pinned row once to delimit documents and mark targets.
// x/y bag construction, masked normalization and expansion to int32 run on CUDA.
struct Batch {
    uint16_t *host=nullptr, *device=nullptr;
    int *cu=nullptr,*ids=nullptr;
    int nseq=0,maxlen=0,bytes=0;
    Labels labels;
    cudaEvent_t copied=nullptr;
    bool sent=false;
    void allocate(int rows,int bag) {
        size_t n=rows*T, len=(T+1)*rows*bag*2+n*3;
        gpu(cudaMallocHost((void**)&host,len));
        gpu(cudaMalloc((void**)&device,len));
        gpu(cudaMallocHost((void**)&cu,sizeof(int)*(n+1+V)));
        ids=cu+n+1;
        gpu(cudaEventCreateWithFlags(&copied,cudaEventDisableTiming));
    }
    ~Batch() {
        if(copied){cudaEventSynchronize(copied);cudaEventDestroy(copied);}
        if(host)cudaFreeHost(host);
        if(cu)cudaFreeHost(cu);
        if(device)cudaFree(device);
    }
    template<int S> void fill(const Row *r,int rows) {
        constexpr int width=(T+1)*S;
        auto *pos=host+rows*width;
        auto *mask=(uint8_t*)(pos+rows*T);
        bytes=rows*(width*2+T*3);
        labels.clear();int segments=0,longest=1;
        for(int j=0;j<rows;++j) {
            const auto *src=r[j].src;
            memcpy(host+j*width,src,width*2);
            int start=0;
            bool meta=false;
            // A shortened bag row may begin inside a metadata tag.
            for(int i=1;i<=r[j].offset;++i){
                auto id=src[-i];
                if(id==0||id==4)break;
                if(id==3){meta=true;break;}
            }
            for(int t=0;t<=T;++t){
                const uint16_t *group=src+t*S;
                bool bos=false;unsigned keep=0;
                for(int b=0;b<S;++b) {
                    auto id=group[b];
                    bos|=id==0;
                    meta|=id==3;
                    if(t&&id!=2&&!meta&&(S==1||!bos)){
                        keep|=1u<<b;
                        labels.add(id);
                    }
                    if(id==4){
                        meta=false;
                        // This label was already masked above. Give the first text token
                        // a clean BOS prefix while preserving every target and row.
                        if(S==1 && r[j].hide){host[j*width+t]=0;bos=true;}
                    }
                }
                if(t)mask[j*T+t-1]=(uint8_t)keep;
                if(t<T){
                    if(t==0||bos||t-start==r[j].window) {
                        start=t;cu[segments++]=j*T+t;
                    }
                    pos[j*T+t]=t-start;
                    longest=std::max(longest,t-start+1);
                }
            }
        }
        nseq=std::max(64,ceilpow2(segments));
        maxlen=ceilpow2(longest);
        std::fill(cu+segments,cu+nseq+1,rows*T);
    }
};

template<int S> __global__ void pack(const uint16_t *__restrict__ raw,int n,int harmonic,
                                    int *x,int *y,int *pos,float *weights) {
    int t=blockDim.x*blockIdx.x+threadIdx.x;
    if(t>=n)return;
    const auto *offset=raw+(n+n/T)*S;
    const unsigned mask=((const uint8_t*)(offset+n))[t];
    pos[t]=offset[t];
    const auto *p=raw+(t+t/T)*S;
    int last=0;
    float mass=0;
    #pragma unroll
    for(int j=0;j<S;++j){
        if(p[j]==0)last=j;
        if(mask&(1u<<j))mass+=harmonic?1.0f/(j+1):1.0f;
    }
    const float scale=mass?1.0f/mass:0.0f;
    #pragma unroll
    for(int j=0;j<S;++j) {
        bool valid=mask&(1u<<j);
        x[t*S+j]=j<last?-1:int(p[j]);
        y[t*S+j]=valid?int(p[j+S]):-1;
        if(weights)weights[t*S+j]=valid?scale*(harmonic?1.0f/(j+1):1.0f):0.0f;
    }
}

struct Data : Stream {
    std::unique_ptr<Batch[]> slots;
    int count=0,used=0,weighting=0;
    std::thread worker;
    std::mutex mutex;
    std::condition_variable ready;
    int produced=0;
    void open(const char *dir,int rank,int world,int r) {
        const char *s=getenv("V3_BAG");
        check(!s||(s[0]&&s[1]=='\0'&&(s[0]=='1'||s[0]=='2'||s[0]=='4'||s[0]=='8')),"V3_BAG must be 1, 2, 4 or 8");
        init(dir,rank,world,r,s?s[0]-'0':8);
        count=used=local/rows;
        slots.reset(new Batch[count]);
        for(int i=0;i<count;++i)slots[i].allocate(rows,rng.bag);
    }
    ~Data(){
        if(worker.joinable())worker.join();
    }
    void begin(int step,int ph,int window,int mode) {
        check(used==count,"previous update not fully consumed");
        check(mode==0||mode==1,"weighting must be uniform or harmonic");
        if(worker.joinable())worker.join();
        for(int i=0;i<count;++i) gpu(cudaEventSynchronize(slots[i].copied));
        prepare(step,ph,window);
        produced=used=0;weighting=mode;
        worker=std::thread([this]{
            for(int n=0;n<count;++n) {
                auto &slot=slots[n];
                slot.sent=false;
                auto *start=desc+n*rows;
                if(stride==8)slot.fill<8>(start,rows);
                else if(stride==4)slot.fill<4>(start,rows);
                else if(stride==2)slot.fill<2>(start,rows);
                else slot.fill<1>(start,rows);
                { std::lock_guard<std::mutex> lock(mutex);produced=n+1; }
                ready.notify_one();
            }
        });
    }
    int next(int *x,int *y,int *pos,int *cu,float *w,cudaStream_t stream) {
        check(used<count&&x&&y&&pos&&cu,"bad outputs or exhausted update");
        { std::unique_lock<std::mutex> lock(mutex);ready.wait(lock,[&]{return produced>used;}); }
        Batch &b=slots[used++];
        gpu(cudaMemcpyAsync(b.device,b.host,b.bytes,cudaMemcpyHostToDevice,stream));
        gpu(cudaMemcpyAsync(cu,b.cu,(b.nseq+1)*sizeof(int),cudaMemcpyHostToDevice,stream));
        int n=rows*T;
        if(stride==8)pack<8><<<n/256,256,0,stream>>>(b.device,n,weighting,x,y,pos,w);
        else if(stride==4)pack<4><<<n/256,256,0,stream>>>(b.device,n,weighting,x,y,pos,w);
        else if(stride==2)pack<2><<<n/256,256,0,stream>>>(b.device,n,weighting,x,y,pos,w);
        else pack<1><<<n/256,256,0,stream>>>(b.device,n,weighting,x,y,pos,w);
        gpu(cudaGetLastError());
        gpu(cudaEventRecord(b.copied,stream));
        return b.nseq;
    }
    int candidates(int *ids,int requested,cudaStream_t stream) {
        check(used>0&&stride>0,"call data_next first");
        Batch &b=slots[used-1];check(!b.sent,"candidates already delivered");
        uint64_t index=(uint64_t(rng.step-1)*Global+global_row((used-1)*rows))/Micro;
        int k=b.labels.sorted(b.ids,requested,index);
        if(k<V){
            check(ids,"missing candidate output");
            gpu(cudaMemcpyAsync(ids,b.ids,k*sizeof(int),cudaMemcpyHostToDevice,stream));
            gpu(cudaEventRecord(b.copied,stream));
        }
        b.sent=true;
        return k;
    }
};

thread_local std::string last_error;
template<class F> int call(void *d,F fn) {
    try { check(d!=nullptr,"missing loader");return fn(*(Data*)d); }
    catch(const std::exception &e){last_error=e.what();return -1;}
}
} // namespace

extern "C" int ch_fresh_stream_v4(){return 1;}

void *v3_data_open(const char *dir,int rank,int world,int rows){
    try {
        auto d=std::make_unique<Data>();d->open(dir,rank,world,rows);
        return d.release();
    }catch(const std::exception &e){last_error=e.what();return nullptr;}
}
void v3_data_close(void *d){delete (Data*)d;}
const char *v3_data_error(void *){return last_error.c_str();}
int v3_data_begin(void *d,int step,int phase,int window,int weighting,int slices){
    return call(d,[&](Data &a){
        check((slices==1||slices==2||slices==4||slices==8)&&a.count%slices==0,"misaligned dense update");
        a.slices=slices;a.begin(step,phase,window,weighting);return 0;
    });
}
int v3_data_stride(void *d){
    return call(d,[](Data &a){return a.stride;});
}
int v3_data_next(void *d,int *x,int *y,int *pos,int *cu,float *weights,void *s){
    return call(d,[&](Data &a){return a.next(x,y,pos,cu,weights,(cudaStream_t)s);});
}
int v3_data_maxlen(void *d){
    return call(d,[](Data &a){check(a.used>0&&a.stride,"no active batch");return a.slots[a.used-1].maxlen;});
}
int v3_data_candidates(void *d,int *ids,int count,void *s){
    return call(d,[&](Data &a){return a.candidates(ids,count,(cudaStream_t)s);});
}
int v3_data_save(void *d,const char *path){
    return call(d,[&](Data &a){
        check(path&&*path&&a.used==a.count,"save only between updates");
        std::string tmp=std::string(path)+".partial";
        FILE *f=fopen(tmp.c_str(),"wbx"); check(f,"cannot open state to save");
        bool ok=fwrite(&a.rng,sizeof(Sampler),1,f)==1;
        ok=fclose(f)==0&&ok;
        if(!ok||rename(tmp.c_str(),path)) {
            std::remove(tmp.c_str());throw std::runtime_error("failed to save sampler");
        }
        return 0;
    });
}
int v3_data_load(void *d,const char *path){
    return call(d,[&](Data &a){
        check(path&&*path&&a.used==a.count,"load only between updates");
        FILE *f=fopen(path,"rb");check(f,"cannot open sampler state");
        Sampler s;
        bool ok=fread(&s,sizeof(s),1,f)==1&&fgetc(f)==EOF;
        fclose(f);
        check(ok&&s.bag==a.rng.bag,"invalid or incompatible sampler");
        a.validate(s);
        if(a.worker.joinable())a.worker.join();
        a.rng=s;a.stride=0;
        return 0;
    });
}
extern "C" int v3_data_step(void* d){return static_cast<Data*>(d)->rng.step;}
extern "C" void v3_tag_dropout(void* d,double p){static_cast<Data*>(d)->tag_dropout=p;}

// Exercise the production CPU sampler without creating a model, a CUDA
// context, a checkpoint, a result row or a training process.
#ifdef CH_CHECK_STREAM
int main(int argc,char** argv){
    try{
        check(argc==6,"expected directory and four update counts");
        Stream all;
        all.init(argv[1],0,1,8,8);
        all.slices=2;
        Stream ranks[8];
        for(int i=0;i<8;i++){
            ranks[i].init(argv[1],i,8,8,8);
            ranks[i].slices=2;
        }
        uint64_t slots=0;
        for(int p=0;p<4;p++){
            int steps=std::stoi(argv[p+2]);
            check(steps>0,"empty phase");
            for(int i=0;i<steps;i++){
                auto step=all.rng.step;
                all.prepare(step,p,0);
                bool assigned[Global]{};
                for(auto &rank:ranks){
                    rank.prepare(step,p,0);
                    check(!memcmp(&rank.rng,&all.rng,sizeof(Sampler)),"per-rank cursor divergence");
                    for(int j=0;j<rank.local;j++){
                        const int g=rank.global_row(j);
                        check(g>=0&&g<Global&&!assigned[g],"global rows duplicated");
                        assigned[g]=true;
                        // All maps refer to the same file offsets, at different virtual addresses.
                        auto row=all.desc[g].src;
                        bool found=false;
                        for(int n=0;n<Sources;n++){
                            const auto& src=all.file[p][n];
                            auto d=uintptr_t(row)-uintptr_t(src.ptr);
                            if(d>=src.bytes)continue;
                            check(uintptr_t(rank.desc[j].src)-uintptr_t(rank.file[p][n].ptr)==d,"rank row mismatch");
                            found=true;break;
                        }
                        check(found,"row out of range");
                    }
                }
                slots+=Global*T*all.stride;
            }
            all.validate(all.rng);
        }
        auto before=all.rng;
        auto corrupt=before;
        ++corrupt.cursor[0][0];--corrupt.cursor[0][1];
        bool rejected=false;
        try{all.validate(corrupt);}catch(const std::runtime_error&){rejected=true;}
        check(rejected,"accepted a corrupt resume cursor");
        // Set a real source to its final row. Attempting a second draw
        // must fail on every rank, including those not assigned that row.
        auto probe=before;
        const int source=probe.source(3);
        auto &f=all.file[3][source];
        const size_t count=f.bytes/(2*(T+1));
        probe.cursor[3][source]=count-1;
        check(probe.take(3,source,count)==count-1,"did not consume final row");
        for(auto& rank:ranks){
            rank.rng.cursor[3][source]=count;
            const auto saved=rank.rng;
            bool failed=false;
            try {rank.prepare(saved.step,3,0);}
            catch(const std::runtime_error& e){failed=std::string(e.what()).find("exhausted")!=std::string::npos;}
            check(failed&&!memcmp(&saved,&rank.rng,sizeof(saved)),"overflow advanced or wrapped a cursor");
        }
        printf("Sampler OK: %u updates, %llu raw slots, 1 vs 8 ranks, resume, exhaustion\n",
            before.step,(unsigned long long)slots);
        return 0;
    }catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
}
#endif
