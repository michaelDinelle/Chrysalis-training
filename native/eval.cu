// Immutable CVE3 packs. Project only scored rows, including repeated options.
#include "eval.h"
#include <cmath>
#include <cstring>
#include <limits>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {
constexpr int CAP=16384;
enum { VAL, CHOICE, EXACT, BPB };
struct EvalInput {
    const unsigned char *p, *end;
    template<class T> const T *take(size_t n){
        if (size_t(end-p)<n*sizeof(T)) return nullptr;
        const auto* first=reinterpret_cast<const T*>(p); p+=n*sizeof(T);
        return first;
    }
    int consume(eval_fn score, void *ctx, double *out) {
        const auto *head=take<uint32_t>(2);
        if (!head || head[0]!=0x33455643 || head[1]!=46) return -2;
        double result[6]{};
        unsigned core_questions=0;
        float scores[CAP];
        for (int group=0; group<46; ++group) {
            const auto *h=take<uint32_t>(6);
            if (!h) return -3;
            const unsigned kind=h[0],count=h[1],packs=h[2],bytes=h[3];
            double random; std::memcpy(&random,h+4,sizeof(random));
            if (!count || !packs || !(random>=0 && random<1)) return -4;
            if (group<20) {
                if (kind!=VAL || !bytes || count!=32) return -5;
            } else if (group<42) {
                if ((kind!=CHOICE && kind!=EXACT) || bytes || count>91037) return -6;
                core_questions+=count;
            } else {
                constexpr unsigned expected[]={1000,500,500,164};
                if (kind!=BPB || !bytes || count!=expected[group-42]) return -7;
            }
            // Carry an unfinished question's argmin across packs. The first tie wins.
            unsigned samples=0,hits=0,nopt=0,option=0,gold=0,best=0;
            double nats=0;
            float best_loss=0;
            for(unsigned batch=0;batch<packs;++batch) {
                const auto* s=take<int>(4);
                if(!s) return -8;
                const int n=s[0],ndoc=s[1],nt=s[2],nseg=s[3];
                if(n<1 || n>CAP || ndoc<1 || ndoc>n || nt<1 || nt>CAP || nseg<1 || nseg>CAP) return -9;
                const auto *tokens=take<uint16_t>((n+nt+1)&~1);
                const auto *cu=take<int>(ndoc+1), *rows=take<int>(nt);
                const auto *spans=take<unsigned>(3*nseg);
                if(!tokens || !cu || !rows || !spans || cu[0]!=0 || cu[ndoc]!=n) return -10;
                for(int d=0;d<ndoc;++d) if(cu[d]>=cu[d+1]) return -11;
                for(int j=0;j<nt;++j) if(rows[j]<0 || rows[j]>=n) return -12;
                if(int status=score(ctx,tokens,n,cu,ndoc,rows,tokens+n,nt,kind==EXACT,scores)) return status;
                int at=0;
                for(int seg=0;seg<nseg;++seg,spans+=3) {
                    const unsigned len=spans[0];
                    if((kind==EXACT&&!len)||len>unsigned(nt-at)) return -13;
                    if(!nopt) {
                        nopt=spans[1]; gold=spans[2]; option=0;
                        if(!nopt || gold>=nopt || (kind!=CHOICE && nopt!=1)) return -14;
                    } else if(spans[1] || spans[2]!=gold) return -15;
                    double sum=0;
                    for(unsigned k=0;k<len;++k) {
                        const float v=scores[at++];
                        if(!std::isfinite(v) || (kind==EXACT && v!=0 && v!=1)) return -16;
                        sum+=v;
                    }
                    const float mean=len?float(sum/len):std::numeric_limits<float>::quiet_NaN();
                    if(kind==CHOICE) {
                        if(!option || mean<best_loss) {best_loss=mean; best=option;}
                    } else if(kind==EXACT) {
                        hits+=(sum==len);
                    } else {
                        if(!len) return -17;
                        nats+=double(mean)*len;
                    }
                    if(++option==nopt) {
                        if(kind==CHOICE) hits+=(best==gold);
                        ++samples; nopt=0;
                    }
                }
                if(at!=nt) return -18;
            }
            if(nopt || samples!=count) return -19;
            if(kind==VAL) result[0]+=nats/std::log(2.0)/bytes;
            else if(kind==BPB) result[group-40]=nats/std::log(2.0)/bytes;
            else result[1]+=(double(float(hits)/float(count))-random)/(1-random);
        }
        if(core_questions!=91037 || p!=end) return -20;
        result[0]/=20; result[1]/=22;
        for(double v:result) if(!std::isfinite(v)) return -21;
        std::memcpy(out,result,sizeof(result));
        return 0;
    }
};
}

extern "C" int run_eval(const char *path, eval_fn score, void *ctx, double out[6]) {
    if(!score || !out || !path) return -1;
    int fd=open(path,O_RDONLY|O_CLOEXEC);
    if(fd<0) return -1;
    struct stat st{};
    if(fstat(fd,&st) || st.st_size<=0) {close(fd);return -1;}
    void *mapped=mmap(nullptr,st.st_size,PROT_READ,MAP_PRIVATE,fd,0);
    close(fd);
    if(mapped==MAP_FAILED) return -1;
    const auto *data=static_cast<const unsigned char*>(mapped);
    EvalInput input{data,data+st.st_size};
    const int status=input.consume(score,ctx,out);
    munmap(mapped,st.st_size);
    return status;
}
