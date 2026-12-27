#include "tensor.cuh"
#include "iris.cuh"
#include "recurrent.cuh"
#include <math_constants.h>
#include "moe.h"
#include "pointer.cuh"
#include "kv.cuh"
#include "lexical.h"
#include "attention.h"
#include "head.h"
#include "fp4.h"
#include "data.h"
#include "distributed.h"
#include "eval.h"
#include <filesystem>
#include <fstream>
#include <memory>
#include <tuple>
#include <chrono>
#include <unistd.h>
namespace fs=std::filesystem;
constexpr int VOC=65536, SEQ=2048, GLOBAL=128*SEQ;

// Repeated-pool regularization. Inverted dropout in groups of four BF16
// channels. Use a counter per global microbatch and visit, including shared
// recurrent weights. Replay the very same mask on the corresponding adjoint.
// No random state is read from the host during CUDA graph replay.
__global__ void channels(const B* src,B* dst,int groups,const V3OptStep* clock,
                         const unsigned* micro,unsigned site,float rate){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=groups)return;
    unsigned a=i+0x9e3779b9u*(site+257u*clock->step)+0x85ebca6bu*micro[0];
    a^=a>>16;a*=0x7feb352du;a^=a>>15;a*=0x846ca68bu;a^=a>>16;
    const bool keep=float(a>>8)*0x1p-24f>=rate;
    const B2 g=__float2bfloat162_rn(keep?1.f/(1.f-rate):0.f);
    const B2* x=reinterpret_cast<const B2*>(src)+2*i;
    B2* y=reinterpret_cast<B2*>(dst)+2*i;
    y[0]=__hmul2(x[0],g);
    y[1]=__hmul2(x[1],g);
}

template<bool Back>
__global__ void embed(const int* ids,int n,int stride,int d,const B* table,B* out,
                      const B* dy,float* dw,float power){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*d/2)return;
    int row=i/(d/2), col=i%(d/2);
    if(stride==1){
        int j=ids[row]*(d/2)+col;
        if(!Back)reinterpret_cast<B2*>(out)[i]=reinterpret_cast<const B2*>(table)[j];
        else {
            float2 g=get2(dy,i);atomicAdd(dw+2*j,g.x);atomicAdd(dw+2*j+1,g.y);
        }
        return;
    }
    float2 a=make_float2(0.f,0.f);
    float cnt=0;
    for(int p=0;p<stride;++p){
        int id=ids[row*stride+p];
        if(id<0)continue;
        cnt+=1;
        if(!Back){
            float2 b=get2(table,id*(d/2)+col);a.x+=b.x;a.y+=b.y;
        }
    }
    float inv=power==1.f?1.f/fmaxf(cnt,1.f):power==.5f?rsqrtf(fmaxf(cnt,1.f)):powf(fmaxf(cnt,1.f),-power);
    if(!Back){put2(out,i,a.x*inv,a.y*inv);return;}
    float2 g=get2(dy,i);
    for(int p=0;p<stride;p++){
        int id=ids[row*stride+p];
        if(id>=0){int j=id*d+2*col;atomicAdd(dw+j,g.x*inv);atomicAdd(dw+j+1,g.y*inv);}
    }
}
__global__ void gate_fwd(const B* h,const float* w,const float* prior,float* gate,int n,int d,float bias){
    int r=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(r>=n)return;
    float v=0;
    for(int j=threadIdx.x%32;j<d;j+=32)v+=float(h[r*d+j])*w[j];
    v=warpsum(v);
    if(threadIdx.x%32==0)gate[r]=v+prior[r]+bias+w[d];
}
__global__ void gate_back(const B* h,const float* w,const float* dg,B* dh,float* grad,int n,int d){
    int col=blockIdx.x*blockDim.x+threadIdx.x;
    if(col>d)return;
    float sum=0;
    for(int r=blockIdx.y;r<n;r+=gridDim.y){
        if(col<d){
            int i=r*d+col;
            dh[i]=B(float(dh[i])+w[col]*dg[r]);sum+=float(h[i])*dg[r];
        }else sum+=dg[r];
    }
    atomicAdd(grad+col,sum);
}
// A separate additive counter only for the single-token deployment build.
// Padding, masked labels and control symbols do not count as text.
__global__ void count_text(const int* labels,int n,float* out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned m=__ballot_sync(0xffffffff,i<n&&labels[i]>=16);
    if(!(threadIdx.x&31))atomicAdd(out,float(__popc(m)));
}
__global__ void sum_loss(const float* a,float* out,int n,float scale){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float v=warpsum(i<n?a[i]:0);
    if(threadIdx.x%32==0)atomicAdd(out,v*scale);
}
__global__ void gather_rows(const B* h,const int* ids,B* out,int nr,int d){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=nr*(d/8))return;
    int row=i/(d/8);
    reinterpret_cast<float4*>(out)[i]=reinterpret_cast<const float4*>(h)[ids[row]*(d/8)+i%(d/8)];
}
__global__ void answer_hits(float* result,const int* pred,const int* y,int n){
    int j=blockIdx.x*blockDim.x+threadIdx.x;if(j<n&&isfinite(result[j]))result[j]=float(pred[j]==y[j]);
}

// Compute the same normalized distribution used in scoring, for one decode row.
__device__ float cap_logit(B x){return 15.f*tanhf(float(x)/15.f);}
__global__ void decode_norm(const B* logits,float* norms){
    float sum=0;
    for(int j=threadIdx.x;j<VOC;j+=blockDim.x){
        float z=cap_logit(logits[j]);
        sum+=__expf(z);
    }
    sum=warpsum(sum);
    __shared__ float partial[8];
    if(threadIdx.x%32==0)partial[threadIdx.x/32]=sum;
    __syncthreads();
    if(!threadIdx.x){
        float all=0.f;for(int i=0;i<8;i++)all+=partial[i];
        norms[0]=logf(all);
    }
}
__global__ void decode_logp(const B* logits,const float* norms,const int* ids,
                            const float* masses,const float* gate,int slots,float* scores){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=VOC)return;
    float lp=cap_logit(logits[j])-norms[0];
    if(ids&&ids[0]>=0){
        float g=gate[0],q=log1pf(__expf(-fabsf(g)));
        lp-=fmaxf(0,g)+q;
        for(int i=0;i<slots;i++)if(ids[i]==j){
            float m=logf(masses[i])+fminf(g,0.f)-q;
            lp=fmaxf(lp,m)+log1pf(__expf(-fabsf(lp-m)));
        }
    }
    scores[j]=lp;
}

struct Config {
    int reserved=0,d=256,l=6,ff=768,hd=64,bag=8,pointer=-1,loops=1,begin=1,end=5,seconds=300;
    float power=.5f,sharp=1.44f,bias=0,loop_start=.55f,skip=.25f;
    int heads()const{return d/hd;}
    int depth()const{return l+(loops-1)*(end-begin);}
};
struct Sparse {
    Mat route{},bias{};
    vector<Mat> up,down;
    moe::Weights args() const {
        return {route.w,up.front().w,down.front().w,bias.master,route.grad,
                up.front().grad,down.front().grad,bias.grad};
    }
};
// Narrow channel-gated lexical residuals, inspired by arXiv:2612.13575.
// The read-only source is the normalized joint token + n-gram input.
// Each layer reads a different stripe. Tied passes share both projections.
constexpr int STRIPE=128;
template<bool Back> __global__ void lexical_residual(int n,int d,int offset,
        const B* input,const B* raw,B* value,B* dinput=nullptr){
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=n*STRIPE)return;
    int col=offset+t%STRIPE;
    int j=(t/STRIPE)*d+(col>=d?col-d:col);
    float a=raw[t],x=input[j],z=.79788456f*a*(1.f+.044715f*a*a);
    float h=tanhf(z),g=.5f*(1.f+h);
    if constexpr(Back){
        float dy=value[t], dg=g+.39894228f*a*(1.f-h*h)*(1.f+.134145f*a*a);
        value[t]=B(dy*x*dg);
        dinput[j]=B(float(dinput[j])+dy*a*g);
    }else value[t]=B(x*a*g);
}

struct Layer {
    Sparse sparse;
    Mat qkv,o,kv,gate_lex,out_lex,relay;
    Fp4Plan *qkv4=nullptr;
};
struct Hidden {
    void* expert_state=nullptr;
    B *x,*a,*qkv,*raw,*out,*y,*b,*pre,*act,*gate_lex,*value_lex,*gated,*alpha;
    float* lse;
};

struct Profile {
    struct Sample {string name; cudaEvent_t a,b;};
    vector<Sample> ev;
    Stream s=nullptr;
    bool enabled=false;
    cudaEvent_t last=nullptr;
    cudaEvent_t stamp(){
        cudaEvent_t e;CU(cudaEventCreate(&e));CU(cudaEventRecord(e,s));return e;
    }
    void start(){if(enabled)last=stamp();}
    void mark(const char* name){
        if(!enabled)return;
        auto e=stamp();ev.push_back({name,last,e});last=e;
    }
    void report(int step){
        if(!enabled)return;
        std::map<string,double> ms;
        for(auto& e:ev){
            float t;CU(cudaEventElapsedTime(&t,e.a,e.b));ms[e.name]+=t;
            CU(cudaEventDestroy(e.a));
        }
        if(last)CU(cudaEventDestroy(last));
        last=nullptr;ev.clear();
        fprintf(stderr,"CUDA profile step=%d ms",step);
        for(auto& [k,t]:ms)fprintf(stderr," %s=%.4f",k.c_str(),t);
        fprintf(stderr,"\n");
    }
};

// Track the worst pre-clip norm across all dense ticks. A failed early
// tick must invalidate the full outer step even if a later tick succeeds.
__global__ void peak_norm(float* peak,const float* current) {
    *peak=isfinite(*current)?fmaxf(*peak,*current):CUDART_INF_F;
}

struct Model {
    Config c;
    int recurrence=0;
    bool ple=false;
    B *joint=nullptr,*djoint=nullptr;
    moe::Shape routing{};
    moe::Scratch routes{};
    LexConfig lexical{};
    Lex* lex=nullptr;
    // The last state block has already read the causal prefix. Its features
    // route the newest visible token to two values from its own slot bank.
    LexConfig sense_cfg{};
    Lex* sense=nullptr;
    Mat route{},post{};
    B *logits_s=nullptr,*read_s=nullptr,*dlogits_s=nullptr,*dread_s=nullptr;
    bool sense_here(int i)const{return sense && i+1==(split?cut(passes):depth());}
    size_t params()const{return total+lex_parameters(lex)+lex_parameters(sense);}
    bool training,weighted,graph_on,profile,tuning=false,production=false;
    unsigned* micro_id=nullptr;
    float feature_drop=0,residual_drop=0;
    void drop(B* src,B* dst,int site,float rate){
        if(!training||rate==0)return;
        int groups=n*c.d/4;
        channels<<<blocks(groups),256,0,s>>>(src,dst,groups,clock_d,micro_id,site,rate);
    }
    // Only the branch receives a mask. Preserve the residual stream's gradient.
    B* branch_grad(int site){
        if(residual_drop==0)return grad;
        drop(grad,grad_q,site,residual_drop);
        return grad_q;
    }
    int rows,cap,n,phase=0,stride=1,micros,local,step=0,passes=1,world,rank;
    int optimizer,shortlist,smooth;
    int inner=1,ticks=1,sub=0;
    float lr,emb_lr,head_lr,clip,wd,bag_factor,full_start;
    string out,resume;
    Arena arena;
    Blas blas;
    Stream s=nullptr;
    Profile prof;
    void *data=nullptr,*hw=nullptr;
    std::map<std::tuple<int,int,int>,Attention*> plans;
    std::map<std::array<int,7>,cudaGraphExec_t> graphs;
    V3Opt* opt=nullptr;
    V3OptStep* clock_d=nullptr;
    std::array<V3OptStep,9> clock_h{}; // [0] sparse clock, [1..ticks] dense clocks
    Mat emb{},decoder{},gate{};
    localcp::Pointer pointer;
    kv::Cache cache;
    // Sequential (arXiv:2611.36917v3, App. A.1). In prediction layers
    // qkv is Q-only. All independent K/V maps are projected in one GEMM.
    bool split=false;
    B* anchor=nullptr;
    float2* anchor_grad=nullptr;
    int anchor_layer()const{return recurrence?1:0;}
    bool reuse(int i)const{return (c.reserved&2)&&i>anchor_layer()&&!recurrent(i);}
    Mat pred_emb{},stacked_kv{};
    B *pred0=nullptr,*read_state=nullptr,*read_kv=nullptr,*dread_kv=nullptr;
    Fp4Plan* kv4=nullptr;
    int cut(int repeat) const {
        return c.l/2+(c.end<=c.l/2?(repeat-1)*(c.end-c.begin):0);
    }
    vector<Layer> layers;
    vector<Mat*> vars;
    size_t total=0,free_initial=0,peak=0;
    B *wt,*norm,*temp,*grad,*grad_tmp,*grad_q,*grad_raw,*selected;
    B *last_x=nullptr;
    float *master,*acc=nullptr,*avg=nullptr,*gates,*prior,*dg,*mem_p,*mem_target;
    float *weights,*loss,*metric,*logp;
    int *x,*y,*pos,*cu,*cand,*mem_id,*which,*top;
    float2 *rope;
    int tsa=0;
    double progress=0;
    vector<Hidden> states;
    float measured[3]{};
    int nseq=0,maxseq=0;

    void configure(){
        routing={en("CH_EXPERTS",0,0,16),en("CH_MOE_WIDTH",384,64,4096),
                 en("CH_MOE_K",1,1,2),en("CH_MOE_EVERY",1,1,48)};
        lexical={en("CH_LEX_BITS",0,0,25),ef("CH_LEX_GAIN",.16f,.001f,2.f),
                 ef("CH_LEX_LR",.4f,.001f,2.f),ef("CH_LEX_WD",.025f,0.f,1.f)};
        fail_if(lexical.bits&&lexical.bits<4,"CH_LEX_BITS must be 0 or 4..25");
        int slots=en("CH_SENSE",0,0,32);
        fail_if(slots&&slots!=8&&slots!=16&&slots!=32,"choose CH_SENSE 0,8,16,32");
        if(slots)sense_cfg={slots==8?19:slots==16?20:21,ef("CH_SENSE_GAIN",.35f,.001f,2.f),ef("CH_SENSE_LR",.32f,.001f,2.f),.025f};
        recurrence=en("CH_HSEQ",0,0,2);
        ple=en("CH_PLE",0,0,1);
        c.reserved=en("CH_RELAY",0,0,3);
        c.d=en("CH_WIDTH",256,128,1024);
        c.l=en("CH_LAYERS",6,2,48);
        c.ff=en("CH_FF",3*c.d,128,8192);
        c.hd=en("CH_HD",64,64,128);
        c.loops=en("CH_LOOPS",1,1,4);
        split=en("CH_SPLIT",0,0,1);
        c.begin=en("CH_FROM",split&&c.l<4?0:1,0,c.l-1);
        c.end=en("CH_TO",split?(c.begin<c.l/2?c.l/2:c.l):std::max(2,c.l-1),c.begin+1,c.l);
        c.loop_start=ef("CH_LOOP_START",.55f,0,1);
        c.skip=ef("CH_SKIP",.25f,0,1);
        fail_if(!en("CH_COPY",1,0,1)||en("CH_MEMORY",0,0,1),"V3 uses a learned local pointer");
        c.sharp=ef("CH_SHARP",1.44f,.1f,5.f);
        c.bias=ef("CH_BIAS",-.8f,-16,4);
        c.power=ef("CH_BAG_POWER",.5f,.5f,1);
        c.bag=en("V3_BAG",8,1,8);
        c.seconds=en("CH_SECONDS",300,1,31536000);
    }
    void define(Mat& w,int r,int cols,int kind,float sigma,float rate,float decay){
        w={r,cols,kind,total,sigma,rate,decay};
        total+=size_t(r)*cols;vars.push_back(&w);
    }
    void init_vars(){
        const int d=c.d;
        float scale=1.f/sqrtf(float(d));
        define(emb,VOC,d,V3_EMBED,.8f,emb_lr,0.f);
        define(decoder,VOC,d,V3_HEAD,.001f,head_lr,.01f);
        layers.resize(c.l);
        for(int i=0;i<c.l;++i){
            auto& l=layers[i];
            define(l.qkv,split&&i>=c.l/2?d:d*3,d,V3_MUON,scale,lr,wd);
            define(l.o,d,d,V3_MUON,0,lr,wd);
            {
                auto& p=l.sparse;
                int e=routing.experts,k=routing.width;
                define(p.route,e,d,V3_ADAM,.25f*scale,.001f,.01f);
                define(p.bias,1,e,V3_SCALAR,0,.01f,0);
                p.up.resize(e);p.down.resize(e);
                // Adjacent storage for grouped GEMMs; independent Muon states.
                for(auto& w:p.up)define(w,k,d,V3_MUON,.55f*scale,lr,wd);
                for(auto& w:p.down)define(w,d,k,V3_MUON,0,lr,wd);
            }
        }
        // Append after the original blocks to keep their initialization
        // independent of which information paths are enabled.
        if(c.reserved)for(int i=0;i<c.l;i++){
            bool rec=recurrence&&!(i%2)&&i<c.l-1;
            int count=(c.reserved&2)&&i>anchor_layer()&&!rec?2:1;
            define(layers[i].relay,count*c.heads(),d,V3_ADAM,0.f,.002f,0);
        }
        define(pointer.projection,localcp::QK,d,V3_MUON,scale,lr,wd);
        define(gate,1,d+8,V3_SCALAR,0,ef("CH_GATE_LR",.002f,0,1),0);
        if(split){
            define(pred_emb,VOC,d,V3_EMBED,.8f,emb_lr,0.f);
            // Keep slices independent in Muon, contiguous in both W and dW.
            for(int j=c.l/2;j<c.l;j++)define(layers[j].kv,2*d,d,V3_MUON,scale,lr,wd);
        }
        if(sense_cfg.bits){
            int slots=1<<(sense_cfg.bits-16);
            define(route,slots,d,V3_ADAM,scale,.003f,.01f);
            define(post,d,128,V3_MUON,1.f/sqrtf(128.f),lr,wd);
        }
        size_t before_ple=total;
        if(ple)for(auto& block:layers){
            define(block.gate_lex,STRIPE,d,V3_MUON,scale,lr,wd);
            define(block.out_lex,d,STRIPE,V3_MUON,.35f/sqrtf(float(STRIPE)),lr,wd);
        }
        fail_if(total>INT32_MAX,"weight limit");
        wt=arena.get<B>(total);master=arena.get<float>(total);
        if(training){
            acc=arena.get<float>(total);
            avg=arena.get<float>(total);
            CU(cudaMemsetAsync(acc,0,total*sizeof(float),s));
            CU(cudaMemsetAsync(avg,0,total*sizeof(float),s));
            clock_d=arena.get<V3OptStep>(clock_h.size());
            micro_id=arena.get<unsigned>(1);
            feature_drop=ef("CH_FEATURE_DROP",0,0,.6f);
            residual_drop=ef("CH_BRANCH_DROP",0,0,.6f);
            opt=v3opt_create(optimizer,clip,s);fail_if(!opt,"optimizer init");
        }
        for(auto* w:vars){
            w->w=wt+w->off;w->master=master+w->off;
            if(!training)continue;
            w->grad=acc+w->off;
            if(tuning){
                // Full-weight Adam fine-tuning. Freeze balancing offsets on
                // padded examples and keep sparse lookup tables unchanged.
                w->lr=(w->kind==V3_SCALAR&&w!=&gate)?0.f:1.f;
                w->decay=0.f;
            }
            init_w<<<blocks(w->count()),256,0,s>>>(w->w,w->master,w->count(),w->sigma,unsigned(w->off));
            TRY(v3opt_add(opt,w->master,w->w,w->grad,w->r,w->c,w->kind,w->lr,w->decay));
        }
        if(split){
            stacked_kv=layers[c.l/2].kv;
            stacked_kv.r*=c.l-c.l/2;
            fail_if(stacked_kv.off+stacked_kv.count()!=(sense_cfg.bits?route.off:before_ple),"invalid K/V layout");
        }
        if(training)TRY(v3opt_prepare(opt));
    }

    void allocate(){
        const int d=c.d,h=c.heads(),m=cap;
        int z=m*d,ns=training?c.bag:1;
        x=arena.get<int>(m*ns);y=arena.get<int>(m*ns);
        pos=arena.get<int>(m);cu=arena.get<int>(m+1);
        cand=arena.get<int>(VOC);
        weights=arena.get<float>(m*ns);
        loss=arena.get<float>(m);metric=arena.get<float>(3);
        logp=arena.get<float>(m);top=arena.get<int>(m);
        which=arena.get<int>(m);
        selected=arena.get<B>(z);
        {
            gates=arena.get<float>(m);prior=arena.get<float>(m);dg=arena.get<float>(m);
            pointer.allocate(arena,m,training,s);
            int slots=training&&!tuning?1:localcp::W;
            mem_id=arena.get<int>(m*slots);mem_p=arena.get<float>(m*slots);
            mem_target=arena.get<float>(m*ns);
        }
        size_t bytes=head_bytes(m,d,VOC,VOC);
        if(training)bytes=std::max(bytes,head_bytes(m,d,VOC,VOC-8));
        hw=arena.get<char>(bytes);
        rope=arena.get<float2>(16384*c.hd/2);
        make_rope<<<blocks(16384*c.hd/2),256,0,s>>>(rope,16384*c.hd/2,c.hd,10000.f);
        norm=arena.get<B>(z);
        temp=arena.get<B>(z);
        if(training){
            grad=arena.get<B>(z);grad_tmp=arena.get<B>(z);
            grad_q=arena.get<B>(z*3);grad_raw=arena.get<B>(z*3);
        }
        if(split){
            pred0=arena.get<B>(z);
            read_state=arena.get<B>(z);
            size_t count=size_t(m)*stacked_kv.r;
            read_kv=arena.get<B>(count);
            if(training)dread_kv=arena.get<B>(count);
        }
        if(routing.experts){
            routes.shared=arena.get<char>(moe::shared_bytes(routing,m,d));
            moe::prepare(routes);
        }
        if(ple){
            joint=arena.get<B>(z);
            if(training)djoint=arena.get<B>(z);
        }
        if(c.reserved&2){
            anchor=arena.get<B>(z);
            if(training)anchor_grad=arena.get<float2>(z/2);
        }
        int depth=training?c.depth():1;
        states.resize(depth+1);
        for(int i=0;i<=depth;i++){
            auto& u=states[i]; u.x=arena.get<B>(z);
            if(i==depth)break;
            u.a=arena.get<B>(z);u.raw=arena.get<B>((split&&i>=cut(c.loops)?1:3)*z);u.qkv=arena.get<B>(3*z);
            u.out=arena.get<B>(z);u.lse=arena.get<float>(m*h);
            u.y=arena.get<B>(z);u.b=arena.get<B>(z);
            if(c.reserved){u.gated=arena.get<B>(z);u.alpha=arena.get<B>(2*m*h);}
            const int width=routing.width*routing.top;
            u.expert_state=arena.get<char>(moe::state_bytes(routing,m,d));
            if(ple){
                u.gate_lex=arena.get<B>(m*STRIPE);u.value_lex=arena.get<B>(m*STRIPE);
            }
            u.pre=arena.get<B>(m*width);u.act=arena.get<B>(m*width);
        }
        CU(cudaGetLastError());
    }

    void init(int mode,const Model* origin=nullptr){
        if(!origin)TRY(dist_init());
        world=dist_world();rank=dist_rank();training=mode!=2;tuning=mode==3;
        fail_if(tuning&&world!=1,"post-training requires one device");
        out=env("CH_OUT");fail_if(out.empty(),"CH_OUT required");
        resume=env("CH_RESUME",out.c_str());
        if(rank==0)fs::create_directories(out);
        production=mode==4||mode==5;
        if(origin){
            fail_if(training||!origin->training||origin->world!=1,"invalid snapshot context");
            c=origin->c;routing=origin->routing;recurrence=origin->recurrence;
            ple=origin->ple;split=origin->split;lexical=origin->lexical;sense_cfg=origin->sense_cfg;
        }else if(mode==0||mode==4){configure();if(production)c.seconds=0;}
        else {
            string path=reading()+"/model";
            std::ifstream f(path,std::ios::binary);
            uint64_t tag=0;f.read((char*)&tag,sizeof(tag));f.read((char*)&c,sizeof(c));
            if(tag&0x2000ULL){
                tag&=~0x2000ULL;
                f.read((char*)&routing,sizeof(routing));
                fail_if(!routing.experts||!routing.valid(),"invalid sparse geometry");
            }
            if(training)fail_if(routing.experts!=en("CH_EXPERTS",routing.experts,0,16)||
                (routing.experts&&(routing.width!=en("CH_MOE_WIDTH",routing.width,64,4096)||
                 routing.top!=en("CH_MOE_K",routing.top,1,2)||
                 routing.every!=en("CH_MOE_EVERY",routing.every,1,48))),"sparse resume settings differ");
            recurrence=int((tag>>10)&3);tag&=~0xc00ULL;
            fail_if(recurrence>2||(training&&en("CH_HSEQ",recurrence,0,2)!=recurrence),"invalid recurrent mode");
            ple=tag&0x1000ULL;tag&=~0x1000ULL;
            if(training)fail_if(ple!=en("CH_PLE",ple,0,1),"lexical gates differ");
            bool has_sense=(tag&0x4000ULL)!=0; tag&=~0x4000ULL;
            bool has_lex=(tag & 0x100ULL)!=0;
            tag&=~0x100ULL;
            split=tag==0x4348525953530004ULL;
            fail_if(!f||(!split&&tag!=0x4348525953000004ULL),"missing or incompatible V3 model: "+path);
            if(has_lex){
                f.read((char*)&lexical,sizeof(lexical));
                fail_if(!f||lexical.bits<4||lexical.bits>25,"invalid lexical table");
            }
            if(has_sense){
                f.read((char*)&sense_cfg,sizeof(sense_cfg));
                fail_if(!f||sense_cfg.bits<19||sense_cfg.bits>21,"invalid sense memory");
            }
            int slots=has_sense?1<<(sense_cfg.bits-16):0;
            if(training)fail_if(slots!=en("CH_SENSE",slots,0,32)||
                sense_cfg.lr!=ef("CH_SENSE_LR",sense_cfg.lr,0,2)||
                sense_cfg.gain!=ef("CH_SENSE_GAIN",sense_cfg.gain,0,2),"sense resume settings differ");
            if(training)fail_if(lexical.bits!=en("CH_LEX_BITS",lexical.bits,0,25)||
                lexical.lr!=ef("CH_LEX_LR",lexical.lr,0,2)||lexical.wd!=ef("CH_LEX_WD",lexical.wd,0,1)||
                lexical.gain!=ef("CH_LEX_GAIN",lexical.gain,0,2),"lexical resume settings differ");
            // Time-budget snapshots and full-corpus endpoints cannot be interchanged.
            if(c.seconds==0)fail_if(mode==1||!env("CH_AT").empty(),"expected a corpus endpoint");
            else fail_if(production||c.seconds!=en("CH_SECONDS",300,1,31536000),"horizon mismatch");
            if(training)fail_if(c.bag!=en("V3_BAG",8,1,8),"resume bag size differs");
        }
        fail_if(production&&(world!=1||c.bag!=1||c.loops!=1),"corpus pretraining requires one GPU and individual tokens");
        fail_if(c.reserved!=0&&c.reserved!=1&&c.reserved!=3,"unknown relay mode");
        fail_if(c.reserved&&(c.loops!=1||split||c.hd!=64||c.d%256),"relay requires independent 64-channel heads and one stream");
        fail_if(c.pointer!=-1,"unsupported output layer");
        fail_if(c.l<2||c.l>48||c.d<128||c.d>1024||c.ff<=0||c.ff>8192||c.d%64||c.ff%64||
                (c.hd!=64&&c.hd!=128)||c.d%c.hd||c.begin<0||c.end<=c.begin||c.end>c.l||
                c.loops<1||c.loops>4||bucket(c.bag)!=c.bag||c.bag>8,"bad geometry");
        fail_if(!routing.valid()||routing.every!=1,"V3 requires routed feed-forward layers");
        fail_if(split&&c.loops>1&&c.begin<c.l/2&&c.end>c.l/2,"a loop cannot cross the prediction boundary");
        if(training)inner=en("CH_INNER",1,1,8);
        fail_if(inner&(inner-1),"CH_INNER must be 1, 2, 4 or 8");
        rows=en("CH_ROWS",std::min(8,128/world),1,32);
        const int group_rows=128/(world*inner);
        if(world>1&&rows>group_rows){
            if(!rank)fprintf(stderr,"Adjusting per-rank microbatch to %d rows for CH_INNER=%d\n",group_rows,inner);
            rows=group_rows;
        }
        fail_if(group_rows%rows,"a dense update must contain whole microbatches on each rank");
        n=rows*SEQ;local=GLOBAL/world;micros=local/n;
        cap=training?n:16384;
        weighted=en("CH_HARMONIC",1,0,1);
        smooth=en("CH_SMOOTH",0,0,3);
        optimizer=en("CH_OPT",V3_NORMUON,0,2);
        graph_on=en("CH_GRAPH",1,0,1);
        cache.enabled=!training&&en("CH_KV",1,0,1);
        profile=en("CH_PROFILE",0,0,1);
        lr=ef("CH_LR",.001f,.000001f,.05f);
        emb_lr=ef("CH_EMBED_LR",.12f,.00001f,2);
        head_lr=ef("CH_HEAD_LR",.008f,.00001f,.2f);
        clip=ef("CH_CLIP",.5f,0,50);
        wd=ef("CH_WD",1.2f,0,20);
        bag_factor=ef("CH_BAG_K",2.25f,1,8);
        shortlist=en("CH_K",12288,1024,VOC);
        full_start=ef("CH_FULL_START",.85f,.1f,1);
        if(tuning)optimizer=V3_ADAM_ONLY;
        CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
        prof.s=s;
        size_t all;CU(cudaMemGetInfo(&free_initial,&all));
        blas.init(arena,s);init_vars();allocate();
        if(lexical.bits){
            lex=lex_create(lexical,c.d,GLOBAL,cap,training,s);
            fail_if(!lex,"lexical table initialization");arena.bytes+=lex_bytes(lex);
        }
        if(routing.experts){
            int e=routing.experts,ff=routing.width,affected=c.l/routing.every;
            fprintf(stderr,"Sparse FFN %d/%d layers: top %d/%d width %d; FFN coefficients per routed layer=%lld active=%lld (router %d)\n",
                    affected,c.l,routing.top,e,ff,2LL*e*ff*c.d,2LL*routing.top*ff*c.d,e*(c.d+1));
        }
        if(sense_cfg.bits){
            sense=lex_create(sense_cfg,128,GLOBAL,cap,training,s,true);
            fail_if(!sense,"sense memory initialization");arena.bytes+=lex_bytes(sense);
            logits_s=arena.get<B>(cap*route.r);read_s=arena.get<B>(cap*128);
            if(training){dlogits_s=arena.get<B>(cap*route.r);dread_s=arena.get<B>(cap*128);}
        }
        if(training){
            int level=en("CH_FP4",0,0,3);
            fail_if(level!=0&&level!=3,"Use BF16 or NVFP4 for the wide projections");
            if(level){
                auto make=[&](const Mat& w,float gain){
                    auto* q=fp4_create(n,w.r,w.c,gain,256.f);
                    fail_if(!q,fp4_error());arena.bytes+=fp4_bytes(q);return q;
                };
                for(auto& l:layers){
                    if(level>=3&&l.qkv.r==3*c.d)l.qkv4=make(l.qkv,32.f);
                }
                // Leave square predictor Q in BF16. Quantize the wide stacked K/V map.
                if(level>=3&&split)kv4=make(stacked_kv,32.f);
                fprintf(stderr,"NVFP4 level=%d (QKV and stacked KV), BF16 backward and routed experts\n",level);
            }
            if(tuning)return;
            string path=env("CH_DATA","data/v4");
            data=v3_data_open(path.c_str(),rank,world,rows);
            fail_if(!data,"training loader: "+path);
        }
        TRY(dist_sync(s));
        fprintf(stderr,"V3 rank %d/%d %dL x %dd f%d h%d loops%d parameters=%zu activation/param pool=%.1f MiB\n",
            rank,world,c.l,c.d,c.ff,c.heads(),c.loops,params(),double(arena.bytes)/1048576);
    }
    Attention* plan(){
        auto key=std::make_tuple(n,nseq,maxseq);
        Attention*& a=plans[key];
        if(!a){
            a=attention_create(n,nseq,maxseq,c.heads(),c.heads(),c.hd,c.sharp/std::sqrt(float(c.hd)),s);
            fail_if(!a,"attention plan creation failed");
        }
        return a;
    }
    int depth() const{return c.l+(passes-1)*(c.end-c.begin);}
    int index(int i) const {
        if(i<c.begin)return i;
        int len=c.end-c.begin;
        if(i>=c.begin+len*passes)return i-len*(passes-1);
        return c.begin+(i-c.begin)%len;
    }
    // Select by parameter index, so repeated visits share the same mixer.
    // Every cross-attention reader and the final layer retain full attention.
    bool recurrent(int i)const{
        int j=index(i);
        return recurrence&&j%2==0&&j<(split?c.l/2:c.l-1);
    }
    bool boundary(int i)const{
        return i>=c.end&&i<c.begin+passes*(c.end-c.begin)&&index(i)==c.begin;
    }
    void forward(Attention* a,kv::Mode mode=kv::Off){
        int d=c.d,z=n*d;
        const bool append=mode==kv::Append;
        auto linear=[&](const Mat& w,const B* x,B* y){
            if(mode!=kv::Off&&(n<=128 || (w.c>1152 && n<=1024)))kv::project(s,w,x,y,n);else blas.lin(n,w,x,y);
        };
        const int* ids=append?cache.device->tail+2:x;
        const int* indices=append?&cache.device->last:pos;
        // Lexical features use only the last three IDs. Place the new token in
        // row two; the first two rows are history, with no residual reads.
        B* origin=states.front().x+(append&&lex?2*d:0);
        B* xi=origin;
        embed<false><<<blocks(z/2),256,0,s>>>(ids,n,stride,d,emb.w,xi,nullptr,nullptr,c.power);
        prof.mark("embed");
        if(lex){
            if(append)TRY(lex_add(lex,cache.device->tail,cache.device->pos,3,1,states.front().x));
            else TRY(lex_add(lex,x,pos,n,stride,xi));
            prof.mark("lexical");
        }
        drop(origin,origin,0,feature_drop);
        if(ple)rms(s,n,d,origin,joint);
        int ai=0,ri=0;
        for(int i=0;i<depth();i++){
            Layer& l=layers[index(i)];
            Hidden& u=states[training?i:0];
            B* xo=states[training?i+1:1].x;
            const bool pred=split&&i>=cut(passes);
            if(pred&&i==cut(passes)){
                // The only path from state to prediction is causal cross-attention.
                rms(s,n,d,xi,read_state);
                if(kv4){TRY(fp4_forward(kv4,read_state,read_kv,s));}
                else linear(stacked_kv,read_state,read_kv);
                embed<false><<<blocks(z/2),256,0,s>>>(ids,n,stride,d,pred_emb.w,pred0,nullptr,nullptr,c.power);
                drop(pred0,pred0,1,feature_drop);
                xi=pred0;
            }
            if(boundary(i)&&c.skip)add_b<<<blocks(z/2),256,0,s>>>(xi,pred?pred0:origin,xi,z,c.skip);
            rms(s,n,d,xi,u.a);
            if(c.reserved)blas.lin(n,l.relay,u.a,u.alpha);
            if(l.qkv4){TRY(fp4_forward(l.qkv4,u.a,u.raw,s));}
            else linear(l.qkv,u.a,u.raw);
            if(recurrent(i)){
                prof.mark("qkv");
                auto* state=(append||mode==kv::Prefill)?cache.state+ri*(d/2):nullptr;
                auto* sums=state?cache.summary+ri*blocks(cache.capacity,hseq::T)*(d/2):nullptr;
                if(append)kv::carry<<<blocks(d/2),256,0,s>>>(u.raw,indices,state,state,sums,u.out,d/2,recurrence==1);
                else {
                    hseq::run(s,u.raw,pos,n,d,u.qkv,u.out,recurrence==1);
                    if(state&&n>hseq::T)CU(cudaMemcpyAsync(sums,u.qkv+2*z,size_t(blocks(n,hseq::T))*d*8,cudaMemcpyDeviceToDevice,s));
                    if(state)kv::carry<<<blocks(d/2),256,0,s>>>(u.raw+3*(n-1)*d,pos+n-1,
                        reinterpret_cast<float2*>(u.qkv)+(n-1)*(d/2),state,sums,nullptr,d/2,recurrence==1);
                }
                ++ri;
                prof.mark("recurrent");
            }else{
                const int offset=(index(i)-c.l/2)*2*d;
                qkv(s,n,d,c.hd,u.raw,nullptr,indices,rope,u.qkv,
                    pred?read_kv+offset:nullptr,nullptr,c.l-c.l/2);
                prof.mark("qkv");
                if(anchor&&i==anchor_layer())CU(cudaMemcpyAsync(anchor,u.qkv+2*z,z*sizeof(B),cudaMemcpyDeviceToDevice,s));
                if(reuse(i))iris::blend<false><<<blocks(n*c.heads(),8),256,0,s>>>(n*c.heads(),c.heads(),u.alpha,anchor,u.raw,u.qkv+2*z,nullptr);
                if(append){
                    B* k=cache.keys(ai,d), *v=cache.values(ai,d);
                    kv::write_row<<<blocks(d/4),256,0,s>>>(u.qkv+z,k,v,indices,d);
                    const float scale=c.sharp/std::sqrt(float(c.hd));
                    if(c.hd==64)kv::attend<64,128>(s,u.qkv,k,v,u.out,temp,d,cache.capacity,indices,scale);
                    else kv::attend<128,32>(s,u.qkv,k,v,u.out,temp,d,cache.capacity,indices,scale);
                }else{
                    if(mode==kv::Prefill){
                        CU(cudaMemcpyAsync(cache.keys(ai,d),u.qkv+z,z*sizeof(B),cudaMemcpyDeviceToDevice,s));
                        CU(cudaMemcpyAsync(cache.values(ai,d),u.qkv+2*z,z*sizeof(B),cudaMemcpyDeviceToDevice,s));
                    }
                    TRY(attention_fwd(a,cu,u.qkv,u.qkv+z,u.qkv+2*z,u.out,u.lse));
                }
                prof.mark("attention");
                ++ai;
            }
            if(c.reserved)iris::gate<false><<<blocks(n*c.heads(),8),256,0,s>>>(n*c.heads(),c.heads(),l.relay.r,u.alpha,u.out,u.gated);
            linear(l.o,c.reserved?u.gated:u.out,temp);
            drop(temp,temp,2+2*i,residual_drop);
            add_b<<<blocks(z/2),256,0,s>>>(xi,temp,u.y,z);
            prof.mark("projection");
            rms(s,n,d,u.y,u.b);
            moe::forward(blas.h,s,routes,routing,n,d,l.sparse.args(),{u.expert_state,u.pre,u.act},u.b,temp,training);
            drop(temp,temp,3+2*i,residual_drop);
            add_b<<<blocks(z/2),256,0,s>>>(u.y,temp,xo,z);
            prof.mark("ff");
            if(ple){
                linear(l.gate_lex,u.b,u.gate_lex);
                lexical_residual<false><<<blocks(n*STRIPE),256,0,s>>>(n,d,index(i)*STRIPE%d,joint,u.gate_lex,u.value_lex);
                linear(l.out_lex,u.value_lex,temp);
                add_b<<<blocks(z/2),256,0,s>>>(xo,temp,xo,z);
                prof.mark("lex_gates");
            }
            if(sense_here(i)){
                blas.lin(n,route,u.b,logits_s);
                TRY(sense_read(sense,ids,logits_s,n,stride,read_s));
                blas.lin(n,post,read_s,temp);
                add_b<<<blocks(z/2),256,0,s>>>(xo,temp,xo,z);
                prof.mark("sense");
            }
            xi=xo;
        }
        last_x=xi;
        rms(s,n,d,last_x,norm);
    }
    void backward(Attention* a){
        int d=c.d,z=n*d;
        rms(s,n,d,last_x,grad,grad);
        if(anchor_grad)CU(cudaMemsetAsync(anchor_grad,0,z*sizeof(float),s));
        if(ple)CU(cudaMemsetAsync(djoint,0,z*sizeof(B),s));
        if(passes>1&&c.skip)CU(cudaMemsetAsync(selected,0,z*sizeof(B),s));
        for(int i=depth()-1;i>=0;--i){
            Layer& l=layers[index(i)];
            Hidden& u=states[i];
            moe::backward(blas.h,s,routes,routing,n,d,l.sparse.args(),{u.expert_state,u.pre,u.act},u.b,branch_grad(3+2*i),grad_tmp,1.f/local);
            if(sense_here(i)){
                prof.mark("ff_back");
                blas.back(n,post,read_s,grad,dread_s);
                TRY(sense_backward(sense,dread_s,n,dlogits_s));
                blas.back(n,route,u.b,dlogits_s,temp);
                add_b<<<blocks(z/2),256,0,s>>>(grad_tmp,temp,grad_tmp,z);
                prof.mark("sense_back");
            }
            if(ple){
                prof.mark("ff_back");
                blas.back(n,l.out_lex,u.value_lex,grad,grad_q);
                lexical_residual<true><<<blocks(n*STRIPE),256,0,s>>>(n,d,index(i)*STRIPE%d,joint,u.gate_lex,grad_q,djoint);
                blas.back(n,l.gate_lex,u.b,grad_q,temp);
                add_b<<<blocks(z/2),256,0,s>>>(grad_tmp,temp,grad_tmp,z);
                prof.mark("lex_gates_back");
            }
            rms(s,n,d,u.y,grad,grad_tmp,grad);
            prof.mark("ff_back");
            blas.back(n,l.o,c.reserved?u.gated:u.out,branch_grad(2+2*i),grad_tmp);
            if(c.reserved)iris::gate<true><<<blocks(n*c.heads(),8),256,0,s>>>(n*c.heads(),c.heads(),l.relay.r,u.alpha,u.out,grad_tmp);
            prof.mark("projection_back");
            const bool pred=split&&i>=cut(passes);
            if(recurrent(i)){
                hseq::run(s,u.raw,pos,n,d,u.qkv,grad_raw,recurrence==1,grad_tmp);
                prof.mark("recurrent_back");
            }else{
                TRY(attention_bwd(a,cu,u.qkv,u.qkv+z,u.qkv+2*z,u.out,u.lse,grad_tmp,grad_q,grad_q+z,grad_q+2*z));
                if(reuse(i))iris::blend<true><<<blocks(n*c.heads(),8),256,0,s>>>(n*c.heads(),c.heads(),u.alpha,anchor,u.raw,grad_q+2*z,anchor_grad);
                if(anchor_grad&&i==anchor_layer())iris::source_grad<<<blocks(z/2),256,0,s>>>(z/2,grad_q+2*z,anchor_grad);
                prof.mark("attention_back");
                const int offset=(index(i)-c.l/2)*2*d;
                // A tied prediction layer reads the same K/V in each pass. The
                // last pass writes its slice; earlier passes add to that slice.
                const bool reused=i>=c.begin&&i<c.begin+(passes-1)*(c.end-c.begin);
                qkv(s,n,d,c.hd,u.raw,grad_q,pos,rope,grad_raw,pred?read_kv+offset:nullptr,
                    pred?dread_kv+offset:nullptr,c.l-c.l/2,reused);
            }
            blas.back(n,l.qkv,u.a,grad_raw,grad_tmp);
            if(c.reserved){
                blas.back(n,l.relay,u.a,u.alpha,grad_q);
                add_b<<<blocks(z/2),256,0,s>>>(grad_tmp,grad_q,grad_tmp,z);
            }
            const bool first=pred&&i==cut(passes);
            rms(s,n,d,first?pred0:u.x,grad,grad_tmp,grad);
            if(boundary(i)&&c.skip)add_b<<<blocks(z/2),256,0,s>>>(selected,grad,selected,z,c.skip);
            if(first){
                if(passes>1&&c.skip&&c.begin>=c.l/2)
                    add_b<<<blocks(z/2),256,0,s>>>(grad,selected,grad,z);
                drop(grad,grad,1,feature_drop);
                embed<true><<<blocks(z/2),256,0,s>>>(x,n,stride,d,pred_emb.w,nullptr,grad,pred_emb.grad,c.power);
                // GEMM reduces all per-layer K/V paths into the shared state.
                blas.back(n,stacked_kv,read_state,dread_kv,grad_tmp);
                rms(s,n,d,u.x,grad,grad_tmp);
            }
            prof.mark("qkv_back");
        }
        if(passes>1&&c.skip&&(!split||c.begin<c.l/2))add_b<<<blocks(z/2),256,0,s>>>(grad,selected,grad,z);
        if(ple)rms(s,n,d,states.front().x,grad,djoint,grad);
        drop(grad,grad,0,feature_drop);
        embed<true><<<blocks(z/2),256,0,s>>>(x,n,stride,d,emb.w,nullptr,grad,emb.grad,c.power);
        prof.mark("embed_back");
    }

    void predict(int k,int nr,bool exact){
        const int d=c.d;
        B* h=norm;
        if(!training){
            gather_rows<<<blocks(nr*d/8),256,0,s>>>(norm,which,selected,nr,d);
            h=selected;
        }
        const bool mix=stride==1;
        if(mix){
            pointer.forward(blas,s,norm,n,x,pos,training?nullptr:which,y,nr,exact,
                                           mem_id,mem_p,mem_target,prior);
            gate_fwd<<<blocks(nr,8),256,0,s>>>(h,gate.master,prior,gates,nr,d,c.bias);
        }
        prof.mark("lookup");
        Head p{};
        p.n=nr;p.d=d;p.v=VOC;p.k=k;p.s=stride;
        p.h=h;p.w=decoder.w;p.y=y;
        p.weight=(tuning||(training&&weighted&&stride>1))?weights:nullptr;
        p.candidates=k==VOC?nullptr:cand;
        if(mix){
            p.gate=gates;p.memory=mem_target;p.mem_ids=mem_id;p.mem_probs=mem_p;
            p.r=exact?localcp::W:1;
            p.dgate=training?dg:nullptr;
        }
        p.scale=1.f/local;p.loss=loss;
        if(training){p.dh=grad;p.dw=decoder.grad;}
        if(exact)p.top1=top;
        TRY(head(blas.h,s,p,hw));
        if(exact)answer_hits<<<blocks(nr),256,0,s>>>(loss,top,y,nr);
        prof.mark("readout");
        if(training){
            sum_loss<<<blocks(n),256,0,s>>>(loss,metric,n,1.f/local);
            if(mix)gate_back<<<dim3(blocks(d+1,128),256),128,0,s>>>(h,gate.master,dg,grad,gate.grad,n,d);
            if(mix)pointer.backward(blas,s,norm,n,x,y,mem_target,gates,dg,p.scale,grad_tmp,grad,tuning?weights:nullptr);
        }
    }
    void begin(int st,int ph,int window,double pr,double mult){
        fail_if(!training||pr<0||pr>=1,"invalid training mode");
        step=st;progress=pr;phase=ph;
        passes=pr<c.loop_start?1:c.loops;
        prof.enabled=profile&&(step==5||step==12||step==18||step%50==25);
        prof.start();
        sub=0;ticks=groups_at(st,inner);
        const long long first=dense_before(st,inner);
        fail_if(first+ticks>INT32_MAX,"dense optimizer clock exhausted");
        clock_h[0]={float(mult),float(pr),1.f,st+1};
        for(int i=1;i<=ticks;i++)
            clock_h[i]={float(mult),float(pr),float(ticks),int(first+i),ticks};
        CU(cudaMemcpyAsync(clock_d,clock_h.data(),(ticks+1)*sizeof(V3OptStep),cudaMemcpyHostToDevice,s));
        CU(cudaMemsetAsync(metric,0,sizeof(measured),s));
        double hide=(smooth&1)?std::clamp((pr-.42)/.40,0.,1.):0.;
        v3_tag_dropout(data,hide);
        if(v3_data_begin(data,st,ph,window,weighted,ticks))
            throw std::runtime_error(v3_data_error(data));
        repack();
        stride=v3_data_stride(data);
        fail_if((ph==0?c.bag:1)!=stride,"unexpected data width");
    }
    void repack(){
        for(auto& l:layers){
            if(l.qkv4)TRY(fp4_prepare(l.qkv4,l.qkv.w,s));
        }
        if(kv4)TRY(fp4_prepare(kv4,stacked_kv.w,s));
    }

    template<class Work> void dispatch(std::array<int,7> key,Work body){
        if(!graph_on||prof.enabled||graphs.size()>160){body();return;}
        auto& exe=graphs[key];
        if(!exe){
            CU(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
            cudaGraph_t g=nullptr;
            try{body();}
            catch(...){cudaStreamEndCapture(s,&g);if(g)cudaGraphDestroy(g);throw;}
            CU(cudaStreamEndCapture(s,&g));
            CU(cudaGraphInstantiateWithFlags(&exe,g,0));
            CU(cudaGraphDestroy(g));
        }
        CU(cudaGraphLaunch(exe,s));
    }
    void micro(int i){
        nseq=v3_data_next(data,x,y,pos,cu,weighted?weights:nullptr,s);
        fail_if(nseq<1,"load: "+string(v3_data_error(data)?v3_data_error(data):"unknown"));
        maxseq=v3_data_maxlen(data);
        int k=VOC;
        // Spread categorical changes across successive microbatches rather than
        // flipping the denominator on every sample at the same time.
        double head_clock=progress;
        if((smooth&2)&&stride==1){
            int total_micros=world*micros;
            int group=micros/ticks;
            int logical=(i/group*world+rank)*group+i%group;
            double u=double(((logical*7+step*5LL)%total_micros+.5))/total_micros;
            head_clock+=.18*(u-.5);
        }
        if(head_clock<full_start&&shortlist<VOC){
            int count=shortlist*(stride>1?bag_factor:1.f)*(head_clock>=.495?2:1);
            if(count<VOC)k=v3_data_candidates(data,cand,count,s);
            fail_if(k<=0||k>VOC,"candidate selection");
        }
        prof.mark("loader");
        Attention* a=plan();
        if(feature_drop||residual_drop)CU(cudaMemsetAsync(micro_id,world*i+rank,sizeof(unsigned),s));
        dispatch({0,n,nseq,maxseq,stride,k,passes},[&](){
            if(production)count_text<<<blocks(n),256,0,s>>>(y,n,metric+2);
            forward(a);predict(k,n,false);backward(a);
        });
        if(sense){TRY(lex_record(sense,dread_s,i*n,n,ticks));prof.mark("sense_back");}
        if(lex){TRY(lex_record(lex,grad,i*n,n,ticks));prof.mark("lexical_back");}
        after_micro(i);
        CU(cudaGetLastError());
    }

    void after_micro(int i){
        if((i+1)%(micros/ticks)==0)dense_tick();
    }
    void dense_tick(){
        fail_if(++sub>ticks,"unexpected extra dense tick");
        if(world>1)TRY(dist_average(acc,total,s));
        prof.mark("reduce");
        // The graph must bind this substep's device clock. scale=ticks
        // converts the accumulated 1/local gradients into a subbatch mean.
        dispatch({1,sub,0,0,0,0,0},[&](){
            TRY(v3opt_step(opt,clock_d+sub));
            peak_norm<<<1,1,0,s>>>(metric+1,v3opt_grad_norm(opt));
        });
        if(sub<ticks)repack(); // the next forward must use the newly updated FP4 matrices
        prof.mark("optimizer");
    }

    void finish(double* info){
        fail_if(sub!=ticks,"incomplete dense step");
        if(world>1)TRY(dist_average(metric,1,s));
        // Lexical gradients already sum to the outer local mean. They see
        // one slow tick, unit scale and the largest dense norm for clipping.
        if(sense){TRY(lex_step(sense,clock_d,metric+1,clip,ticks));prof.mark("sense_update");}
        if(lex){TRY(lex_step(lex,clock_d,metric+1,clip,ticks));prof.mark("lexical_update");}

        if(tsa<7&&progress>=1.-(7-tsa)*.0107){
            blend_w<<<blocks(total),256,0,s>>>(avg,master,total,1.f,1.f);
            tsa++;
        }
        CU(cudaMemcpyAsync(measured,metric,sizeof(measured),cudaMemcpyDeviceToHost,s));
        prof.mark("finalize");
        TRY(dist_sync(s));
        if(world>1)TRY(dist_barrier());
        if(!(std::isfinite(measured[0])&&std::isfinite(measured[1]))){
            fprintf(stderr,"step %d loss %g norm %g\n",step,measured[0],measured[1]);
            throw std::runtime_error("non-finite update");
        }
        prof.report(step);
        if(step<3||step%10==0||peak==0){
            size_t free,all;
            CU(cudaMemGetInfo(&free,&all));peak=std::max(peak,all-free);
        }
        info[0]=measured[0];info[1]=measured[1];info[2]=peak/1e9;
        info[3]=params();info[4]=production?measured[2]:GLOBAL*stride;
    }
    void write_device(std::ofstream& f,const float* p){
        vector<float> host(total);
        CU(cudaMemcpy(host.data(),p,total*4,cudaMemcpyDeviceToHost));
        f.write((char*)host.data(),total*4);
    }
    void read_device(std::ifstream& f,float* p){
        vector<float> host(total);f.read((char*)host.data(),total*4);
        fail_if(!f,"truncated checkpoint");
        // Stream-order with the nonblocking BF16 cast. Pageable synchronous
        // H2D can return after staging while device DMA is still in flight.
        CU(cudaMemcpyAsync(p,host.data(),total*4,cudaMemcpyHostToDevice,s));
        CU(cudaStreamSynchronize(s));
    }
    std::array<double,17> update_recipe() const {
        return {double(rows),double(optimizer),double(weighted),double(shortlist),
                lr,emb_lr,head_lr,clip,wd,bag_factor,full_start,ef("CH_GATE_LR",.002f,0,1),
                double(en("CH_FP4",0,0,3)),double(micros),double(smooth),feature_drop,residual_drop};
    }
    string reading()const{
        if(tuning)return resume;
        if(training)return resume+"/resume";
        const auto at=env("CH_AT","");
        return at.empty()?resume+"/final":resume+"/at-"+at;
    }
    int scored_passes()const{
        if(c.seconds==0)return c.loops;
        int target=en("CH_AT",c.seconds,1,c.seconds);
        return target<double(c.seconds)*c.loop_start?1:c.loops;
    }
    void save(bool final,const uint64_t* counts){
        TRY(dist_sync(s));
        if(rank==0){
            string dst=out+(final?"/final":"/resume");
            if(final&&!tuning&&c.seconds==3600){
                int horizon=0;
                for(int h:{300,900,1800,3600})
                    if(counts[4]<uint64_t(h)*1000000000&&counts[1]>=uint64_t(h)*1000000000)horizon=h;
                fail_if(!horizon||(horizon<3600&&tsa),"expected an unmodified midpoint or the terminal model");
                dst=out+"/at-"+std::to_string(horizon);
            }
            string dir=dst+".partial."+std::to_string(getpid());
            fail_if(final&&fs::exists(dst),"refusing to replace final checkpoint");
            fail_if(!fs::create_directory(dir),"checkpoint staging directory exists");
            std::ofstream f(dir+"/model",std::ios::binary);
            f.exceptions(std::ios::badbit|std::ios::failbit);
            uint64_t tag=split?0x4348525953530004ULL:0x4348525953000004ULL;
            if(routing.experts)tag|=0x2000ULL;
            if(lex)tag|=0x100ULL;
            if(ple)tag|=0x1000ULL;
            if(sense)tag|=0x4000ULL;
            tag|=uint64_t(recurrence)<<10;
            f.write((char*)&tag,8);f.write((char*)&c,sizeof(c));
            if(routing.experts)f.write((char*)&routing,sizeof(routing));
            if(lex)f.write((char*)&lexical,sizeof(lexical));
            if(sense)f.write((char*)&sense_cfg,sizeof(sense_cfg));
            f.write((const char*)counts,40);f.write((char*)&world,4);f.write((char*)&tsa,4);
            if(final&&tsa){
                float t=.5f/(tsa+1);
                blend_w<<<blocks(total),256,0,s>>>(master,avg,total,.5f+t,t);
                CU(cudaStreamSynchronize(s));
            }
            write_device(f,master);

            if(!final){
                auto recipe=update_recipe();
                f.write((char*)recipe.data(),sizeof(recipe));
                if(inner>1)f.write((char*)&inner,sizeof(inner));
                write_device(f,avg);
                vector<char> tmp(v3opt_bytes(opt));TRY(v3opt_save(opt,tmp.data(),tmp.size()));
                f.write(tmp.data(),tmp.size());
                TRY(v3_data_save(data,(dir+"/sampler").c_str()));
            }
            f.close();
            if(sense)TRY(lex_save(sense,(dir+"/sense").c_str(),final,counts[0]));
            if(lex)TRY(lex_save(lex,(dir+"/lexical").c_str(),final,counts[0]));
            if(!final&&fs::exists(dst)){
                fail_if(!fs::is_regular_file(dst+"/sampler")||fs::is_symlink(dst),"unsafe resume location");
                fs::rename(dst,dir+".old");
                fs::rename(dir,dst);
                fs::remove_all(dir+".old");
            }else fs::rename(dir,dst);
        }
        TRY(dist_barrier());
    }
    void restore(uint64_t* counts){
        cache.prefix.clear();
        invalidate_append_graph();
        string dir=reading();
        std::ifstream f(dir+"/model",std::ios::binary);
        f.exceptions(std::ios::badbit|std::ios::failbit);
        f.seekg(8+sizeof(c)+(routing.experts?sizeof(routing):0)+(lex?sizeof(lexical):0)+(sense?sizeof(sense_cfg):0));
        int prior_world=0;
        f.read((char*)counts,40);f.read((char*)&prior_world,4);f.read((char*)&tsa,4);
        fail_if(training&&world!=prior_world,"resume world size mismatch");
        read_device(f,master);
        cast_w<<<blocks(total),256,0,s>>>(wt,master,total);
        if(tuning)tsa=0;
        if(training&&!tuning){
            auto expected=update_recipe(),saved=expected;
            f.read((char*)saved.data(),sizeof(saved));
            fail_if(saved!=expected,"optimizer or sampling recipe differs from checkpoint");
            // The original one-tick layout has no extra field. Use payload
            // length, then check the rate, before loading moments.
            const auto remaining=fs::file_size(dir+"/model")-size_t(f.tellg());
            fail_if(remaining!=total*4+v3opt_bytes(opt)+(inner>1?sizeof(inner):0),
                    "optimizer state size or CH_INNER differs");
            if(inner>1){
                int saved_inner=0;f.read((char*)&saved_inner,sizeof(saved_inner));
                fail_if(inner!=saved_inner,"CH_INNER differs from checkpoint");
            }
            read_device(f,avg);
            vector<char> tmp(v3opt_bytes(opt));f.read(tmp.data(),tmp.size());
            TRY(v3opt_load(opt,tmp.data(),tmp.size()));
            TRY(v3_data_load(data,(dir+"/sampler").c_str()));
            fail_if(v3_data_step(data)!=int(counts[0]),"sampler step differs from optimizer step");
        }
        fail_if(f.peek()!=std::char_traits<char>::eof(),"trailing checkpoint bytes");
        if(sense)TRY(lex_load(sense,(dir+"/sense").c_str(),counts[0],tuning));
        if(lex)TRY(lex_load(lex,(dir+"/lexical").c_str(),counts[0],tuning));
        TRY(dist_sync(s));
    }

    int evaluate_block(const uint16_t* tokens,int nt,const int* bounds,int count,
                       const int* indices,const uint16_t* ids,int nr,bool exact,float* scores){
        cache.prefix.clear();
        fail_if(training||nt>cap||nr>cap||nr<1||count<1||count>nt||nt<1||
                bounds[0]!=0||bounds[count]!=nt,"invalid evaluation packet");
        n=blocks(nt,128)*128;
        nseq=bucket(count+int(n>nt));
        fail_if(nseq>cap,"too many sequences");
        vector<int> limits(nseq+1,n),positions(n),words(n),labels(nr);
        std::copy_n(bounds,count+1,limits.data());
        int longest=n-nt;
        for(int r=0;r<count;r++){
            int a=bounds[r],b=bounds[r+1];
            fail_if(b<=a||b>nt,"invalid document");
            longest=std::max(longest,b-a);
            for(int j=a;j<b;j++){positions[j]=j-a;words[j]=tokens[j];}
        }
        for(int i=0;i<nr;i++){
            fail_if(indices[i]<0||indices[i]>=nt,"bad evaluation row");
            labels[i]=ids[i];
        }
        maxseq=bucket(longest,64);
        stride=1;passes=scored_passes();
        CU(cudaMemcpyAsync(x,words.data(),n*4,cudaMemcpyHostToDevice,s));
        CU(cudaMemcpyAsync(y,labels.data(),nr*4,cudaMemcpyHostToDevice,s));
        CU(cudaMemcpyAsync(which,indices,nr*4,cudaMemcpyHostToDevice,s));
        CU(cudaMemcpyAsync(pos,positions.data(),n*4,cudaMemcpyHostToDevice,s));
        CU(cudaMemcpyAsync(cu,limits.data(),(nseq+1)*4,cudaMemcpyHostToDevice,s));
        auto* a=plan();
        dispatch({2,n,nseq,maxseq,0,0,0},[&](){forward(a);});
        predict(VOC,nr,exact);
        CU(cudaMemcpyAsync(scores,loss,nr*4,cudaMemcpyDeviceToHost,s));
        CU(cudaStreamSynchronize(s));
        return 0;
    }

    void read_distribution(const B* hidden,bool append){
        blas.lin(1,decoder,hidden,temp);
        kv::copy_pointer(pointer,s,hidden,c.d,n,append,x,pos,which,mem_id,mem_p,prior);
        gate_fwd<<<1,32,0,s>>>(hidden,gate.master,prior,gates,1,c.d,c.bias);
        auto* result=reinterpret_cast<float*>(hw);
        decode_norm<<<1,256,0,s>>>(temp,loss);
        decode_logp<<<VOC/256,256,0,s>>>(temp,loss,mem_id,mem_p,gates,localcp::W,result);
    }

    void invalidate_append_graph(){
        auto g=graphs.find({3,0,0,0,0,0,0});
        if(g==graphs.end())return;
        if(g->second)CU(cudaGraphExecDestroy(g->second));
        graphs.erase(g);
    }

    void logits(const int* tokens,int nt,float* scores){
        fail_if(training||nt<1||nt>cap||!tokens||!scores,"interactive prompt length");
        int start=0;
        for(int i=0;i<nt;i++){
            fail_if(unsigned(tokens[i])>=VOC,"invalid token ID");
            if(tokens[i]==0)start=i;
        }
        // Mask packed documents exactly as during training. Discard state
        // after truncation, edits, a new document, or any discontinuity.
        nt-=start;tokens+=start;
        auto& prefix=cache.prefix;
        const bool append=cache.enabled&&cache.start==start&&!prefix.empty()&&nt==int(prefix.size())+1&&
                          !memcmp(tokens,prefix.data(),prefix.size()*sizeof(int));
        if(!append)prefix.clear();
        const std::array<int,7> key={3,0,0,0,0,0,0};
        nseq=1;stride=1;passes=scored_passes();
        if(cache.enabled&&cache.capacity<nt){
            invalidate_append_graph();
            int recurrent_slots=0;
            for(int i=0;i<depth();++i)recurrent_slots+=int(recurrent(i));
            cache.reserve(nt,depth()-recurrent_slots,recurrent_slots,c.d,arena,s);
        }
        // Mark unfinished work invalid until the result transfer succeeds.
        prefix.clear();
        if(append){
            n=1;maxseq=cap;
            kv::Step step{nt-1,
                          {nt>=3?tokens[nt-3]:0,tokens[nt-2],tokens[nt-1]},
                          {0,0,std::min(2,nt-1)}};
            CU(cudaMemcpyAsync(cache.device,&step,sizeof(step),cudaMemcpyHostToDevice,s));
            auto* a=plan();
            dispatch(key,[&]{
                kv::stage<<<1,1,0,s>>>(cache.device,x,pos,which);
                forward(a,kv::Append);
                read_distribution(norm,true);
            });
        }else{
            n=nt;maxseq=bucket(nt,64);
            int limits[2]={0,n},last=n-1;
            vector<int> positions(n);for(int i=0;i<n;i++)positions[i]=i;
            CU(cudaMemcpyAsync(x,tokens,n*4,cudaMemcpyHostToDevice,s));
            CU(cudaMemcpyAsync(pos,positions.data(),n*4,cudaMemcpyHostToDevice,s));
            CU(cudaMemcpyAsync(cu,limits,8,cudaMemcpyHostToDevice,s));
            CU(cudaMemcpyAsync(which,&last,4,cudaMemcpyHostToDevice,s));
            forward(plan(),cache.enabled?kv::Prefill:kv::Recompute);
            read_distribution(norm+last*c.d,false);
        }
        CU(cudaMemcpyAsync(scores,hw,VOC*4,cudaMemcpyDeviceToHost,s));
        CU(cudaStreamSynchronize(s));
        if(cache.enabled){prefix.assign(tokens,tokens+nt);cache.start=start;}
    }
    void evaluate(){
        fail_if(training||world!=1,"evaluate one saved checkpoint on one device");
        auto fn=+[](void* m,const uint16_t* tokens,int n,const int* bounds,int count,
                    const int* rows,const uint16_t* ids,int nr,bool exact,float* scores){
            return static_cast<Model*>(m)->evaluate_block(tokens,n,bounds,count,rows,ids,nr,exact,scores);
        };
        double values[6];
        TRY(run_eval(env("CH_EVAL","data/eval.bin").c_str(),fn,this,values));
        for(auto v:values)fail_if(!std::isfinite(v),"non-finite score");
        std::ofstream f(out+"/scores.tmp");f.exceptions(std::ios::failbit|std::ios::badbit);
        f.precision(17);
        for(int i=0;i<6;i++)f<<values[i]<<(i==5?'\n':'\t');
        f.close();
        fs::rename(out+"/scores.tmp",out+"/scores");
        fprintf(stderr,"Final validation %.9f BPB, all six measurements complete\n",values[0]);
    }
    ~Model(){
        if(s)cudaStreamSynchronize(s);
        for(auto& p:graphs)if(p.second)cudaGraphExecDestroy(p.second);
        for(auto& p:plans)if(p.second)attention_destroy(p.second);
        for(auto& l:layers)fp4_destroy(l.qkv4);
        fp4_destroy(kv4);
        lex_destroy(sense);
        lex_destroy(lex);
        if(data)v3_data_close(data);
        if(opt)v3opt_destroy(opt);
        if(s)cudaStreamDestroy(s);
    }
};

static std::unique_ptr<Model> active, observer, decoder_snapshot;
static Model* observing=nullptr;
template<class F> int guarded(F fn) {
    try{fn();return 0;}catch(const std::exception& e){
        fprintf(stderr,"CUDA backend: %s\n",e.what());dist_abort();return -1;
    }
}
extern "C" {
int ch_init(int mode){return guarded([=]{active=std::make_unique<Model>();active->init(mode);});}
int ch_rank(){return active->rank;}
int ch_world(){return active->world;}
int ch_micros(){return active->micros;}
int ch_activation(int* state,size_t n){
    if((n!=3&&n!=4)||!state)return -1;
    if(n==4)state[3]=active->ticks;
    state[0]=active->passes;
    state[1]=active->c.begin+1;
    state[2]=active->c.end;
    return 0;
}
int ch_bag(){return active->c.bag;}
int ch_layers(){return active->c.l;}
double ch_lr(){return active->lr;}
uint64_t ch_params(){return active->params();}
uint64_t ch_clock(uint64_t ns){return dist_clock(ns);}
int ch_begin(int step,int ph,int w,double pr,double lr){return guarded([=]{active->begin(step,ph,w,pr,lr);});}
int ch_micro(int i){return guarded([=]{active->micro(i);});}
int ch_end(double* info,size_t n){return n!=5?-1:guarded([=]{active->finish(info);});}
int ch_checkpoint(int final,const uint64_t* x,size_t n){return n!=5?-1:guarded([=]{active->save(final,x);});}
int ch_restore(uint64_t* x,size_t n){return n!=5?-1:guarded([=]{active->restore(x);});}
int ch_logits(const int* tok,int n,float* scores){return guarded([=]{active->logits(tok,n,scores);});}
int ch_evaluate(){return guarded([]{active->evaluate();});}
int ch_close(){observing=nullptr;decoder_snapshot.reset();observer.reset();active.reset();return dist_close();}
}
#include "post.cuh"
