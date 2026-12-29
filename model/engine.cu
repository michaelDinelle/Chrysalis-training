// Blood owns the curriculum, clocks, checkpoints and evaluation policy.
// This translation unit owns one GPU and runs only the requested operation.
#include "feed.cuh"
#include "balance.cuh"
#include "checkpoint.cuh"
#include "recovery.h"
#include "seed.cu"
#include <chrono>
#include <cstdio>
namespace first {
__global__ void labels_seen(const int* y,int size,float* result){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int x=i<size&&y[i]>=16;
    int n=__popc(__ballot_sync(~0u,x));
    if(!(threadIdx.x%32)&&n)atomicAdd(result,float(n));
}
__device__ inline unsigned mix32(unsigned x){
    x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16);
}
__global__ void choose_token(const float* lp,const int* key,float temp,int* ids,float* entropy,float* behavior){
    int i=blockIdx.x,j=threadIdx.x;
    float best=-INFINITY,ent=0,mass=0;int id=V;
    for(int k=j;k<V;k+=blockDim.x){
        float l=lp[i*V+k];
        if(entropy&&k!=1){float p=expf(l);ent-=p*l;mass+=p;}
        if(k==1)continue; // The latent copy symbol is never emitted.
        float u=(float(mix32(unsigned(key[i])^unsigned(k))>>9)+.5f)*0x1p-23f;
        float x=temp==0?l:l-temp*logf(-logf(u));
        if(x>best||(x==best&&k<id)){id=k;best=x;}
    }
    float v=highest(best);int token=int(-highest(best==v?-float(id):-float(V)));
    if(!j)ids[i]=isfinite(v)?token:-1;
    if(entropy){
        float h=total(ent);__syncthreads();
        float norm=total(mass);
        if(!j){
            entropy[i]=h/norm+logf(norm);
            if(behavior)behavior[i]=lp[i*V+token]-logf(norm);
        }
    }
}
struct Engine:Network {
    Feed feed;
    Average average;
    std::unique_ptr<Params> pinned,reference;
    float* stats=nullptr;
    int mode=0,observation=0,step=0,phase=-1;
    bool resume_post=false;
    int restored=-1;
    size_t available=0;
    string out,source;
    ~Engine(){if(observation>=2)exchange();}
    void exchange(){
        using std::swap;
        swap(p.entries,pinned->entries);swap(p.ordered,pinned->ordered);
    }
    void observe(int action){
        if(action==0){
            if(observation>=2)exchange();
            observation=0;return;
        }
        require(mode>=3&&!observation&&action>=1&&action<=3,"invalid observation boundary");
        if(action==2){
            if(!pinned){pinned=std::make_unique<Params>();pinned->init(false);}
            for(auto* a:p.ordered){
                auto& dest=(*pinned)[a->name];
                CUDA1(cudaMemcpyAsync(dest.data(),a->data(),a->bytes(),cudaMemcpyDeviceToDevice,s));
            }
            pinned->sync(s);
        }
        if(action>=2){require(bool(pinned),"decoder not pinned");exchange();}
        observation=action;
    }
    void setup(int value,const int* prefixes=nullptr){
        resume_post=value==6;mode=resume_post?3:value;require(mode>=2&&mode<=5,"V1 mode");
        out=getenv1("CH_OUT");source=getenv1("CH_RESUME");
        require(!out.empty(),"missing output path");
        size_t capacity;CUDA1(cudaMemGetInfo(&available,&capacity));
        initialize(mode>=3,mode==3);
        stats=permanent.get<float>(8);
        string parent_path=getenv1("CH_POLICY_REF");
        if(mode==3&&!parent_path.empty()){
            reference=std::make_unique<Params>();
            reference->init(false);
            reference->load(parent_path+"/model.safetensors",s);
            reference->sync(s);
        }
        if(mode>=4){
            require(prefixes,"prefix table required");
            average.allocate(*this);
            auto corpus=getenv1("CH_DATA"),omit=getenv1("CH_EXCLUSIONS");
            require(!corpus.empty()&&!omit.empty(),"verified data and screening map required");
            feed.open(*this,corpus,prefixes,omit);
            if(mode==4)initialize_seed(p,s,fs::current_path());
        }
    }
    Counters restore(){
        string h=getenv1("CH_AT");
        if(mode==5||resume_post)restored=recovery::choose(source,mode==5);
        string path=source+(restored>=0?(restored?"/resume.prev":"/resume"):mode==3?"":h.empty()?"/final":"/at-"+h);
        auto state=load_weights(*this,path);
        if(resume_post){moments<false>(*this,average,path);step=state[0];}
        if(mode==5){
            moments<false>(*this,average,path);
            require(v3_data_load(&feed.d,(path+"/sampler").c_str())==0,"sampler state");
            require(state[0]==feed.d.rng.step&&state[4]==feed.d.rng.updates[0]&&
                    (state[0]+7*state[4])*Positions==state[2],"mismatched sampler counters");
            bags=state[4];step=state[0];feed.resume(step,state[3]);
        }
        return state;
    }
    void save(int kind,Counters counts){
        require(mode>=3&&!observation&&counts[0]==uint64_t(step),"checkpoint boundary");
        bool recovery_save=kind==0;
        require(step>0&&kind>=0,"invalid checkpoint transaction");
        auto root=fs::path(out);
        fs::path path=root/(recovery_save?"resume":kind==1?"final":"at-"+std::to_string(kind)+(getenv1("CH_TARGETS").empty()?"":"m"));
        fs::path stage=path.string()+".pending."+std::to_string(getpid());
        auto committed=root/"resume";
        auto current=[&](const fs::path& dir){
            if(!recovery::folder(dir)||!fs::is_regular_file(dir/"meta.json")||
              !fs::is_regular_file(dir/"model.safetensors"))return false;
            return load_counters(dir.string())==counts;
        };
        if(!recovery_save&&fs::exists(path)){
            require(current(path)&&current(committed)&&fs::equivalent(path/"model.safetensors",committed/"model.safetensors"),
                    "refusing to overwrite a different checkpoint");
            return;
        }
        require(fs::create_directory(stage),"cannot stage checkpoint");
        if(recovery_save){
            auto host=root/"recovery.next";
            require(!fs::is_symlink(host)&&fs::is_regular_file(host),"missing controller checkpoint");
            write_weights(*this,stage,counts);
            moments<true>(*this,average,stage);
            if(mode>=4)require(!v3_data_save(&feed.d,(stage/"sampler").c_str()),"sampler write failed");
            fs::copy_file(host,stage/"host");
            recovery::seal(stage,counts[0],mode>=4);
            recovery::publish(stage,root,mode>=4);
            fs::remove(host);
        }else{
            if(current(committed)){
                fs::create_hard_link(committed/"model.safetensors",stage/"model.safetensors");
                fs::create_hard_link(committed/"meta.json",stage/"meta.json");
            }else{
                write_weights(*this,stage,counts);
                recovery::Handle(stage/"model.safetensors").sync();
                recovery::Handle(stage/"meta.json").sync();
            }
            recovery::sync_dir(stage);fs::rename(stage,path);recovery::sync_dir(root);
        }
    }
    void batch(int t,int ph,int window,int subset,double ratio,double momentum,double lambda,double* info){
        require(mode>=4&&!observation&&t==step&&ph>=0&&ph<4,"unexpected update");
        require(ratio>0&&ratio<=1&&momentum>=.85&&momentum<=.98&&lambda>=0&&lambda<=.25,"invalid schedule");
        feed.begin(step,ph,window);
        clear(stats,8,s);
        Task task{};task.fp8=ph==3;task.lam=lambda;task.outer=1.f/8;task.metrics=stats;
        for(int i=0;i<8;i++){
            feed.next(*this,task,subset);
            labels_seen<<<divup(n*width),256,0,s>>>(y,n*width,stats+4);
            forward(i);
            B* grad=cost(*this,task);
            backward(grad);
        }
        tmp.at=0;phase=ph;
        optimize(*this,Rates{step+1,ratio,momentum,0,.5f,false},stats);
        balance(*this,stats+3);
        auto v=download(stats,5,s);
        require(std::isfinite(v[0])&&std::isfinite(v[1])&&std::isfinite(v[3])&&v[4]>0,"invalid V1 update");
        feed.account(step,uint64_t(v[4]));++step;if(width==8)++bags;
        size_t remaining,all;CUDA1(cudaMemGetInfo(&remaining,&all));
        info[0]=v[0];info[1]=v[1];info[2]=double(all-remaining)/1.e9;
        info[3]=p.size;info[4]=v[4];info[5]=v[3];info[6]=task.size;
    }
    void learn(const int* tokens,int nt,const int* boundaries,int k,const float* w,int tick,float lr,double* result){
        require(mode==3&&!observation&&tick==step+1&&lr>0&&lr<1&&nt>0&&nt<=16384,"bad supervised update");
        train=true;sub=-1;
        set(tokens,nt,boundaries,k,1,512);
        vector<int> label(n,-1);vector<float> credit(n,0);
        double scale=0;
        for(int a=0;a<k;a++){
            int end=boundaries[a+1];
            require(w[end-1]==0.f,"credit crosses document");
            for(int j=boundaries[a];j<end-1;j++){
                require(std::isfinite(w[j]),"nonfinite credit");
                if(w[j]){scale+=fabsf(w[j]);label[j]=tokens[j+1];}
            }
        }
        require(scale>0,"no learning signal");
        for(int j=0;j<nt;j++)credit[j]=float(w[j]*n/scale);
        upload(y,label.data(),n,s);
        clear(stats,8,s);
        forward();
        // forward resets the scratch arena. Put the response mask in an
        // owned region that remains live through both sides of the head.
        auto* weight=tmp.get<float>(n);upload(weight,credit.data(),n,s);
        Task task{};task.metrics=stats;task.credit=weight;
        auto* dh=cost(*this,task);
        backward(dh);
        tmp.at=0;
        optimize(*this,Rates{tick,1,0,lr,.5f,true},stats);
        auto v=download(stats,2,s);
        require(std::isfinite(v[0])&&std::isfinite(v[1]),"nonfinite post-training update");
        result[0]=v[0];result[1]=v[1];step=tick;
    }
    void sample_batch(const int* ids,int nt,const int* boundaries,int nseq,const int* seeds,float temp,
                      int* chosen,float* entropy,float* probabilities,float* behavior=nullptr){
        require(ids&&nt>0&&nt<=Width&&nseq>0&&nseq<=256&&temp>=0&&temp<=2,"sampling packet");
        train=false;set(ids,nt,boundaries,nseq,1);forward();
        vector<int> which(nseq);for(int i=0;i<nseq;i++)which[i]=boundaries[i+1]-1;
        upload(pick,which.data(),nseq,s);clear(y,nseq,s);
        float* values=tmp.get<float>(size_t(nseq)*V);
        read_scores(*this,pick,y,nseq,nullptr,nullptr,values);
        if(probabilities){
            CUDA1(cudaMemcpyAsync(probabilities,values,nseq*V*sizeof(float),cudaMemcpyDeviceToHost,s));
        }else{
            auto* token=tmp.get<int>(nseq);auto* keys=tmp.get<int>(nseq);upload(keys,seeds,nseq,s);
            auto* h=entropy?tmp.get<float>(nseq):nullptr;
            auto* recorded=behavior?tmp.get<float>(nseq):nullptr;
            choose_token<<<nseq,256,0,s>>>(values,keys,temp,token,h,recorded);
            if(recorded)CUDA1(cudaMemcpyAsync(behavior,recorded,nseq*sizeof(float),cudaMemcpyDeviceToHost,s));
            if(h)CUDA1(cudaMemcpyAsync(entropy,h,nseq*sizeof(float),cudaMemcpyDeviceToHost,s));
            CUDA1(cudaMemcpyAsync(chosen,token,nseq*sizeof(int),cudaMemcpyDeviceToHost,s));
        }
        CUDA1(cudaStreamSynchronize(s));
        if(chosen)for(int i=0;i<nseq;i++)require(unsigned(chosen[i])<V&&chosen[i]!=1,"bad token");
    }
};
static std::unique_ptr<Engine> active;
template<class T> int guard(T operation){
    try{operation();return 0;}
    catch(const std::exception& e){std::fprintf(stderr,"Chrysalis V1: %s\n",e.what());return 1;}
}
extern "C" {
int ch_v1_dry(int step,int phase,int window,uint64_t total,uint64_t* status,size_t n) {
    return guard([=]{
        static std::unique_ptr<Rehearsal> sim;
        require(!active&&n==4,"dry run must be isolated");
        if(phase==5){Rehearsal::reserve(fs::current_path().string(),status);return;}
        if(step==0){sim=std::make_unique<Rehearsal>();sim->open(fs::current_path().string(),total);}
        require(sim&&sim->total==total,"wrong rehearsal");
        if(phase==4){sim->finish();sim.reset();}
        else sim->step(step,phase,window,status);
    });
}
int ch_init(int mode){return guard([=]{active=std::make_unique<Engine>();active->setup(mode);});}
int ch_v1_open(int resume,const int* prefix,size_t n){
    return guard([=]{require(n==V,"prefix shape");active=std::make_unique<Engine>();active->setup(resume?5:4,prefix);});
}
int ch_recovery_slot(){return active?active->restored:-1;}
int ch_restore(uint64_t* x,size_t n){
    return guard([=]{require(n==5,"state counters");auto st=active->restore();std::copy(st.begin(),st.end(),x);});
}
int ch_v1_batch(int step,int ph,int w,int count,double scale,double momentum,double prefix,double* values,size_t n){
    return guard([=]{require(n==7,"metric count");active->batch(step,ph,w,count,scale,momentum,prefix,values);});
}
int ch_v1_average(int last){
    return guard([=]{require(active->mode>=4&&!active->observation,"invalid averaging");
        active->average.take(*active,last);CUDA1(cudaStreamSynchronize(active->s));});
}
int ch_observe(int begin){return guard([=]{active->observe(begin);});}
int ch_update(const int* ids,int n,const int* cu,int k,const float* w,int tick,float lr,double* info){
    return guard([=]{active->learn(ids,n,cu,k,w,tick,lr,info);});
}
int ch_logits(const int* ids,int n,float* output){
    return guard([=]{int cu[]={0,n};active->sample_batch(ids,n,cu,1,nullptr,0,nullptr,nullptr,output);});
}
int ch_sample(const int* x,int n,const int* cu,int k,const int* seeds,float temp,int* out){
    return guard([=]{active->sample_batch(x,n,cu,k,seeds,temp,out,nullptr,nullptr);});
}
int ch_rollout(const int* x,int n,const int* cu,int k,const int* seeds,float temp,int* out,float* entropy,float* behavior){
    return guard([=]{
        require(temp==1.f&&entropy&&behavior,"unscaled on-policy sampling required");
        active->sample_batch(x,n,cu,k,seeds,temp,out,entropy,nullptr,behavior);
    });
}
// Score all sampled positions together on the frozen parent. The reference
// is never updated and is never used for serving or computing a public score.
int ch_reference(const uint16_t* x,int n,const int* cu,int k,const int* rows,const uint16_t* y,int nr,float* output){
    return guard([=]{
        auto& model=*active;
        require(model.mode==3&&model.reference&&!model.observation,"reference policy unavailable");
        auto swap_state=[&]{
            std::swap(model.p.entries,model.reference->entries);
            std::swap(model.p.ordered,model.reference->ordered);
        };
        model.train=false;
        swap_state();
        try{evaluate(model,x,n,cu,k,rows,y,nr,false,output);}
        catch(...){swap_state();throw;}
        swap_state();
    });
}
int ch_measure(const uint16_t* x,int n,const int* cu,int k,const int* rows,const uint16_t* y,int nr,int exact,float* output){
    return guard([=]{
        require((active->mode==2||active->observation||active->mode==3)&&exact>=0&&exact<=2,"invalid observation");
        active->train=false;
        evaluate(*active,x,n,cu,k,rows,y,nr,exact!=0,output,exact==2);
    });
}
int ch_score(const uint16_t* x,int n,const int* cu,int k,const int* rows,const uint16_t* y,int nr,float* output){
    return ch_measure(x,n,cu,k,rows,y,nr,0,output);
}
int ch_checkpoint(int kind,const uint64_t* x,size_t n){
    return guard([=]{require(n==5,"state counters");Counters state;std::copy_n(x,5,state.data());active->save(kind,state);});
}
int ch_evaluate(){
    return guard([]{
        require(active->mode==2,"frozen evaluation only");
        active->train=false;
        double values[6]{};
        int rc=run_eval(getenv1("CH_EVAL").c_str(),callback,static_cast<Network*>(active.get()),values);
        require(!rc,"evaluation failed "+std::to_string(rc));
        auto output=fs::path(active->out)/"scores";require(!fs::exists(output),"protected scores");
        std::ofstream f(output.string()+".pending");f<<std::setprecision(17);
        for(int i=0;i<6;i++)f<<(i?"\t":"")<<values[i];
        f<<'\n';f.close();require(bool(f),"failed to save scores");
        fs::rename(output.string()+".pending",output);
    });
}
int ch_close(){active.reset();return 0;}
}
}
