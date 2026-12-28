// V1-only adapter to the existing Blood experiment clock. Build with
// the frozen source in an isolated directory. No writes to deployed models.
#include <string>
#include <iterator>
#include <stdexcept>
#include <cstdlib>
namespace first {
enum class Arm {Control,Memory,Bigrams,Pointer,Experts,Depth,Local,Norm,Attention,Delta,Prefix,FP8,Tokens,Plain};
static Arm arm=Arm::Control;
static std::string study;
static bool without(Arm feature) {return arm==feature || (arm==Arm::Plain && (feature==Arm::Tokens || feature==Arm::Prefix));}
static void set_study(){
    const char* tag=std::getenv("CH_ABLATE");
    if(!tag)throw std::runtime_error("name a V1 intervention");
    study=tag;
    const char* names[]={"control","memory","bigrams","pointer","experts","depth","local","norm","attention","delta","prefix","fp8","tokens","plain"};
    for(int i=0;i<int(std::size(names));i++)if(study==names[i]){arm=Arm(i);return;}
    throw std::runtime_error("unknown V1 intervention");
}
static bool bypass(int i){return without(i%4==3?Arm::Attention:Arm::Delta);}
static bool frozen_path(const std::string& name){
    auto has=[&](const char* key){return name.find(key)!=std::string::npos;};
    switch(arm){
        case Arm::Memory:return has(".mome.");
        case Arm::Bigrams:return has("bigram.");
        case Arm::Pointer:return has("pointer.");
        case Arm::Experts:return has(".mlp.")&&!has(".shared.")&&(has(".router.")||has(".w_gu")||has(".w_down")||has(".mult_gu")||has(".mult_down"));
        case Arm::Local:return has(".canon.w");
        case Arm::Norm:return (has(".n1.")||has(".n2."))&&!has(".norm.w");
        case Arm::Attention:case Arm::Delta:return has(".mix.")&&bypass(name[7]-'0');
        default:return false;
    }
}
}
#define ch_init v1_init
#define ch_checkpoint v1_checkpoint
#define ch_restore v1_restore
#include "engine.cu"
#undef ch_init
#undef ch_checkpoint
#undef ch_restore

namespace first {
static double batch_data[7],fraction;
static uint64_t targets;
static int phase,slot_window,step_number;
static double ratio;
static bool pending;

extern "C" {
int ch_world(){return 1;}
int ch_rank(){return 0;}
uint64_t ch_clock(uint64_t t){return t;}
int ch_bag(){return without(Arm::Tokens)?1:8;}
int ch_micros(){return 1;} // Engine::batch owns all eight microbatches.
int ch_layers(){return L;}
double ch_lr(){return .004;}
uint64_t ch_params(){return active->p.size;}
int ch_activation(int* state,size_t n){
    if(n!=4)return -1;
    state[0]=state[3]=1;state[1]=state[2]=0;return 0;
}
int ch_init(int mode){
    return guard([=]{
        set_study();
        require(!active && (mode==0||mode==2) && getenv1("CH_STOCK").empty(),"only fresh research or evaluation");
        require(getenv1("WORLD_SIZE").empty()||getenv1("WORLD_SIZE")=="1","single device V1");
        require(getenv1("CH_SECONDS")=="300","isolated V1 pilot only");
        if(mode==2){require(!v1_init(2),"evaluation setup");return;}
        std::ifstream file(getenv1("CH_PREFIX"));
        vector<int> prefix(V);
        for(int& id:prefix)require(bool(file>>id),"missing prefix");
        string rest;require(!(file>>rest),"extra prefix");
        require(!ch_v1_open(0,prefix.data(),V),"V1 setup");
        targets=0;
        require(active->feed.d.rng.bag==ch_bag(),"input width disagrees with intervention");
        if(without(Arm::Bigrams))clear(active->p["bigram.lam"].w,1,active->s);
        if(without(Arm::Local))for(auto* a:active->p.ordered)if(frozen_path(a->name))clear(a->w,a->n,active->s);
    });
}
int ch_begin(int tick,int ph,int window,double p,double lr){
    if(!active||pending||tick!=active->step||ph<0||ph>3||p<0||p>=1)return -1;
    fraction=p;ratio=lr;phase=ph;slot_window=window;step_number=tick;pending=true;return 0;
}
int ch_micro(int micro){
    if(!pending||micro!=0)return -1;
    pending=false;
    int k=phase==0?27648:phase==3?0:fraction>=.495?24576:12288;
    double mom=.85+.13*std::min(1.,fraction/.1);
    double prefix=without(Arm::Prefix)?0.:.25*std::clamp(2.*(1.-fraction/.667),0.,1.);
    return ch_v1_batch(step_number,phase,slot_window,k,ratio,mom,prefix,batch_data,7);
}
int ch_end(double* stats,size_t n){
    if(pending||n!=5||active->step!=step_number+1)return -1;
    targets+=uint64_t(batch_data[4]);
    std::copy_n(batch_data,4,stats);
    stats[4]=Positions*(phase==0?ch_bag():1);
    int count=active->average.count;
    if(count<7 && fraction>=1.-(7-count)*.0107)return ch_v1_average(0);
    return 0;
}
int ch_checkpoint(int last,const uint64_t* meta,size_t n){
    return guard([=]{
        require(last==1&&n==5&&meta[1]>=300000000000ULL&&meta[4]<300000000000ULL&&active->average.count==7,"incomplete pilot");
        require(ch_v1_average(1)==0,"weight averaging");
        active->save(1,{meta[0],meta[1],meta[2],targets,meta[3]});
        std::ofstream stamp(fs::path(active->out)/"final"/"clock");
        stamp<<study<<" "<<meta[4]<<"\n";stamp.close();require(bool(stamp),"clock write");
    });
}
int ch_restore(uint64_t* meta,size_t n){
    return guard([=]{
        require(n==5&&active->mode==2,"read-only pilot evaluation");
        auto state=active->restore();
        std::ifstream stamp(fs::path(active->source)/"final"/"clock");
        uint64_t prior;
        string variant;
        require(bool(stamp>>variant>>prior)&&variant==study&&prior<300000000000ULL&&state[1]>=300000000000ULL,"invalid final clock");
        std::copy_n(state.begin(),3,meta);meta[3]=state[4];meta[4]=prior;
    });
}
}
}
