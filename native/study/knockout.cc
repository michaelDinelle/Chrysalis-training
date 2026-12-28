// Read-only necessity check. Changing an existing model at inference does
// not measure the loss it could reach after retraining without that path.
#include <iostream>
#include "v1_control.cc"
int main(int argc,char**argv){
    if(argc!=4)return 2;
    using namespace first;
    return guard([&]{
        setenv("CH_RESUME",argv[1],1);setenv("CH_OUT",argv[3],1);
        setenv("CH_EVAL",argv[2],1);
        require(v1_init(2)==0,"inference setup");
        auto& m=*active;
        Counters c{};
        require(v1_restore(c.data(),5)==0&&c[3]==20000000000ULL,"expected fixed 20B parent");
        auto& p=m.p;
        for(const char* k:{"control","memory","bigrams","pointer","experts","depth","local","norm","attention","delta"}){
            setenv("CH_ABLATE",k,1);set_study();
            std::map<std::string,std::vector<float>> reset;
            for(auto* a:p.ordered){
                if((without(Arm::Bigrams)&&a->name=="bigram.lam")||
                   (without(Arm::Local)&&frozen_path(a->name))){
                    reset.emplace(a->name,download(a->w,a->n,m.s));clear(a->w,a->n,m.s);
                }
            }
            auto target=fs::path(argv[3])/study;
            if(!fs::exists(target/"scores")){
                require(fs::create_directory(target),"fresh output directory");
                m.out=target.string();
                auto begin=std::chrono::steady_clock::now();
                require(!ch_evaluate(),"intervention evaluation failed");
                std::ofstream timing(target/"eval.seconds");
                timing<<std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count()<<"\n";
                timing.close();require(bool(timing),"timing record");
            }
            std::ifstream in(target/"scores");
            double scores[6];for(double& v:scores)require(bool(in>>v)&&std::isfinite(v),"incomplete evaluation");
            require(scores[0]>0,"invalid held-out result");
            std::cout<<study<<" "<<std::setprecision(17)<<scores[0]<<std::endl;
            for(auto& it:reset)upload(p[it.first].w,it.second.data(),it.second.size(),m.s);
            CUDA1(cudaStreamSynchronize(m.s));
        }
        require(ch_close()==0,"close");
    });
}
