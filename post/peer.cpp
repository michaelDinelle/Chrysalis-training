// CPU-only inference for the authors' F16 GGUF.
// This adapter only receives prompts and choices. It never sees labels.
#include "llama.h"
#include "nlohmann/json.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>
#include <stdexcept>
#include <string>
#include <fstream>
using namespace std;
using json=nlohmann::json;
using Tokens=vector<llama_token>;
void require(bool ok,const char* reason){if(!ok)throw runtime_error(reason);}

struct Reader {
    llama_model* model;
    llama_context* ctx;
    llama_batch_ext* batch;
    const llama_vocab* vocab;
    int size;
    static constexpr int Limit=2048;
    explicit Reader(const char* path,int streams,int threads) {
        llama_backend_init();
        auto mp=llama_model_default_params();
        mp.n_gpu_layers=0;
        model=llama_model_load_from_file(path,mp);
        require(model!=nullptr,"model load");
        vocab=llama_model_get_vocab(model); size=llama_vocab_n_tokens(vocab);
        require(size==32064&&llama_model_n_ctx_train(model)==Limit,"unexpected checkpoint");
        auto c=llama_context_default_params();
        c.n_ctx=Limit*streams;c.n_batch=2048;c.n_ubatch=512;
        c.n_seq_max=streams;c.n_threads=c.n_threads_batch=threads;
        c.kv_unified=false;c.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
        ctx=llama_init_from_model(model,c);require(ctx!=nullptr,"model context");
        batch=llama_batch_ext_init(ctx);require(batch!=nullptr,"decode batch");
    }
    ~Reader(){llama_batch_ext_free(batch);llama_free(ctx);llama_model_free(model);llama_backend_free();}
    Tokens encode(const string& text)const{
        Tokens t(text.size()+16);
        int n=llama_tokenize(vocab,text.data(),text.size(),t.data(),t.size(),false,false);
        require(n>0&&n<=Limit,"invalid or long prompt");t.resize(n);return t;
    }
    Tokens math(const string& question)const{
        // Phi-3 added tokens consume trailing whitespace. No implicit BOS.
        Tokens chat={32006};
        auto append=[&](const string& s){Tokens t=encode(s);chat.insert(chat.end(),t.begin(),t.end());};
        append("Reasoning effort: medium");
        chat.insert(chat.end(),{32007,32010});append(question);chat.insert(chat.end(),{32007,32001});
        require(chat.size()+512<=Limit,"long math context");return chat;
    }
    string decode(const Tokens& ids)const{
        vector<char>b(32768);
        auto n=llama_detokenize(vocab,ids.data(),ids.size(),b.data(),b.size(),true,false);
        require(n>=0,"invalid generated text");return string(b.data(),n);
    }
    void clear(){llama_memory_clear(llama_get_memory(ctx),false);reset();}
    void reset(){llama_batch_ext_clear(batch);}
    int add(int seq,int pos,int id,bool logits){
        int i=llama_batch_ext_add_token(batch,seq,id);
        require(i>=0&&llama_batch_ext_set_pos(batch,i,&pos)&&llama_batch_ext_set_output_logits(batch,i,logits),"batch overflow");
        return i;
    }
    void forward(){require(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0,"model forward");}
    const float* at(int i)const{auto p=llama_get_logits_ith(ctx,i);require(p,"missing logits");return p;}
};

static int pick(const float* x,int n,int question,int sample,int step){
    float best=-INFINITY;
    int token=-1;
    // Same counter, vocabulary-wise Gumbel noise and temperature as the native sampler.
    uint64_t key=1701+(uint64_t(question)*8+sample-1)*4096+step;
    key=(key^(key>>33))*18397679294719823053ULL;
    key=(key^(key>>33))*14181476777654086739ULL;
    uint32_t seed=(key^(key>>33))&0x7fffffff;
    for(int i=0;i<n;i++){
        float s=x[i];require(isfinite(s),"nonfinite logit");
        if(sample){
            uint32_t v=i^seed;
            v^=v>>16;v*=0x7feb352d;v^=v>>15;v*=0x846ca68b;v^=v>>16;
            float u=(float(v>>9)+.5f)/8388608.f;
            s-=.85f*logf(-logf(u));
        }
        if(s>best){best=s;token=i;}
    }
    return token;
}
static double nll(const float* x,int n,int y){
    float m=*max_element(x,x+n);double sum=0;
    for(int j=0;j<n;j++)sum+=exp(double(x[j])-m);
    double loss=double(m)-x[y]+log(sum);
    require(isfinite(loss)&&loss>=0,"bad log likelihood");return loss;
}
struct Job {
    int i;
    Tokens prefix;
    vector<string> answers;
    vector<double> loss;
};
struct Stream{int id=-1,pos=0,row=-1;Tokens output;};
static void generate(Reader& m,vector<Job>& math,int streams){
    vector<Stream> work(streams);
    int jobs=int(math.size())*9, next=0, finished=0;
    m.clear();
    while(finished<jobs){
        int pending=0;
        m.reset();
        for(int j=0;j<streams;j++){
            auto& w=work[j];
            if(w.id>=0){
                w.row=m.add(j,w.pos++,w.output.back(),true);
                pending++;
            }
        }
        for(int j=0;j<streams&&next<jobs;j++){
            auto& w=work[j];if(w.id>=0)continue;
            auto& p=math[next/9].prefix;
            if(pending+int(p.size())>2048)break;
            w={};w.id=next++;
            for(int token:p){w.row=m.add(j,w.pos,token,w.pos+1==int(p.size()));w.pos++;pending++;}
        }
        require(pending>0,"generation stalled");m.forward();
        for(int j=0;j<streams;j++){
            auto& w=work[j];if(w.id<0)continue;
            auto& q=math[w.id/9];int number=w.id%9;
            const int y=pick(m.at(w.row),m.size,q.i,number,int(w.output.size()));
            bool end=y==32007||y==32000;
            if(!end)w.output.push_back(y);
            if(!end&&w.output.size()<512)continue;
            q.answers[number]=w.output.empty()?"":m.decode(w.output);
            require(llama_memory_seq_rm(llama_get_memory(m.ctx),j,-1,-1),"cache reset failed");
            w.id=-1;finished++;
            if(finished%500==0)cerr<<"completions "<<finished<<"/"<<jobs<<endl;
        }
    }
}
struct Candidate{Tokens ids;int start;int question;};
static void score(Reader& m,vector<Job>& tasks,const vector<Candidate>& opts,int streams){
    int j=0;
    while(j<int(opts.size())){
        m.clear();int n=0;vector<int> start;
        int base=j;
        for(;j<int(opts.size()) && j-base<streams;j++){
            auto& c=opts[j];if(n+int(c.ids.size())-1>2048)break;
            for(int pos=0;pos<int(c.ids.size())-1;pos++){
                int i=m.add(j-base,pos,c.ids[pos],pos+1>=c.start);
                if(pos+1==c.start) start.push_back(i);
                n++;
            }
        }
        require(n>0&&int(start.size())==j-base,"bad choice prefix");
        m.forward();
        for(int h=base;h<j;h++){
            auto& c=opts[h];double v=0;
            for(int k=c.start;k<int(c.ids.size());k++)
                v+=nll(m.at(start[h-base]+k-c.start),m.size,c.ids[k]);
            tasks[c.question].loss.push_back(v);
        }
        if(base/2000!=j/2000)cerr<<"options "<<j<<"/"<<opts.size()<<endl;
    }
}
static void emit(ofstream& f,vector<Job>& jobs){
    for(auto& q:jobs)f<<json{{"i",q.i},{"responses",q.answers},{"nll",q.loss}}.dump(-1,' ',false,json::error_handler_t::replace)<<'\n';
    f.flush();require(f.good(),"write failed");
}
int main(int argc,char** argv)try{
    require(argc==5,"model.gguf requests.jsonl output.jsonl threads");
    const int streams=32;
    Reader m(argv[1],streams,stoi(argv[4]));
    ifstream in(argv[2]);require(in.good(),"no requests");
    vector<Job> math,mc;vector<Candidate> opts;
    string line;int i=0;
    while(getline(in,line)){
        auto request=json::parse(line);
        require(request.size()==3 && request["i"]==i && request.contains("prompt") &&
            request.contains("options"),"unexpected request fields");
        if(request.at("options").empty()){
            require(mc.empty(),"math must precede choices");
            auto p=m.math(request["prompt"].get<string>());
            math.push_back({i,move(p),vector<string>(9),{}});
        }else{
            for(auto& option:request.at("options")){
                auto tokens=m.encode(option.at(1).get<string>());
                auto start=m.encode(option.at(0).get<string>()).size();
                require(tokens.size()>start,"empty continuation");
                opts.push_back({move(tokens),int(start),int(mc.size())});
            }
            mc.push_back({i,{},{},{}});
        }
        i++;
    }
    require(in.eof()&&i>0,"missing input");
    ofstream out(argv[3]);require(out.good(),"output unavailable");
    auto t=chrono::steady_clock::now();
    generate(m,math,streams);emit(out,math);score(m,mc,opts,streams);emit(out,mc);
    cerr<<"Complete "<<i<<" cases in "<<chrono::duration<double>(chrono::steady_clock::now()-t).count()<<" seconds"<<endl;
    return 0;
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
