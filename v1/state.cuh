#pragma once
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include "attention.h"
#include "eval.h"
extern "C" {
#include "fla.h"
struct json_object;
json_object* json_tokener_parse(const char*);
int json_object_put(json_object*);
json_object* json_object_object_get(const json_object*,const char*);
int json_object_object_length(const json_object*);
size_t json_object_array_length(const json_object*);
json_object* json_object_array_get_idx(const json_object*,size_t);
const char* json_object_get_string(json_object*);
int64_t json_object_get_int64(const json_object*);
}
namespace first {
namespace fs=std::filesystem;
using std::string;
using std::vector;
using std::array;
using F=float;
using B=__nv_bfloat16;
using Stream=cudaStream_t;
using I64=int64_t;
constexpr int D=256,H=4,K=128,V=65536,L=8,E=128,A=3,FH=240,Width=32768;
constexpr int Positions=262144, MaxLen=16384, Big=5*V;
constexpr float Scale=.08838834764831844f;
void require(bool ok,const string& why){if(!ok)throw std::runtime_error(why);}
#define CUDA1(a) do {auto code_=(a); if(int(code_)!=0)throw std::runtime_error(string(#a)+" at "+__FILE__+":"+std::to_string(__LINE__)+" code "+std::to_string(int(code_)));} while(0)
template<typename T> inline CUdeviceptr ptr(const T* x){return reinterpret_cast<CUdeviceptr>(x);}
inline int divup(int n,int b=256){return (n+b-1)/b;}
inline int pad(int n,int b){return divup(n,b)*b;}
inline int bucket(int n){int j=1;while(j<n)j*=2;return j;}
inline string getenv1(const char* k){const char* p=std::getenv(k);return p?p:"";}
template<class T> void upload(T* dst,const T* src,size_t n,Stream s){
    if(n)CUDA1(cudaMemcpyAsync(dst,src,n*sizeof(T),cudaMemcpyHostToDevice,s));
}
template<class T> void clear(T* x,size_t n,Stream s){if(n)CUDA1(cudaMemsetAsync(x,0,n*sizeof(T),s));}
template<class T> vector<T> download(const T* src,size_t n,Stream s){
    vector<T> v(n);CUDA1(cudaMemcpyAsync(v.data(),src,n*sizeof(T),cudaMemcpyDeviceToHost,s));
    CUDA1(cudaStreamSynchronize(s));return v;
}
template<class T> vector<T> read(const string& path){
    size_t bytes=fs::file_size(path);
    require(bytes%sizeof(T)==0,"partial array "+path);
    vector<T> out(bytes/sizeof(T));
    require(bool(std::ifstream(path,std::ios::binary).read((char*)out.data(),bytes)),"short file "+path);return out;
}
struct Arena {
    char* base=nullptr;
    size_t at=0,capacity=0,peak=0;
    Arena()=default;
    Arena(const Arena&)=delete;
    void init(size_t n){require(!base,"arena initialized twice");CUDA1(cudaMalloc(&base,n));capacity=n;}
    ~Arena(){if(base)cudaFree(base);}
    template<class T> T* get(size_t n){
        if(!n)return nullptr;
        size_t size=(n*sizeof(T)+255)&~size_t(255);
        require(size<=capacity-at,"arena capacity "+std::to_string(capacity)+" needed "+std::to_string(at+size));
        auto* p=reinterpret_cast<T*>(base+at);at+=size;peak=std::max(peak,at);return p;
    }
};
struct Scope {Arena& a;size_t saved;explicit Scope(Arena& x):a(x),saved(x.at){} ~Scope(){a.at=saved;}};
__device__ inline float sig(float x){return __fdividef(1.f,1.f+__expf(-x));}
__device__ inline float warp(float x){
    #pragma unroll
    for(int i=16;i>0;i/=2)x+=__shfl_xor_sync(0xffffffff,x,i);return x;
}
__device__ inline float total(float x){
    __shared__ float shared[32];
    int i=threadIdx.x; x=warp(x);
    __syncthreads();
    if(!(i&31))shared[i/32]=x;
    __syncthreads();
    return warp((i&31)<blockDim.x/32?shared[i&31]:0.f);
}
// Four adjacent channels per thread, then warp and block reductions.
// Matching the reduction tree matters at BF16 rounding boundaries.
template<int C> __device__ inline float row_sq(const B* row){
    static_assert(C==128||C==256);
    int t=threadIdx.x%(C/4);
    auto v=reinterpret_cast<const uint2*>(row)[t];
    auto* a=reinterpret_cast<const B*>(&v);
    float z=0;
    #pragma unroll
    for(int j=0;j<4;j++)z+=float(a[j])*float(a[j]);
    z=warp(z);
    if constexpr(C==128)return z;
    __shared__ float sum[2];
    if(threadIdx.x<64&&!(t&31))sum[t/32]=z;
    __syncthreads();return sum[0]+sum[1];
}
template<class T> __global__ void vector_add(T* x,const T* y,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)x[i]=T(float(x[i])+float(y[i]));
}
template<class X,class Y> __global__ void convert(const X* x,Y* y,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)y[i]=Y(x[i]);
}

enum Rule {Fixed,Adam,NoDecay,Embed,Query,Mult,Memory,Bigrams,Pointer,PtrNoDecay,Muon};
struct Param {
    string name;
    vector<int> shape;
    int n=0,r=0,c=0,groups=1,heads=1;
    Rule rule=Fixed;
    bool narrow=false,index=false,project=false;
    float *w=nullptr,*g=nullptr,*m=nullptr,*v=nullptr;
    B *b=nullptr,*bg=nullptr,*mb=nullptr,*vb=nullptr,*stage=nullptr;
    I64* ids=nullptr;
    Param* row=nullptr,*col=nullptr;
    float* eff=nullptr;
    size_t bytes()const{return size_t(n)*(narrow?2:index?8:4);}
    void* data()const{return narrow?(void*)b:index?(void*)ids:(void*)w;}
};
struct Params {
    std::map<string,Param> entries;
    vector<Param*> ordered;
    size_t size=0;
    Arena store;
    Param& add(string name,vector<int> shape,Rule rule,int heads=1,bool project=false){
        auto& a=entries[name];require(a.name.empty(),"duplicate tensor "+name);
        a.name=name;a.shape=shape;a.heads=heads;a.rule=rule;a.project=project;
        a.n=std::accumulate(shape.begin(),shape.end(),1,std::multiplies<int>());
        a.c=shape.empty()?1:shape.back();a.groups=shape.size()==3&&project?shape[0]:1;
        a.r=a.n/a.c/a.groups;a.narrow=rule==Bigrams;a.index=name.find(".row_of")!=string::npos;
        ordered.push_back(&a);if(rule!=Fixed)size+=a.n;
        return a;
    }
    Param& operator[](const string& k){return entries.at(k);}
    void linear(const string& prefix,int outputs,int channels,Rule rule,int heads=1,int groups=1,bool mult=true){
        auto dims=groups==1?vector<int>{outputs,channels}:vector<int>{groups,outputs,channels};
        string suffix=prefix=="pointer"?".qk":groups>1?"":".weight";
        auto& a=add(prefix+suffix,dims,rule,heads,true);
        if(!mult)return;
        auto mu=groups==1?prefix+".mult":prefix.substr(0,prefix.rfind('.'))+(prefix.find(".w_gu")!=string::npos?".mult_gu":".mult_down");
        a.row=&add(mu+".r",groups==1?vector<int>{outputs}:vector<int>{groups,outputs},Mult);
        a.col=&add(mu+".c",groups==1?vector<int>{channels}:vector<int>{groups,channels},Mult);
    }
    void schema(){
        linear("embed",V,D,Embed);
        for(int i=0;i<L;i++){
            string t="blocks."+std::to_string(i)+".";
            for(string u:{t+"n1.",t+"n2."}){
                add(u+"norm.w",{D},Adam);linear(u+"down",32,D,Adam);linear(u+"up",D,32,Adam);
            }
            string a=t+"mix.";
            bool full=i%4==3;
            linear(a+"qkv",full?1024:1536,D,Muon,full?8:12);
            if(full){
                add(a+"qn.w",{K},Adam);add(a+"kn.w",{K},Adam);
                linear(a+"gate",512,D,Adam);add(a+"sink",{H},NoDecay);
                linear(a+"o",D,512,Muon);
                add(a+"mome.table",{32768,24,K},Memory);
                linear(a+"mome.gate",48,D,Muon);add(a+"mome.gate.bias",{48},NoDecay);
                linear(a+"mome.mix",2,32,Muon);
                add(a+"mome.row_of",{V},Fixed);add(a+"canon.w",{4,D},Adam);
            }else{
                add(a+"conv.weight",{1536,1,4},Adam);
                linear(a+"b",H,D,Adam);linear(a+"a",H,D,Adam);
                add(a+"A_log",{H},NoDecay);add(a+"dt_bias",{H},NoDecay);
                add(a+"onorm.w",{K},Adam);
                linear(a+"gate",512,D,Adam);linear(a+"o",D,512,Muon);
                add(a+"h0",{H,K,K},Adam);
            }
            string m=t+"mlp.";
            if(i%2){
                linear(m+"router",E,D,Adam,1,1,false);
                add(m+"bias",{E},Fixed);add(m+"load",{E},Fixed);
                linear(m+"w_gu",FH,D,Muon,1,E);linear(m+"w_down",D,FH,Muon,1,E);
                m+="shared.";
            }
            int inner=i%2?FH:960;
            linear(m+"up",inner,D,Muon);linear(m+"down",D,inner,Muon);
            add(t+"canon.w",{4,D},Adam);
            for(string u:{t+"dar1.",t+"dar2."}){
                add(u+"query",{2,D},Query);add(u+"w",{4,2*D},NoDecay);add(u+"bias",{4},NoDecay);add(u+"scale",{2},NoDecay);
            }
            add(t+"dar2.keep_w",{2*D},NoDecay);add(t+"dar2.keep_bias",{},NoDecay);add(t+"dar2.keep_scale",{},NoDecay);
        }
        add("final_dar",{2,D},Query);add("norm.w",{D},Adam);
        linear("head",V,D,Adam,1,1,false);
        linear("pointer",D,D,Pointer);add("pointer.sink",{K},PtrNoDecay);add("pointer.gain",{},PtrNoDecay);
        add("bigram.table",{Big,D},Bigrams);add("bigram.lam",{},NoDecay);
        require(entries.size()==469&&size==390734174,"V1 tensor count mismatch");
    }
    bool train=false;
    void init(bool training,bool post=false){
        schema();train=training;
        store.init((training?size_t(5700):size_t(1890))<<20);
        for(auto* p:ordered){
            auto& a=*p;
            if(a.index)a.ids=store.get<I64>(a.n);
            else if(a.narrow)a.b=store.get<B>(a.n);
            else a.w=store.get<float>(a.n);
            if(a.rule==Embed)a.eff=store.get<float>(a.n);
            else if(a.project)a.b=store.get<B>(a.n);
            if(!train||a.rule==Fixed)continue;
            if(a.groups>1)a.stage=store.get<B>(a.n);
            if(a.narrow)a.bg=store.get<B>(a.n);
            else a.g=store.get<float>(a.n);
            if(a.rule==Memory||a.rule==Bigrams)a.v=store.get<float>(a.n/a.c);
            else if(a.rule==Muon&&!post){a.mb=store.get<B>(a.n);a.vb=store.get<B>(a.n);}
            else {a.m=store.get<float>(a.n);a.v=store.get<float>(a.n);}
        }
        CUDA1(cudaMemset(store.base,0,store.at));
    }
    void load(const string& file,Stream s){
        std::ifstream in(file,std::ios::binary);
        uint64_t bytes=0;in.read((char*)&bytes,8);
        require(bytes>1&&bytes<2097152,"bad weights header");
        string header(bytes,' ');in.read(header.data(),bytes);
        std::unique_ptr<json_object,decltype(&json_object_put)> doc(json_tokener_parse(header.c_str()),json_object_put);
        require(doc&&json_object_object_length(doc.get())==int(entries.size()),"unrecognized tensor set");
        vector<std::pair<size_t,size_t>> spans;
        vector<char> buf(16<<20);
        for(auto& entry:entries){
            const auto& name=entry.first;auto& a=entry.second;
            auto* x=json_object_object_get(doc.get(),name.c_str());
            require(x,"missing "+name);
            auto field=[&](const char* k){auto* j=json_object_object_get(x,k);require(j,"missing field "+name);return j;};
            string dtype=json_object_get_string(field("dtype"));
            auto* shape=field("shape");auto* offsets=field("data_offsets");
            require(dtype==(a.narrow?"BF16":a.index?"I64":"F32")&&json_object_array_length(shape)==a.shape.size()&&json_object_array_length(offsets)==2,"type "+name);
            auto get=[](json_object* p,int i){return json_object_get_int64(json_object_array_get_idx(p,i));};
            for(size_t j=0;j<a.shape.size();j++)require(get(shape,j)==a.shape[j],"shape "+name);
            int64_t b=get(offsets,0),e=get(offsets,1);
            require(b>=0&&e>b&&uint64_t(e-b)==a.bytes(),"size "+name);
            spans.emplace_back(b,e);
            in.seekg(8+bytes+b);
            for(size_t off=0;off<a.bytes();off+=buf.size()){
                size_t len=std::min(a.bytes()-off,buf.size());in.read(buf.data(),len);
                require(bool(in),"truncated "+name);
                CUDA1(cudaMemcpyAsync((char*)a.data()+off,buf.data(),len,cudaMemcpyHostToDevice,s));
                CUDA1(cudaStreamSynchronize(s));
            }
        }
        std::sort(spans.begin(),spans.end());size_t next=0;
        for(auto [b,e]:spans){require(next==b,"overlapping or missing weights");next=e;}
        require(8+bytes+next==fs::file_size(file),"unclaimed weights");
        for(int i:{3,7}){auto map=download((*this)["blocks."+std::to_string(i)+".mix.mome.row_of"].ids,V,s);
            for(auto id:map)require(id>=0&&id<32768,"invalid MoME mapping");}
    }
    void sync(Stream);
};
__global__ void effective(const float* w,const float* r,const float* c,int rows,int cols,int n,B* b,float* f){
    int j=blockIdx.x*blockDim.x+threadIdx.x;if(j>=n)return;
    float x=w[j];
    if(r)x=(1.f+r[j/cols])*x*(1.f+c[j/(rows*cols)*cols+j%cols]);
    if(f)f[j]=x;else b[j]=B(x);
}
void Params::sync(Stream s){
    for(auto* p:ordered)if(p->project)effective<<<divup(p->n),256,0,s>>>(p->w,p->row?p->row->w:nullptr,
        p->col?p->col->w:nullptr,p->r,p->c,p->n,p->b,p->eff);
}
struct Context {
    Params p;
    Stream s=nullptr;
    cublasHandle_t blas=nullptr;
    cublasLtHandle_t lt=nullptr;
    void* work=nullptr;
    std::map<array<int,3>,Attention*> plans;
    Arena permanent,tmp,slots;
    int n=0,docs=0,seq=0,chunks=0,width=1,sub=-1,bags=0;
    int *x=nullptr,*pos=nullptr,*cu=nullptr,*y=nullptr,*pick=nullptr,*prefix=nullptr;
    I64 *limits=nullptr,*index=nullptr,*offset=nullptr;
    bool train=false;
    string trace;
    void init(bool training,bool post=false,int rows=Width){
        CUDA1(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
        CUDA1(cublasLtCreate(&lt));
        CUDA1(cublasCreate(&blas));CUDA1(cublasSetStream(blas,s));
        p.init(training,post);
        permanent.init(size_t(240)<<20);
        work=permanent.get<char>(32u<<20);CUDA1(cublasSetWorkspace(blas,work,32u<<20));
        x=permanent.get<int>(rows*8);pos=permanent.get<int>(rows);cu=permanent.get<int>(rows+1);
        y=permanent.get<int>(rows*8);pick=permanent.get<int>(rows);prefix=permanent.get<int>(V);
        limits=permanent.get<I64>(rows+1);index=permanent.get<I64>(rows*2);offset=permanent.get<I64>(rows+1);
        tmp.init(size_t(training?5400:3600)<<20);
        slots.init(size_t(training?10240:1230)<<20);
    }
    ~Context(){
        for(auto [_,v]:plans)attention_destroy(v);
        if(lt)cublasLtDestroy(lt);
        if(blas)cublasDestroy(blas);
        if(s)cudaStreamDestroy(s);
    }
    Attention* plan(){
        auto& a=plans[{n,docs,seq}];
        if(!a)a=attention_create(n,docs,seq,H,2,K,Scale,s);
        require(a,"attention allocation");return a;
    }
    Param& operator[](const string& k){return p[k];}
    template<class T> void sample(const string& tag,const T* x,int count){
#ifdef CHECK_FIRST
        if(trace.empty())return;
        vector<T> bytes=download(x,count,s);
        vector<float> data(count);for(int j=0;j<count;j++)data[j]=float(bytes[j]);
        std::ofstream f(trace+"/"+tag,std::ios::binary);
        require(bool(f.write((char*)data.data(),size_t(count)*4)),tag);
#endif
    }
    void set(const int* ids,int size,const int* starts,int count,int stride,int align=256){
        require(size>0&&size<=Width&&count>0&&count<=size&&starts[0]==0&&starts[count]==size&&(stride==1||stride==8),"bad document layout");
        n=pad(size,align);width=stride;
        vector<int> z(starts,starts+count+1),positions(n),tokens(ids,ids+size*width);
        if(size<n)z.push_back(n);
        docs=int(z.size())-1;seq=0;tokens.resize(n*width);
        for(int a:tokens)require(a>=-(stride>1)&&a<V,"token out of range");
        vector<I64> m,off{0};
        for(int i=0;i<docs;i++){
            int len=z[i+1]-z[i];
            require(len>0&&len<=(train?2048:MaxLen),"invalid document boundary");
            seq=std::max(seq,len);
            for(int j=0;j<len;j++)positions[z[i]+j]=j;
            for(int j=0;j<divup(len,64);j++){m.push_back(i);m.push_back(j);}
            off.push_back(m.size()/2);
        }
        chunks=int(m.size()/2);
        vector<I64> z64(z.begin(),z.end());
        upload(x,tokens.data(),tokens.size(),s);upload(cu,z.data(),z.size(),s);upload(pos,positions.data(),n,s);
        upload(limits,z64.data(),z64.size(),s);upload(index,m.data(),m.size(),s);upload(offset,off.data(),off.size(),s);
        slots.at=tmp.at=0;plan();
    }
    void gemm(bool ta,bool tb,int m,int n,int k,const B* a,const B* b,void* out,bool fp32=false,float beta=0.f){
        float one=1;
        CUDA1(cublasGemmEx(blas,ta?CUBLAS_OP_T:CUBLAS_OP_N,tb?CUBLAS_OP_T:CUBLAS_OP_N,m,n,k,&one,
          a,CUDA_R_16BF,ta?k:m,b,CUDA_R_16BF,tb?n:k,&beta,out,fp32?CUDA_R_32F:CUDA_R_16BF,m,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
    }
    // Match PyTorch addmm's fused bias epilogue. Splitting the bias
    // into another kernel changes BF16 top-2 slot selection.
    void biased(Param& a,Param& bias,const B* input,B* output){
        Scope scope(tmp);
        B* bias16=tmp.get<B>(a.r);
        convert<<<divup(a.r),256,0,s>>>(bias.w,bias16,a.r);
        cublasLtMatmulDesc_t desc;
        cublasLtMatrixLayout_t w,x,y;
        cublasLtMatmulPreference_t pref;
        cublasOperation_t op=CUBLAS_OP_T;
        cublasLtEpilogue_t ep=CUBLASLT_EPILOGUE_BIAS;
        CUDA1(cublasLtMatmulDescCreate(&desc,CUBLAS_COMPUTE_32F,CUDA_R_32F));
        CUDA1(cublasLtMatmulDescSetAttribute(desc,CUBLASLT_MATMUL_DESC_TRANSA,&op,sizeof(op)));
        CUDA1(cublasLtMatmulDescSetAttribute(desc,CUBLASLT_MATMUL_DESC_EPILOGUE,&ep,sizeof(ep)));
        CUDA1(cublasLtMatmulDescSetAttribute(desc,CUBLASLT_MATMUL_DESC_BIAS_POINTER,&bias16,sizeof(bias16)));
        CUDA1(cublasLtMatrixLayoutCreate(&w,CUDA_R_16BF,a.c,a.r,a.c));
        CUDA1(cublasLtMatrixLayoutCreate(&x,CUDA_R_16BF,a.c,n,a.c));
        CUDA1(cublasLtMatrixLayoutCreate(&y,CUDA_R_16BF,a.r,n,a.r));
        CUDA1(cublasLtMatmulPreferenceCreate(&pref));
        size_t size=1u<<20;
        CUDA1(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&size,sizeof(size)));
        cublasLtMatmulHeuristicResult_t plan{};
        int found=0;float one=1,zero=0;
        CUDA1(cublasLtMatmulAlgoGetHeuristic(lt,desc,w,x,y,y,pref,1,&plan,&found));
        require(found==1,"no bias projection");
        CUDA1(cublasLtMatmul(lt,desc,&one,a.b,w,input,x,&zero,output,y,output,y,&plan.algo,work,size,s));
        cublasLtMatmulPreferenceDestroy(pref);cublasLtMatmulDescDestroy(desc);
        cublasLtMatrixLayoutDestroy(w);cublasLtMatrixLayoutDestroy(x);cublasLtMatrixLayoutDestroy(y);
    }
    B* fwd(const string& name,const B* input,B* out=nullptr){
        Param& a=p[name];
        if(!out)out=slots.get<B>(n*a.r);
        gemm(true,false,a.r,n,a.c,a.b,input,out);
        sample(name.substr(0,name.rfind('.')),out,n*a.r);
        return out;
    }
    void back(Param& a,const B* input,const B* dout,B* dx,bool add=false);
};
} // namespace first
