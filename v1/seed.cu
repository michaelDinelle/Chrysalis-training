#include "state.cuh"
// V1 initializes on CPU with a fixed MT19937 stream. These standalone
// vector math routines are headers only, with no framework ABI.
#define CPU_CAPABILITY_AVX2
#include <ATen/native/cpu/avx_mathfun.h>
#undef CPU_CAPABILITY_AVX2

namespace first {
namespace {
struct Generator {
    std::mt19937 rng{0};
    float uniform(float low,float high){
        float r=float(rng()&0xffffffu)*0x1p-24f;
        return std::fma(r,high-low,low);
    }
    void fill(vector<float>& a,double radius){
        for(float& x:a)x=uniform(float(-radius),float(radius));
    }
    void normal(float* a,int n){
        require(n%16==0,"V1 normal length");
        for(int i=0;i<n;i+=16){
            float u[16];
            for(float& v:u)v=uniform(0,1);
            auto r=_mm256_sub_ps(_mm256_set1_ps(1),_mm256_loadu_ps(u));
            auto radius=_mm256_sqrt_ps(_mm256_mul_ps(_mm256_set1_ps(-2),log256_ps(r)));
            auto angle=_mm256_mul_ps(_mm256_set1_ps(6.283185307179586f),_mm256_loadu_ps(u+8));
            __m256 s,c;
            sincos256_ps(angle,&s,&c);
            _mm256_storeu_ps(a+i,_mm256_mul_ps(radius,c));
            _mm256_storeu_ps(a+i+8,_mm256_mul_ps(radius,s));
        }
    }
};
bool ends(const string& s,const string& suffix){return s.size()>=suffix.size()&&s.compare(s.size()-suffix.size(),suffix.size(),suffix)==0;}
}
void initialize_seed(Params& p,Stream stream,const string& root){
    auto row=read<uint16_t>(root+"/tokenizer/mome_rows.npy");
    require(row.size()==V+64&&reinterpret_cast<char*>(row.data())[0]==char(0x93),"bad MoME index");
    vector<int64_t> map(row.begin()+64,row.end());
    for(auto i:map)require(i>=0&&i<32768,"bad vocabulary row");
    Generator gen;
    for(Param* entry:p.ordered){
        auto& a=*entry;
        const auto& k=a.name;
        if(a.index){upload(a.ids,map.data(),V,stream);continue;}
        // Even a zero-initialized linear layer consumes its default draw.
        if(a.narrow||a.rule==Fixed||a.rule==Mult||ends(k,"w_down"))continue;
        vector<float> u(a.n);
        if(a.rule==Embed)gen.normal(u.data(),a.n);
        else if(a.rule==Query){
            gen.normal(u.data(),D);
            float squared=0;for(int j=0;j<D;j++)squared+=u[j]*u[j];
            for(int j=0;j<D;j++){u[j]=u[j]/std::sqrt(squared)*2.e-5f;u[D+j]=-u[j];}
        }else if(k=="pointer.sink"){
            gen.normal(u.data(),K);for(auto& v:u)v*=float(1./std::sqrt(double(K)));
        }else if(k=="pointer.gain")u[0]=1;
        else if(k=="bigram.lam")u[0]=.1f;
        else if(ends(k,".keep_bias"))u[0]=4;
        else if(ends(k,".scale")||ends(k,".keep_scale"))std::fill(u.begin(),u.end(),.01f);
        else if(ends(k,".A_log"))for(auto& v:u)v=std::log(gen.uniform(1,16));
        else if(ends(k,".dt_bias"))for(auto& v:u){
            float dt=std::exp(gen.uniform(float(std::log(.001)),float(std::log(.1))));
            v=dt+std::log(-std::expm1(-dt));
        }
        else if(ends(k,".conv.weight"))gen.fill(u,.5);
        else if(k=="pointer.qk"||a.rule==Memory)gen.fill(u,std::sqrt(3./D));
        else if(a.project){
            gen.fill(u,1./std::sqrt(double(a.c)));
            bool full=k.find("blocks.3.")==0||k.find("blocks.7.")==0;
            if(full&&(ends(k,".mix.qkv.weight")||ends(k,".mix.o.weight"))){
                float factor=float(std::sqrt(3.*a.c/D)/2.);
                for(float& v:u)v*=factor;
            }
            if(k=="head.weight"||ends(k,".down.weight")||ends(k,".n1.up.weight")||ends(k,".n2.up.weight")||
               (!full&&ends(k,".mix.o.weight"))||ends(k,".mome.gate.weight")||ends(k,".mome.mix.weight")){
                if(!ends(k,".n1.down.weight")&&!ends(k,".n2.down.weight"))std::fill(u.begin(),u.end(),0.f);
            }
        }
        upload(a.w,u.data(),u.size(),stream);
        CUDA1(cudaStreamSynchronize(stream));
    }
    p.sync(stream);
}
}
