// Directional finite differences against an independent double-precision
// CPU calculation of the context, tied recurrence, depth and sparse gate.
#include "engine.cu"
#include <iostream>
using std::vector;
using std::string;
using first::require;
namespace w=first::work;
constexpr int rows5=13, valid5=11, channels=w::R;
constexpr int offsets[rows5]={0,1,2,3,4,0,1,2,3,4,5,0,1};
using Row5=std::array<double,channels>;
double sigma5(double x){return 1./(1.+std::exp(-x));}
double objective5(int kind,const vector<double>& p,const vector<double>& z,const vector<double>& back,vector<double>* values){
    double result=0;
    for(int t=0;t<valid5;t++){
        Row5 init{};
        for(int j=0;j<channels;j++){
            double avg=0;
            for(int k=t-offsets[t];k<t;k++)avg+=z[k*channels+j];
            if(offsets[t])avg/=offsets[t];
            init[j]=kind==1?z[t*channels+j]:std::tanh(z[t*channels+j]+sigma5(p[w::CONTEXT+j])*avg);
        }
        auto gate=[&](int offset){
            double x=p[offset+channels];
            for(int j=0;j<channels;j++)x+=p[offset+j]*init[j];
            return sigma5(x);
        };
        double depth=kind<=2?0.:kind==3?1.:3.;
        if(kind>=5){
            depth=std::clamp(3.5*gate(w::DEPTH)-.25,0.,3.);
            result+=.0002*depth/valid5;
        }
        double expert=kind==6?gate(w::ROUTER):0.;
        int matrix=expert>=.5?w::SECOND:w::SHARED;
        Row5 state=init;
        while(depth>0.){
            Row5 next{};
            for(int j=0;j<channels;j++){
                double input=init[j];
                for(int i=0;i<channels;i++)input+=state[i]*p[matrix+j*channels+i];
                double step=.5*std::min(1.,depth)*std::max(expert,1.-expert);
                next[j]=state[j]+step*(std::tanh(input)-state[j]);
            }
            state=next;depth-=1.;
        }
        for(int j=0;j<channels;j++){
            if(values)values->push_back(state[j]);
            result+=state[j]*back[t*channels+j];
        }
    }
    return result;
}
int main(){
    constexpr int nr=rows5*channels;
    using namespace first::work;
    w::Batch b{};b.n=rows5;b.real=valid5;b.fitting=true;
    int* pos=nullptr;
    CUDA1(cudaMallocManaged(&pos,rows5*sizeof(int)));
    std::copy_n(offsets,rows5,pos);b.pos=pos;
    CUDA1(cudaMallocManaged(&b.counters,10*sizeof(unsigned long long)));
    auto mem=[](int n){float* p=nullptr;CUDA1(cudaMallocManaged(&p,n*sizeof(float)));return p;};
    b.w=mem(MAX);b.g=mem(MAX);b.z=mem(nr);b.grad=mem(nr);b.states=mem(4*nr);b.features=mem(nr);b.dz=mem(nr);b.dc=mem(nr);
    std::mt19937 r(87231);std::normal_distribution<float> randn;
    for(int j=0;j<nr;j++){b.z[j]=randn(r);b.grad[j]=j>=valid5*channels?0.f:.1f*randn(r);}
    for(int j=0;j<MAX;j++)b.w[j]=randn(r)*.16f;
    {
        // Compare the derivative of the norm cap with central differences
        // of an independently computed objective on a high-gain update.
        float* x=mem(first::D);float* delta=mem(first::D);
        first::B *dy,*h;
        CUDA1(cudaMallocManaged(&dy,first::D*sizeof(first::B)));
        CUDA1(cudaMallocManaged(&h,first::D*sizeof(first::B)));
        vector<double> v(first::D);
        for(int i=0;i<first::D;i++){
            x[i]=float(first::B(randn(r)));v[i]=delta[i]=randn(r)*.5f;
            dy[i]=first::B(randn(r)*.1f);
        }
        bounded_forward<<<1,first::D>>>(h,x,delta);
        bounded_gradient<<<1,first::D>>>(dy,x,delta);
        CUDA1(cudaDeviceSynchronize());
        auto cpu=[&](){
            double r2=0,d2=0,dot=0;
            for(int i=0;i<first::D;i++){r2+=.0016*double(x[i])*x[i];d2+=v[i]*v[i];dot+=v[i]*float(dy[i]);}
            return dot*sqrt(r2/(r2+d2));
        };
        double err=0,before=0,after=0;
        for(int i=0;i<first::D;i++){
            double old=v[i];
            v[i]=old+1.e-5;double right=cpu();
            v[i]=old-1.e-5;double left=cpu();
            v[i]=old;
            err=std::max(err,std::abs((right-left)/2.e-5-delta[i]));
            double gap=float(h[i])-x[i];
            before+=double(x[i])*x[i];after+=gap*gap;
        }
        std::cout<<"max_abs_cap_gradient="<<err<<" relative_change_bf16="<<sqrt(after/before)<<std::endl;
        require(err<1.e-6 && after>0. && sqrt(after/before)<.044,"incorrect norm cap");
    }
    {
        float v=b.w[ROUTER+channels];
        b.counters[8]=1;b.counters[9]=19;
        route_feedback<<<1,1>>>(b.w,b.counters);CUDA1(cudaDeviceSynchronize());
        require(std::abs((b.w[ROUTER+channels]-v)+.018f)<1.e-6,"wrong sign on expert load feedback");
        b.counters[8]=19;b.counters[9]=1;
        route_feedback<<<1,1>>>(b.w,b.counters);CUDA1(cudaDeviceSynchronize());
        require(std::abs(b.w[ROUTER+channels]-v)<1.e-6,"asymmetric expert feedback");
        b.counters[8]=b.counters[9]=0;
        route_feedback<<<1,1>>>(b.w,b.counters);CUDA1(cudaDeviceSynchronize());
        require(std::abs(b.w[ROUTER+channels]-v)<1.e-6,"empty packet changed router");
    }
    for(int k=1;k<=6;k++){
        b.kind=k;
        std::fill_n(b.counters,8,0ull);std::fill_n(b.g,MAX,0.f);
        project_forward<<<rows5,channels>>>(b);
        project_backward<<<rows5,channels>>>(b);
        if(k>1)context_backward<<<rows5,channels>>>(b);
        CUDA1(cudaDeviceSynchronize());
        vector<double> p(b.w,b.w+MAX),z(b.z,b.z+nr),dy(b.grad,b.grad+nr),out;
        objective5(k,p,z,dy,&out);
        double err=0,grad=0;
        for(int j=0;j<valid5*channels;j++)err=std::max(err,std::abs(b.features[j]-out[j]));
        auto diff=[&](vector<double>& a,int j,double g){
            const double old=a[j],h=.00001;
            a[j]=old+h;double right=objective5(k,p,z,dy,nullptr);
            a[j]=old-h;double left=objective5(k,p,z,dy,nullptr);
            a[j]=old;
            double ref=(right-left)/(2*h);
            require(std::isfinite(ref)&&std::isfinite(g),"invalid gradient");
            grad=std::max(grad,std::abs(ref-g));
        };
        for(int j=0;j<nr;j++)diff(z,j,k==1?b.dc[j]:b.dz[j]);
        for(int j=CONTEXT;j<parameters(k);j++)diff(p,j,b.g[j]);
        auto nrouted=b.counters[1]+2*b.counters[2]+3*b.counters[3];
        require(b.counters[0]+b.counters[1]+b.counters[2]+b.counters[3]==valid5&&b.counters[6]==2,"padding counted as data");
        if(k==Sparse)require(b.counters[4]&&b.counters[5]&&b.counters[4]+b.counters[5]==nrouted,"route coverage");
        if(k>=Adaptive)require(nrouted>0&&nrouted<3*valid5,"depth controls ineffective");
        std::cout<<"workspace="<<k<<" max_abs_forward="<<err<<" max_abs_gradient="<<grad<<" refinements="<<nrouted<<std::endl;
        require(err<2.e-6 && grad<3.e-6,"numeric parity");
    }
}
