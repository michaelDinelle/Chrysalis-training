#pragma once
// Compact post-training branches. The same forward path
// serves training, validation, diagnostic packets and autoregressive reads.
#include <sstream>
#include <iomanip>
namespace first::work {
constexpr int R=32;
enum Kind { Linear=1, Memory=2, Two=3, Four=4, Adaptive=5, Sparse=6 };
constexpr int DOWN=0, UP=R*D, CONTEXT=UP+R*D, SHARED=CONTEXT+R,
    DEPTH=SHARED+R*R, ROUTER=DEPTH+R+1, SECOND=ROUTER+R+1, MAX=SECOND+R*R;
inline int parameters(int k){
    require(k>=Linear&&k<=Sparse,"unknown V5 residual geometry");
    return k==Linear?CONTEXT:k==Memory?SHARED:k<=Four?DEPTH:k==Adaptive?ROUTER:MAX;
}
// Preserve the entire parent representation. For these three separately
// named arms, contract only the learned correction, per token, before BF16
// rounding. Apply to every position, including held-out likelihood inputs.
constexpr float bound=.04f;
__device__ inline float contraction(float x2,float d2){
    float radius=bound*bound*x2;
    return x2>0.f?sqrtf(radius/(radius+d2)):0.f;
}
__global__ void bounded_forward(B* y,const float* x,const float* delta){
    int i=blockIdx.x*D+threadIdx.x;
    float h=x[i],d=delta[i];
    float x2=total(h*h),d2=total(d*d);
    y[i]=B(h+contraction(x2,d2)*d);
}
__global__ void bounded_gradient(const B* grad,const float* x,float* delta){
    int i=blockIdx.x*D+threadIdx.x;
    float h=x[i],d=delta[i],v=float(grad[i]);
    float x2=total(h*h),d2=total(d*d),dot=total(v*d);
    float r=bound*bound*x2+d2;
    delta[i]=r>0.f?contraction(x2,d2)*(v-d*dot/r):0.f;
}
struct Batch {
    int n,kind,real;
    const int* pos;
    float *w,*g,*x,*z,*states,*features,*delta,*grad,*dz,*dc;
    unsigned long long* counters;
    bool fitting,balance;
};
__device__ inline float sigmoid5(float x){return 1.f/(1.f+expf(-x));}
__device__ inline float sum32(float x){
    for(int m=16;m;m>>=1)x+=__shfl_xor_sync(0xffffffffu,x,m);
    return x;
}
__device__ inline float projection5(const float* a,float x){
    return sum32(a[threadIdx.x]*x)+a[R];
}
__device__ inline float prior(const float* z,const int* pos,int t,int j){
    int count=min(16,pos[t]);
    float x=0;
    for(int i=1;i<=count;++i)x+=z[(t-i)*R+j];
    return count?x/count:0.f;
}
__device__ inline float recur(const float* w,float state,bool transpose){
    // Each warp owns one position. No other request or future position
    // participates, including when the physical batch contains padding.
    int j=threadIdx.x;
    float a=0;
    #pragma unroll
    for(int k=0;k<R;++k){
        float b=__shfl_sync(0xffffffffu,state,k);
        a+=w[transpose?k*R+j:j*R+k]*b;
    }
    return a;
}
struct Route {
    int times,expert;
    float depth,gate,mix,confidence;
    __device__ Route(Batch b,float s):times(0),expert(0),depth(0),gate(0),mix(0),confidence(1) {
        if(b.kind<Two)return;
        depth=b.kind==Two?1.f:3.f; // number of refinements after initialization
        if(b.kind>=Adaptive){
            gate=sigmoid5(projection5(b.w+DEPTH,s));
            depth=fminf(3.f,fmaxf(0.f,3.5f*gate-.25f));
        }
        times=int(ceilf(depth));
        if(b.kind==Sparse){
            mix=sigmoid5(projection5(b.w+ROUTER,s));
            expert=mix>=.5f;
            confidence=expert?mix:1.f-mix;
        }
    }
    __device__ float step(int i)const{return fminf(1.f,depth-i);}
};
__global__ void project_forward(Batch b){
    int t=blockIdx.x,j=threadIdx.x,i=t*R+j;
    float s=b.z[i];
    if(b.kind>=Memory)s=tanhf(s+sigmoid5(b.w[CONTEXT+j])*prior(b.z,b.pos,t,j));
    float initial=s;
    b.states[i]=s;
    Route r(b,initial);
    const float* w=b.w+(r.expert?SECOND:SHARED);
    for(int l=0;l<r.times;l++){
        float h=tanhf(initial+recur(w,s,false));
        s+=.5f*r.step(l)*r.confidence*(h-s);
        b.states[(l+1)*b.n*R+i]=s;
    }
    b.features[i]=s;
    if(b.fitting&&!j){
        if(t<b.real){
            atomicAdd(b.counters+r.times,1ull);
            if(b.kind==Sparse&&r.times){
                atomicAdd(b.counters+4+r.expert,static_cast<unsigned long long>(r.times));
                if(b.balance)atomicAdd(b.counters+8+r.expert,static_cast<unsigned long long>(r.times));
            }
        }else{
            atomicAdd(b.counters+6,1ull);atomicAdd(b.counters+7,1ull+r.times);
        }
    }
}
// Apply feedback once per completed training packet. A busy second
// expert causes a negative logit shift on the next packet. Never use
// another document's routing counts inside the forward computation.
__global__ void route_feedback(float* p,const unsigned long long* counter){
    float left=float(counter[8]),right=float(counter[9]);
    if(left+right>0){
        float x=p[ROUTER+R]+.02f*(left-right)/(left+right);
        p[ROUTER+R]=fminf(8.f,fmaxf(-8.f,x));
    }
}
__global__ void add_output(B* y,const float* delta,int size){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<size)y[i]=B(float(y[i])+delta[i]);
}
__global__ void project_backward(Batch b){
    int t=blockIdx.x,j=threadIdx.x,i=t*R+j;
    float original=b.states[i],v=b.grad[i],skip=0.f,dDepth=0.f,dExpert=0.f;
    Route r(b,original);
    int table=r.expert?SECOND:SHARED;
    for(int l=r.times-1;l>=0;l--){
        float before=b.states[l*b.n*R+i];
        float h=tanhf(original+recur(b.w+table,before,false));
        float part=r.step(l);
        float u=.5f*part*r.confidence;
        float dh=v*u*(1.f-h*h);
        if(part<1.f)dDepth+=.5f*r.confidence*v*(h-before);
        dExpert+=.5f*part*v*(h-before);
        skip+=dh;
        #pragma unroll 4
        for(int k=0;k<R;k++){
            float x=__shfl_sync(0xffffffffu,before,k);
            atomicAdd(b.g+table+j*R+k,x*dh);
        }
        v=v*(1.f-u)+recur(b.w+table,dh,true);
    }
    v+=skip;
    if(b.kind>=Adaptive && r.depth>0 && r.depth<3.f){
        // Marginal charge per refinement, averaged over the packed
        // positions. The endpoint is piecewise smooth between full passes.
        float dx=(sum32(dDepth)+(t<b.real?.0002f/b.real:0.f))*3.5f*r.gate*(1.f-r.gate);
        atomicAdd(b.g+DEPTH+j,dx*original);
        if(!j)atomicAdd(b.g+DEPTH+R,dx);
        v+=b.w[DEPTH+j]*dx;
    }
    if(b.kind==Sparse){
        float dx=sum32(dExpert)*r.mix*(1.f-r.mix)*(r.expert?1.f:-1.f);
        atomicAdd(b.g+ROUTER+j,dx*original);
        if(!j)atomicAdd(b.g+ROUTER+R,dx);
        v+=b.w[ROUTER+j]*dx;
    }
    if(b.kind>=Memory){
        v*=1.f-original*original;
        float gate=sigmoid5(b.w[CONTEXT+j]);
        atomicAdd(b.g+CONTEXT+j,v*prior(b.z,b.pos,t,j)*gate*(1.f-gate));
    }
    b.dc[i]=v;
}
__global__ void context_backward(Batch b){
    int t=blockIdx.x,j=threadIdx.x,i=t*R+j;
    float v=0.f;
    // Transpose of the causal mean. pos=0 marks every new document.
    for(int k=1;k<=16&&t+k<b.n;k++){
        int p=b.pos[t+k];
        if(p<k)break;
        v+=b.dc[i+k*R]/min(16,p);
    }
    b.dz[i]=b.dc[i]+sigmoid5(b.w[CONTEXT+j])*v;
}
__global__ void magnitude(const float* g,int count,float* stats){
    float v=0;
    for(int i=threadIdx.x;i<count;i+=blockDim.x)v+=g[i]*g[i];
    v=total(v);
    if(!threadIdx.x)stats[1]=sqrtf(v);
}
__global__ void update5(float* w,float* m,float* v,const float* g,int count,float lr,float mscale,float vscale,const float* stats){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count){
        float x=g[i]*fminf(1.f,.5f/fmaxf(1e-9f,stats[1]));
        m[i]=.9f*m[i]+.1f*x;
        v[i]=.98f*v[i]+.02f*x*x;
        w[i]-=lr*(m[i]*mscale/(sqrtf(v[i]*vscale)+1e-8f)+.01f*w[i]);
    }
}
inline void mm(Network& m,bool at,bool bt,int rows,int cols,int common,const float* a,const float* b,float* c){
    const float one=1,zero=0;
    CUDA1(cublasSgemm(m.blas,at?CUBLAS_OP_T:CUBLAS_OP_N,bt?CUBLAS_OP_T:CUBLAS_OP_N,
        rows,cols,common,&one,a,at?common:rows,b,bt?cols:common,&zero,c,rows));
}
// Isolate the placement of learning. The selective profiles
// update existing V1 tensors and add no inference layers. The earlier
// shared profiles continue to exclude experts, routers and readouts.
inline bool selected(const Param& p,int profile){
    const auto& n=p.name;
    if(p.rule==Fixed)return false;
    if(profile>=14){
        const bool output=n=="norm.w"||n=="final_dar"||n=="head.weight"||n.rfind("pointer.",0)==0;
        const bool experts=n.rfind("blocks.7.mlp.w_",0)==0||n.rfind("blocks.7.mlp.mult_",0)==0;
        return (profile!=15 && output)||(profile!=14 && experts);
    }
    if(n.rfind("blocks.",0)!=0||n.find(".mome.")!=string::npos)return false;
    if(profile==12&&n.rfind("blocks.6.",0)!=0&&n.rfind("blocks.7.",0)!=0)return false;
    return n.find(".mlp.router.")==string::npos&&n.find(".mlp.w_")==string::npos&&
           n.find(".mlp.mult_")==string::npos;
}
__global__ void occupied(unsigned long long* totals,int used,int all){
    totals[0]+=used;totals[6]+=all-used;totals[7]+=all-used;
}
// Compare the actual post-Adam proposal against a fresh retention gradient.
// The selective profile uses current, first and second only for serialization
// at step boundaries. During the update they can stage w0, g and delta.
__global__ void displaced(float* x,const float* baseline,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)x[i]-=baseline[i];
}
__global__ void remove_conflict(float* weights,const float* g,float scale,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)weights[i]=fmaf(-scale,g[i],weights[i]);
}
struct Workspace {
    bool capturing=false,project=false;
    double before=0,after=0;
    void snapshot_gradient(Network& m){
        require(profile==13&&capturing,"invalid projection source");
        trained.swap(m.p.ordered);pull_back(m);trained.swap(m.p.ordered);
        transfer(m,true,false);
        int offset=0;
        for(auto* a:trained){
            require(a->g&&!a->narrow,"missing protection gradient");
            CUDA1(cudaMemcpyAsync(first+offset,a->g,sizeof(float)*a->n,cudaMemcpyDeviceToDevice,m.s));offset+=a->n;
        }
        require(offset==count,"incomplete retention gradient");
        for(auto* a:m.p.ordered)if(a->rule!=Fixed){
            if(a->narrow)clear(a->bg,a->n,m.s);else clear(a->g,a->n,m.s);
        }
    }
    float dot(Network& m,const float* x){
        float v=0;
        CUDA1(cublasSdot(m.blas,count,first,1,x,1,&v));
        require(std::isfinite(v),"nonfinite protection metric");
        return v;
    }
    float directional(Network& m){
        int offset=0;
        for(auto* a:trained){
            CUDA1(cudaMemcpyAsync(second+offset,a->w,sizeof(float)*a->n,cudaMemcpyDeviceToDevice,m.s));offset+=a->n;
        }
        displaced<<<divup(count),256,0,m.s>>>(second,current,count);
        return dot(m,second);
    }
    void constrain(Network& m){
        before=directional(m);after=before;
        if(before<=0.0)return;
        const float norm=dot(m,first);
        require(norm>0&&std::isfinite(float(before/norm)),"invalid retention norm");
        int offset=0;
        for(auto* a:trained){
            remove_conflict<<<divup(a->n),256,0,m.s>>>(a->w,first+offset,float(before/norm),a->n);
            offset+=a->n;
        }
        CUDA1(cudaPeekAtLastError());m.p.sync(m.s);
        after=directional(m);
    }
    Batch b{};
    float *storage=nullptr,*current=nullptr,*snapshot=nullptr,*first=nullptr,*second=nullptr;
    int count=0,profile=0;
    bool observing=false;
    string basis;
    vector<Param*> trained;
    bool selective()const{return profile>=12;}
    // Model and moments use the same stable order as Params::schema.
    // Pack only at a durable boundary. The optimizer runs in place.
    void transfer(Network& m,bool saving,bool moments_only){
        if(!selective())return;
        int offset=0;
        for(auto* a:trained){
            auto copy=[&](float* pack,float* live){
                require(live&&offset+a->n<=count,"missing trained tensor");
                CUDA1(cudaMemcpyAsync(saving?pack+offset:live,saving?live:pack+offset,4*a->n,cudaMemcpyDeviceToDevice,m.s));
            };
            if(moments_only){copy(first,a->m);copy(second,a->v);}
            else copy(current,a->w);
            offset+=a->n;
        }
        require(offset==count,"partial checkpoint geometry");
        if(!saving&&!moments_only)m.p.sync(m.s);
    }
    ~Workspace(){if(storage)cudaFree(storage);}
    void init(Network& m,int kind,const string& root){
        require(!storage,"workspace already open");
        basis=root+"/source/foundation.safetensors";
        profile=kind;b.balance=kind==10 || kind==11;
        if(selective()){
            for(auto* a:m.p.ordered)if(selected(*a,profile)){
                require(a->w&&!a->narrow&&a->rule!=::first::Memory&&(a->groups==1||(profile>=15&&a->groups==E)),"invalid block tensor");
                if(a->row)require(selected(*a->row,profile)&&selected(*a->col,profile),"missing paired scale");
                trained.push_back(a);count+=a->n;
            }
            require((kind==12&&count==1961488)||(kind==13&&count==8255320)||
                (kind==14&&count==16844161)||(kind==15&&count==15855616)||(kind==16&&count==32699777),"unexpected V1 schema");
            // Output and joint selections have odd lengths. Align the device
            // scratch and its 64-bit counters independently of the disk format.
            const size_t stride=(size_t(count)+3)&~size_t(3);
            size_t floats=3*stride+16;
            CUDA1(cudaMalloc(&storage,floats*sizeof(float)));
            clear(storage,floats,m.s);
            current=storage;first=current+stride;second=first+stride;
            b.counters=reinterpret_cast<unsigned long long*>(second+stride);
            return;
        }
        if(kind>6)kind=profile==7?Linear:profile==8?Memory:Sparse;
        count=parameters(kind);b.kind=kind;
        size_t n=Width;
        size_t floats=5*MAX+2*n*D+9*n*R+20;
        CUDA1(cudaMalloc(&storage,floats*sizeof(float)));
        clear(storage,floats,m.s);
        auto* p=storage;
        auto take=[&](size_t n){auto* a=p;p+=n;return a;};
        b.w=current=take(MAX);snapshot=take(MAX);first=take(MAX);second=take(MAX);b.g=take(MAX);
        b.x=take(n*D);b.delta=take(n*D);
        b.z=take(n*R);b.states=take(4*n*R);b.features=take(n*R);
        b.grad=take(n*R);b.dz=take(n*R);b.dc=take(n*R);
        b.counters=reinterpret_cast<unsigned long long*>(take(20));
        require(size_t(p-storage)<=floats,"workspace storage overflow");
        vector<float> init(count,0.f);
        std::mt19937 rng(821703);std::normal_distribution<float> normal;
        for(int i=DOWN;i<UP;i++)init[i]=normal(rng)/sqrtf(float(D));
        if(kind>=Two)for(int i=0;i<R*R;i++)init[SHARED+i]=.35f*normal(rng)/sqrtf(float(R));
        if(kind>=Adaptive)for(int i=0;i<R;i++)init[DEPTH+i]=normal(rng)/sqrtf(float(R));
        if(kind==Sparse){
            for(int i=0;i<R;i++)init[ROUTER+i]=normal(rng)/sqrtf(float(R));
            for(int i=0;i<R*R;i++)init[SECOND+i]=.35f*normal(rng)/sqrtf(float(R));
        }
        upload(current,init.data(),count,m.s);CUDA1(cudaStreamSynchronize(m.s));
    }
    void observe(int k,Stream s){
        if(selective()){observing=k!=0;return;}
        if(k==2)CUDA1(cudaMemcpyAsync(snapshot,current,count*sizeof(float),cudaMemcpyDeviceToDevice,s));
        observing=k!=0;b.w=k>=2?snapshot:current;
    }
    void forward(Network& m){
        require(storage&&m.n>0&&m.n<=Width,"no active workspace");
        int n=m.n;b.n=n;b.pos=m.pos;b.fitting=m.train&&!observing;
        if(selective())return;
        convert<<<divup(n*D),256,0,m.s>>>(m.hidden,b.x,n*D);
        mm(m,false,false,R,n,D,b.w+DOWN,b.x,b.z);
        if(b.fitting&&b.balance)clear(b.counters+8,2,m.s);
        project_forward<<<n,R,0,m.s>>>(b);
        mm(m,false,false,D,n,R,b.w+UP,b.features,b.delta);
        if(profile>6&&profile!=10)bounded_forward<<<n,D,0,m.s>>>(m.hidden,b.x,b.delta);
        else add_output<<<divup(n*D),256,0,m.s>>>(m.hidden,b.delta,n*D);
        CUDA1(cudaPeekAtLastError());
    }
    void backward(Network& m,const B* grad,int tick,float lr,float* stats){
        int n=m.n;
        require(b.fitting&&b.n==n&&(selective()||b.w==current),"attempted workspace update on observation weights");
        if(selective()){
            m.backward(grad);m.tmp.at=0;
            if(capturing){snapshot_gradient(m);return;}
            // Only the selected gradients participate in clipping and Adam.
            trained.swap(m.p.ordered);
            try{optimize(m,Rates{tick,1,0,lr,.5f,true},stats);}
            catch(...){trained.swap(m.p.ordered);throw;}
            trained.swap(m.p.ordered);
            if(project)constrain(m);
            occupied<<<1,1,0,m.s>>>(b.counters,b.real,n);
            CUDA1(cudaPeekAtLastError());return;
        }
        clear(b.g,count,m.s);
        if(profile>6&&profile!=10)bounded_gradient<<<n,D,0,m.s>>>(grad,b.x,b.delta);
        else convert<<<divup(n*D),256,0,m.s>>>(grad,b.delta,n*D);
        mm(m,false,true,D,R,n,b.delta,b.features,b.g+UP);
        mm(m,true,false,R,n,D,b.w+UP,b.delta,b.grad);
        project_backward<<<n,R,0,m.s>>>(b);
        if(b.kind>=Memory)context_backward<<<n,R,0,m.s>>>(b);
        mm(m,false,true,R,D,n,b.kind>=Memory?b.dz:b.dc,b.x,b.g+DOWN);
        magnitude<<<1,256,0,m.s>>>(b.g,count,stats);
        update5<<<divup(count),256,0,m.s>>>(current,first,second,b.g,count,lr,1.f/(1.f-powf(.9f,tick)),
            1.f/(1.f-powf(.98f,tick)),stats);
        if(b.balance)route_feedback<<<1,1,0,m.s>>>(current,b.counters);
        CUDA1(cudaPeekAtLastError());
    }
    string header()const{
        std::ostringstream f;
        f<<"{\"workspace.v5."<<profile<<"\":{\"dtype\":\"F32\",\"shape\":["<<count<<"],\"data_offsets\":[0,"<<4*count<<"]}}";
        auto text=f.str();text.resize(pad(text.size(),8),' ');return text;
    }
    void save(Network& m,const fs::path& dir,Counters meta){
        transfer(m,true,false);
        auto data=download(current,count,m.s);
        for(float x:data)require(std::isfinite(x),"nonfinite adapter");
        auto counters=download(b.counters,8,m.s);
        auto hdr=header();uint64_t len=hdr.size();
        std::ofstream f(dir/"model.safetensors",std::ios::binary);
        f.exceptions(std::ios::failbit|std::ios::badbit);
        f.write((const char*)&len,8);f.write(hdr.data(),len);f.write((const char*)data.data(),4*count);f.close();
        std::ofstream d(dir/"meta.json");
        d.exceptions(std::ios::failbit|std::ios::badbit);
        d<<"{\"step\":"<<meta[0]<<",\"tokens_seen\":"<<meta[2]<<",\"config\":{\"d\":256,\"layers\":8,\"d_ff\":640},"
            <<"\"train_ns\":"<<meta[1]<<",\"targets\":"<<meta[3]<<",\"bag_updates\":"<<meta[4]
            <<",\"workspace\":"<<profile<<",\"rank\":"<<(selective()?0:R)<<",\"trained\":"<<count<<",\"passes\":[";
        for(int i=0;i<4;i++)d<<(i?",":"")<<counters[i];
        d<<"],\"expert_passes\":["<<counters[4]<<","<<counters[5]<<"],\"padding\":"<<counters[6]<<",\"padding_passes\":"<<counters[7]<<"}\n";d.close();
    }
    vector<float> read_weights(const string& path){
        auto text=header();
        auto bytes=read<char>(path+"/model.safetensors");
        uint64_t n=0;
        require(bytes.size()==8+text.size()+4*count,"adapter file size");
        memcpy(&n,bytes.data(),8);
        require(n==text.size()&&!memcmp(bytes.data()+8,text.data(),n),"adapter type or geometry mismatch");
        vector<float> w(count);memcpy(w.data(),bytes.data()+8+n,4*count);
        for(float x:w)require(std::isfinite(x),"invalid workspace tensor");
        return w;
    }
    void load(Network& m,const string& path){
        auto w=read_weights(path);
        upload(current,w.data(),count,m.s);transfer(m,false,false);CUDA1(cudaStreamSynchronize(m.s));
    }
    // RL has two distinct networks. Restore the sampled policy and the
    // immutable reference from the same foundation and exact compact tensors.
    void policy(Network& m,Params& ref,const string& path){
        const auto dir=fs::path(path);
        const auto source=dir.parent_path()/"source";
        require(profile==13 && dir.filename()=="final" && !fs::is_symlink(dir) &&
            !fs::is_symlink(dir/"model.safetensors"),"invalid policy origin");
        if(fs::equivalent(dir/"model.safetensors",basis)){
            require(!fs::exists(source/"workspace"),"compact input cannot be the full reference");
            ref.load(basis,m.s);ref.sync(m.s);CUDA1(cudaStreamSynchronize(m.s));
            return;
        }
        require(!fs::is_symlink(source/"foundation.safetensors") &&
            fs::equivalent(source/"foundation.safetensors",basis),"invalid compact policy origin");
        require(read<char>((source/"workspace").string())==vector<char>{'1','3','\n'},"wrong policy profile");
        auto w=read_weights(path);
        ref.load(basis,m.s);
        int off=0,j=0;
        for(auto* a:ref.ordered)if(selected(*a,profile)){
            require(j<int(trained.size()) && a->name==trained[j]->name && a->n==trained[j]->n &&
                a->w && a->w!=trained[j]->w && off+a->n<=count,"policy mapping mismatch");
            upload(a->w,w.data()+off,a->n,m.s);
            off+=a->n;++j;
        }
        require(off==count && j==int(trained.size()),"incomplete reference");
        ref.sync(m.s);CUDA1(cudaStreamSynchronize(m.s));
    }
    void moments(Network& m,const fs::path& dir,bool saving){
        const int bytes=2*count*4+8*8;
        vector<char> raw(bytes);
        if(saving){
            transfer(m,true,true);
            CUDA1(cudaMemcpyAsync(raw.data(),first,count*4,cudaMemcpyDeviceToHost,m.s));
            CUDA1(cudaMemcpyAsync(raw.data()+count*4,second,count*4,cudaMemcpyDeviceToHost,m.s));
            CUDA1(cudaMemcpyAsync(raw.data()+2*count*4,b.counters,64,cudaMemcpyDeviceToHost,m.s));
            CUDA1(cudaStreamSynchronize(m.s));
            std::ofstream f(dir/"optimizer",std::ios::binary);
            f.exceptions(std::ios::badbit|std::ios::failbit);f.write(raw.data(),bytes);f.close();
        }else{
            raw=read<char>((dir/"optimizer").string());
            require(raw.size()==size_t(bytes),"invalid workspace optimizer");
            CUDA1(cudaMemcpyAsync(first,raw.data(),count*4,cudaMemcpyHostToDevice,m.s));
            CUDA1(cudaMemcpyAsync(second,raw.data()+count*4,count*4,cudaMemcpyHostToDevice,m.s));
            CUDA1(cudaMemcpyAsync(b.counters,raw.data()+2*count*4,64,cudaMemcpyHostToDevice,m.s));
            transfer(m,false,true);
            CUDA1(cudaStreamSynchronize(m.s));
        }
    }
};
inline std::unique_ptr<Workspace> adapter;
inline void initialize(Network& m,const string& root){
    auto cfg=read<char>(root+"/source/workspace");
    int kind=0;
    if(cfg.size()==2&&cfg[0]>='1'&&cfg[0]<='9'&&cfg[1]=='\n')kind=cfg[0]-'0';
    if(cfg.size()==3&&cfg[0]=='1'&&(cfg[1]>='0'&&cfg[1]<='6')&&cfg[2]=='\n')kind=10+cfg[1]-'0';
    require(kind>0,"missing or invalid adapter identity");
    adapter=std::make_unique<Workspace>();adapter->init(m,kind,root);
}
inline Counters restore(Network& m,const string& path,bool from_base){
    if(from_base && !getenv1("CH_POLICY_REF").empty()){
        require(adapter->profile==13 && path==getenv1("CH_POLICY_REF"),"policy origin mismatch");
        from_base=fs::equivalent(path+"/model.safetensors",adapter->basis);
    }
    if(from_base)require(fs::equivalent(path+"/model.safetensors",adapter->basis),"wrong frozen parent");
    m.p.load(adapter->basis,m.s);m.p.sync(m.s);
    if(!from_base)adapter->load(m,path);
    CUDA1(cudaStreamSynchronize(m.s));
    return load_counters(path);
}
}
namespace first {
void working_memory(Network& m){work::adapter->forward(m);}
}
