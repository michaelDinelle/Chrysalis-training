// Explicit post-training and benchmark entry points. The host provides the
// packed documents, response mask, sampling keys and (possibly signed) credit.
// No dataset access, answer extraction or model selection in this layer.
namespace post {
constexpr int MaxRows=256;

struct Packed {
    Model& m;
    int nt,docs,padded;
    vector<int> ids,targets,positions,cu,last;
    Packed(Model& model,const int* x,int n,const int* bounds,int k,int pad)
        :m(model),nt(n),docs(k),padded(blocks(n,pad)*pad) {
        fail_if(!x||!bounds||k<1||k>n||n<1||n>m.cap||padded>m.cap||
                bounds[0]||bounds[k]!=n||m.world!=1,"invalid packed post-training input");
        // A masked tail is a separate document, split at the context limit.
        ids.assign(x,x+n);ids.resize(padded);
        positions.resize(padded);targets.assign(padded,-1);last.resize(k);
        cu.assign(bounds,bounds+k+1);
        while(cu.back()<padded)cu.push_back(std::min(cu.back()+SEQ,padded));
        int longest=0;
        for(int i=0;i<int(cu.size())-1;i++){
            const int a=cu[i],b=cu[i+1];
            fail_if(a<0||b<=a||b>padded||b-a>SEQ,"invalid packed boundary");
            longest=std::max(longest,b-a);
            if(i<k)last[i]=b-1;
            for(int j=a;j<b;j++){
                fail_if((unsigned)ids[j]>=VOC,"invalid token ID");
                positions[j]=j-a;
                if(i<k && j+1<b)targets[j]=ids[j+1];
            }
        }
        m.n=padded;m.stride=1;m.passes=m.c.loops;
        m.maxseq=bucket(longest,64);m.nseq=bucket(int(cu.size())-1,64);
        fail_if(m.nseq>m.cap,"too many sequences");cu.resize(m.nseq+1,padded);
        auto upload=[&](int* d,const vector<int>& a){
            CU(cudaMemcpyAsync(d,a.data(),a.size()*sizeof(int),cudaMemcpyHostToDevice,m.s));
        };
        upload(m.x,ids);upload(m.pos,positions);upload(m.cu,cu);
        m.cache.prefix.clear();
    }
};

// Greedy or exact categorical draws from the normalized neural + copy mixture.
// The sparse correction reuses the SAME noise for the corresponding vocabulary
// item. Re-evaluating that item can only raise its score. No top-k truncation.
__device__ inline float draw(float logp,unsigned j,unsigned seed,float temp){
    if(!temp)return logp;
    const unsigned r=mix32(seed^j);
    float u=(float(r>>9)+.5f)*(1.f/8388608.f);
    return logp-temp*logf(-logf(u));
}
__device__ inline void choose(float p,int j,float& v,int& id){
    if(p>v||(p==v&&j<id)){v=p;id=j;}
}
__global__ void next_token(const B* head,const int* keys,const float* probs,const float* gates,
                           const int* seeds,float temp,int* ids,float* entropy){
    int r=blockIdx.x,t=threadIdx.x;
    const B* row=head+size_t(r)*VOC;
    const int* key=keys+r*localcp::W;
    __shared__ float sums[256],best[256],moment[256];
    __shared__ int out[256];
    const unsigned seed=unsigned(seeds[r]);
    float z=0.f,weighted=0.f,b=-CUDART_INF_F;int k=VOC;
    for(int j=t;j<VOC;j+=256){
        float p=cap_logit(row[j]);
        float mass=__expf(p);
        z+=mass;if(entropy)weighted+=p*mass;
        choose(draw(p,j,seed,temp),j,b,k);
    }
    sums[t]=z;moment[t]=weighted;__syncthreads();
    for(int s=128;s>0;s>>=1){
        if(t<s){sums[t]+=sums[t+s];moment[t]+=moment[t+s];}
        __syncthreads();
    }
    if(entropy){
        // H over the complete next-token mixture, including repeated
        // copied IDs. Unique pointer keys ensure one correction per token.
        float neural=key[0]<0?1.f:1.f/(1.f+expf(gates[r]));
        float value=0.f;
        if(!t && neural>0)value=neural*(logf(sums[0])-logf(neural)-moment[0]/sums[0]);
        if(t<localcp::W&&key[t]>=0){
            float old=neural*__expf(cap_logit(row[key[t]]))/sums[0];
            float full=old+(1.f-neural)*probs[r*localcp::W+t];
            if(old>0)value+=old*logf(old);
            if(full>0)value-=full*logf(full);
        }
        __syncthreads();
        moment[t]=value;
        __syncthreads();
        for(int stride=128;stride>0;stride>>=1){
            if(t<stride)moment[t]+=moment[t+stride];
            __syncthreads();
        }
        if(!t)entropy[r]=moment[0];
    }
    if(t<localcp::W&&key[t]>=0){
        int j=key[t];
        // In logit space relative to the neural term the copy mass is
        // exp(gate) * sum(exp(logit)) * copy_probability.
        float a=cap_logit(row[j]),v=logf(probs[r*localcp::W+t])+gates[r]+logf(sums[0]);
        float p=fmaxf(a,v)+log1pf(__expf(-fabsf(a-v)));
        choose(draw(p,j,seed,temp),j,b,k);
    }
    best[t]=b;out[t]=k;__syncthreads();
    for(int s=128;s>0;s>>=1){
        if(t<s)choose(best[t+s],out[t+s],best[t],out[t]);
        __syncthreads();
    }
    if(!t)ids[r]=(isfinite(best[0])&&isfinite(sums[0])&&isfinite(gates[r]))?out[0]:-1;
}

void sample(Model& m,const int* x,int n,const int* cu,int k,const int* seeds,float temperature,int* result,float* entropy=nullptr){
    fail_if(k<1||k>MaxRows||!seeds||!result||!(temperature>=0.f&&temperature<=2.f),"invalid sample request");
    Packed data(m,x,n,cu,k,512);
    CU(cudaMemcpyAsync(m.which,data.last.data(),4*k,cudaMemcpyHostToDevice,m.s));
    CU(cudaMemcpyAsync(m.cand,seeds,4*k,cudaMemcpyHostToDevice,m.s));
    CU(cudaMemsetAsync(m.y,0,k*4,m.s));
    int d=m.c.d;
    auto* a=m.plan();
    m.dispatch({4,m.n,m.nseq,m.maxseq,0,0,m.passes},[&]{m.forward(a);});
    gather_rows<<<blocks(k*d/8),256,0,m.s>>>(m.norm,m.which,m.selected,k,d);
    m.pointer.forward(m.blas,m.s,m.norm,m.n,m.x,m.pos,m.which,m.y,k,true,
                      m.mem_id,m.mem_p,m.mem_target,m.prior);
    gate_fwd<<<blocks(k,8),256,0,m.s>>>(m.selected,m.gate.master,m.prior,m.gates,k,d,m.c.bias);
    auto* logits=reinterpret_cast<B*>(m.hw);
    m.blas.lin(k,m.decoder,m.selected,logits);
    next_token<<<k,256,0,m.s>>>(logits,m.mem_id,m.mem_p,m.gates,m.cand,temperature,m.top,entropy?m.loss:nullptr);
    if(entropy)CU(cudaMemcpyAsync(entropy,m.loss,k*sizeof(float),cudaMemcpyDeviceToHost,m.s));
    CU(cudaMemcpyAsync(result,m.top,k*4,cudaMemcpyDeviceToHost,m.s));
    CU(cudaStreamSynchronize(m.s));
    for(int i=0;i<k;i++)fail_if((unsigned)result[i]>=VOC,"non-finite sampling distribution");
}

void update(Model& m,const int* x,int n,const int* cu,int k,const float* w,int tick,float rate,double* info){
    fail_if(!m.tuning||tick<=0||!info||!w||!std::isfinite(rate)||rate<=0||rate>1.f,"invalid post update");
    Packed data(m,x,n,cu,k,512);
    vector<float> scale(m.n);
    double norm=0;
    for(int j=0;j<n;j++){
        fail_if(!std::isfinite(w[j])||(data.targets[j]<0&&w[j]!=0),"invalid credit or cross-document target");
        norm+=std::abs(w[j]);
    }
    fail_if(!(norm>0.),"empty response mask");
    for(int j=0;j<n;j++){
        scale[j]=float(w[j]*(m.n/norm));
        if(!w[j])data.targets[j]=-1;
    }
    m.local=m.n;m.step=tick-1;m.ticks=1;m.sub=0;
    m.clock_h[1]={rate,.5f,1.f,tick,1};
    CU(cudaMemcpyAsync(m.clock_d+1,m.clock_h.data()+1,sizeof(V3OptStep),cudaMemcpyHostToDevice,m.s));
    CU(cudaMemsetAsync(m.metric,0,2*sizeof(float),m.s));
    CU(cudaMemcpyAsync(m.y,data.targets.data(),m.n*4,cudaMemcpyHostToDevice,m.s));
    CU(cudaMemcpyAsync(m.weights,scale.data(),m.n*sizeof(float),cudaMemcpyHostToDevice,m.s));
    auto* a=m.plan();
    m.dispatch({5,m.n,m.nseq,m.maxseq,1,VOC,m.passes},[&]{
        m.forward(a);m.predict(VOC,m.n,false);m.backward(a);
    });
    m.dense_tick();
    float measured[2];
    CU(cudaMemcpyAsync(measured,m.metric,sizeof(measured),cudaMemcpyDeviceToHost,m.s));
    CU(cudaStreamSynchronize(m.s));
    fail_if(!std::isfinite(measured[0])||!std::isfinite(measured[1]),"non-finite post update");
    info[0]=measured[0];info[1]=measured[1];
}
} // namespace post

// Scoring runs between completed updates on immutable copies. The optimizer,
// sampler, gradients and captured training graphs stay with their owner.
extern "C" {
int ch_observe(int begin){
    return guarded([=]{
        if(!begin){observing=nullptr;return;}
        fail_if(begin<1||begin>3,"bad measurement mode");
        auto& src=*active;
        fail_if(observing||!src.training||src.world!=1,"invalid evaluation boundary");
        if(begin==3) {
            fail_if(!decoder_snapshot,"no pinned decoder");
            observing=decoder_snapshot.get();
            return;
        }
        TRY(dist_sync(src.s));
        auto& slot=begin==2?decoder_snapshot:observer;
        if(!slot){
            slot=std::make_unique<Model>();
            slot->init(2,&src);
        }
        auto& dst=*slot;
        fail_if(src.total!=dst.total,"changed model layout");
        CU(cudaMemcpyAsync(dst.master,src.master,src.total*sizeof(float),cudaMemcpyDeviceToDevice,dst.s));
        cast_w<<<blocks(dst.total),256,0,dst.s>>>(dst.wt,dst.master,dst.total);
        TRY(lex_snapshot(dst.lex,src.lex));
        TRY(lex_snapshot(dst.sense,src.sense));
        TRY(dist_sync(dst.s));
        observing=&dst;
    });
}
int ch_update(const int* x,int n,const int* cu,int k,const float* w,int step,float rate,double* info){
    return guarded([=]{post::update(*active,x,n,cu,k,w,step,rate,info);});
}
int ch_sample(const int* x,int n,const int* cu,int k,const int* seeds,float temp,int* token){
    return guarded([=]{post::sample(observing?*observing:*active,x,n,cu,k,seeds,temp,token);});
}
int ch_rollout(const int* x,int n,const int* cu,int k,const int* seeds,float temp,int* token,float* entropy){
    return guarded([=]{post::sample(*active,x,n,cu,k,seeds,temp,token,entropy);});
}
// Read-only between optimizer updates. Use the evaluator's normal
// forward graph and reset its temporary mode even on a CUDA error.
int ch_measure(const uint16_t* x,int n,const int* cu,int k,const int* rows,const uint16_t* y,int nr,int exact,float* output){
    return guarded([=]{
        auto& m=observing?*observing:*active;
        fail_if(m.training&&!m.tuning,"cannot probe a running pretraining step");
        struct Mode {
            Model& m; bool training,tuning;
            ~Mode(){m.training=training;m.tuning=tuning;}
        } mode{m,m.training,m.tuning};
        m.training=m.tuning=false;
        m.evaluate_block(x,n,cu,k,rows,y,nr,exact!=0,output);
    });
}
int ch_score(const uint16_t* x,int n,const int* cu,int k,const int* rows,const uint16_t* y,int nr,float* losses){
    return ch_measure(x,n,cu,k,rows,y,nr,0,losses);
}
}
