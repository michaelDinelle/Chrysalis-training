// Headwise highway. A shared projection of the normalized token controls
// a local output gate and (in later attention layers) a convex blend with
// the first attention layer's V. One lane pair per channel pair, one warp
// per token-head. Prefill, cached decoding and the adjoint use the same path.
namespace iris {
template<bool Back> __global__ void gate(int count,int h,int stride,B* a,const B* y,B* z){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(i>=count)return;
    int lane=threadIdx.x&31,p=i/h*stride+i%h,j=i*32+lane;
    float g=2.f/(1.f+__expf(-float(a[p])));
    float2 v=get2(y,j);
    if constexpr(Back){
        auto dy=get2(z,j);
        float dg=warpsum(dot(v,dy))*g*(1.f-.5f*g);
        // All lanes have read this gate before it becomes its derivative.
        if(!lane)a[p]=B(dg);
        v=dy;
    }
    put2(z,j,g*v.x,g*v.y);
}
template<bool Back> __global__ void blend(int count,int h,B* a,const B* base,const B* raw,B* v,float2* carry){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(i>=count)return;
    int lane=threadIdx.x&31,j=i*32+lane,p=(i/h)*2*h+h+i%h;
    float g=1.f/(1.f+__expf(2.f-float(a[p])));
    float2 first=get2(base,j);
    float2 current=get2(raw,((i/h*3+2)*h+i%h)*32+lane);
    float2 delta=make_float2(first.x-current.x,first.y-current.y);
    if constexpr(Back){
        auto dy=get2(v,j);
        auto old=carry[j];
        carry[j]=make_float2(old.x+dy.x*g,old.y+dy.y*g);
        float dg=warpsum(dot(delta,dy))*g*(1.f-g);
        if(!lane)a[p]=B(dg);
        put2(v,j,(1.f-g)*dy.x,(1.f-g)*dy.y);
    }else put2(v,j,current.x+g*delta.x,current.y+g*delta.y);
}
__global__ void source_grad(int n,B* grad,const float2* carry){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    auto v=get2(grad,i);auto w=carry[i];
    put2(grad,i,v.x+w.x,v.y+w.y);
}
}
