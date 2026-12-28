// The original V1 library remains loadable. Refuse a constrained step
// on a worker that cannot perform and attest both gradient computations.
#include <dlfcn.h>
extern "C" int ch_project(const int* x,int n,const int* cu,int k,const float* w,const float* keep,int tick,float rate,double* info){
    using Method=int(*)(const int*,int,const int*,int,const float*,const float*,int,float,double*);
    static auto run=reinterpret_cast<Method>(dlsym(RTLD_DEFAULT,"ch_workspace_project"));
    return run?run(x,n,cu,k,w,keep,tick,rate,info):-1;
}
