// Exercise the real packed reader and live reducer with a deterministic
// CPU provider. No weights, CUDA context, training or recorded scores.
#include "eval.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <vector>
extern "C" int ch_suite(const unsigned char*,int,const float*,int,double*);
extern "C" int ch_refresh(int,double*);
static std::vector<unsigned char> bytes;
static std::vector<float> losses;
static int calls=0;
static bool capture=true;
extern "C" int ch_measure(const uint16_t* x,int,const int*,int,const int* rows,
                          const uint16_t* y,int n,int exact,float* out){
    for(int i=0;i<n;i++)out[i]=exact ? (y[i]%2) : 1.0f+float(y[i]%23)/64;
    // Capture the first 20 x 4 packets at the same boundary as the worker.
    if(capture && calls<80){
        const auto* p=reinterpret_cast<const unsigned char*>(x)-16;
        uint32_t spans;std::memcpy(&spans,p+12,4);
        if(calls%4==0)p-=24;
        auto* end=reinterpret_cast<const unsigned char*>(rows+n+3*spans);
        bytes.insert(bytes.end(),p,end);
        losses.insert(losses.end(),out,out+n);
    }
    calls++;
    return 0;
}
int main(){
    double cold[6]{},out[6]{};
    assert(!ch_suite(nullptr,0,nullptr,0,cold));
    capture=false;
    const int total=calls,m=bytes.size(),n=losses.size();
    assert(total>80 && m>40 && n>0);
    auto replay=[&](int b,int t){
        calls=0;
        return ch_suite(bytes.data(),b,losses.data(),t,out);
    };
    auto same=[&](){
        assert(!replay(m,n) && calls==total-80);
        assert(!std::memcmp(cold,out,sizeof(cold)));
    };
    same();
    assert(replay(-1,n) && replay(m,0) && replay(m-1,n) && replay(m,n-1));
    bytes.push_back(0);
    losses.push_back(0);
    assert(replay(m+1,n) && replay(m,n+1));
    for(int pos:{0,24,40,m/2,m-1}){
        bytes[pos]^=1;
        assert(replay(m,n));
        bytes[pos]^=1;
    }
    float val=losses[1];losses[1]=NAN;
    assert(replay(m,n));losses[1]=val;
    // A failed observation may not corrupt or replace the live window.
    assert(ch_refresh(0,out)==10 && ch_refresh(1,out)==11);
    for(int i=1;i<6;i++)assert(std::abs(cold[i]-out[i])<1.e-10);
    same();
}
