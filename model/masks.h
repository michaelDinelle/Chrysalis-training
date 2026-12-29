#pragma once
#include <algorithm>
#include <cstdint>
#include <sys/mman.h>
#include <fcntl.h>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>
#include <string>
#include <vector>

namespace first {
// Only MAP_PRIVATE mappings from the shared stream are accepted here.
// Opening a new worker reconstructs the identical screened byte sequence.
// An absent, truncated or misaligned exclusion must fail before any draw.
inline size_t apply_exclusions(const std::string& file,const uint16_t* mapped,size_t bytes,size_t row){
    auto fail=[&]{throw std::runtime_error("invalid V1 exclusion file "+file);};
    int f=open(file.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
    if(f<0)fail();
    struct Close {int fd;~Close(){close(fd);}} cleanup{f};
    struct stat st{};
    if(fstat(f,&st)||!S_ISREG(st.st_mode)||st.st_nlink!=1||st.st_size<8||st.st_size%16!=8||st.st_size>int64_t(bytes))fail();
    std::vector<uint64_t> spans(st.st_size/8);
    if(::read(f,spans.data(),st.st_size)!=st.st_size||spans[0]!=bytes||bytes%(2*row))fail();
    if(spans.size()==1)return 0;
    auto* v=const_cast<uint16_t*>(mapped);
    if(mprotect(v,bytes,PROT_READ|PROT_WRITE))fail();
    size_t previous=0;
    for(size_t i=1;i<spans.size();i+=2){
        size_t a=spans[i],b=spans[i+1];
        if(a<=previous||b<=a||b>bytes/2||v[a-1]!=0||(b%row&&v[b]!=0)||
           (a-1)/row!=(b-1)/row||std::find(v+a,v+b,0)!=v+b)fail();
        std::fill(v+a,v+b,uint16_t(2));
        previous=b;
    }
    if(mprotect(v,bytes,PROT_READ))fail();
    return (spans.size()-1)/2;
}
}
