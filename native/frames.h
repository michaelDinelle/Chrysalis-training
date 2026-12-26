#pragma once
// Lossless 4 MiB Zstd frames. Separating the low and high byte of each
// BF16 value improves compression without changing a single bit. The first
// frame includes the native checkpoint header. See dashboard/src/storage.ts.
#include <cstdio>
#include <algorithm>
#include <cstring>
#include <vector>

extern "C" {
size_t ZSTD_compress(void*,size_t,const void*,size_t,int);
size_t ZSTD_decompress(void*,size_t,const void*,size_t);
size_t ZSTD_findFrameCompressedSize(const void*,size_t);
}
namespace weights {
constexpr size_t chunk=4u<<20, maxFrame=chunk+(128u<<10);
inline void split(unsigned char* planes,const unsigned char* raw,size_t n){
    for(size_t i=0;i<n/2;++i){planes[i]=raw[2*i];planes[i+n/2]=raw[2*i+1];}
}
inline void merge(unsigned char* raw,const unsigned char* planes,size_t n){
    for(size_t i=0;i<n/2;++i){raw[2*i]=planes[i];raw[2*i+1]=planes[i+n/2];}
}
template<bool Write,class Transfer>
bool frames(FILE* file,void* header,size_t headerSize,size_t bytes,Transfer transfer){
    if((bytes|headerSize)&1||headerSize>chunk)return false;
    std::vector<unsigned char> a(chunk),b(chunk),c(maxFrame);
    for(size_t at=0;at<headerSize+bytes;at+=chunk){
        const size_t block=std::min(chunk,headerSize+bytes-at),prefix=at?0:headerSize;
        const size_t off=at+prefix-headerSize;
        if constexpr(Write){
            if(prefix)std::memcpy(a.data(),header,prefix);
            if(!transfer(off,a.data()+prefix,block-prefix))return false;
            split(b.data(),a.data(),block);
            const size_t size=ZSTD_compress(c.data(),c.size(),b.data(),block,3);
            if(size>c.size()||fwrite(c.data(),1,size,file)!=size)return false;
            if(ZSTD_decompress(b.data(),block,c.data(),size)!=block)return false;
            for(size_t j=0;j<block/2;j++)
                if(b[j]!=a[2*j]||b[j+block/2]!=a[2*j+1])return false;
        }else{
            const auto pos=ftello(file);
            const size_t got=fread(c.data(),1,c.size(),file);
            const size_t size=ZSTD_findFrameCompressedSize(c.data(),got);
            if(!size||size>got||pos<0||fseeko(file,pos+off_t(size),SEEK_SET))return false;
            if(ZSTD_decompress(b.data(),block,c.data(),size)!=block)return false;
            merge(a.data(),b.data(),block);
            if(prefix)std::memcpy(header,a.data(),prefix);
            if(!transfer(off,a.data()+prefix,block-prefix))return false;
        }
    }
    return Write?!ferror(file):fgetc(file)==EOF&&!ferror(file);
}
} // namespace weights
