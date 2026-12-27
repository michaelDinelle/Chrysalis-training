#pragma once
// An on-disk transaction, independent of GPU state. The commit footer is
// private to a recovery generation, never a model ID or a score.
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <stdexcept>
#include <cerrno>
#include <system_error>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <fcntl.h>
#include <nmmintrin.h>
#include <linux/fs.h>

namespace recovery {
namespace fs=std::filesystem;
struct Stamp { uint64_t size=0,crc=0; };
struct Footer {
    uint64_t version=0x4352595300000002ULL;
    uint64_t step=0;
    uint64_t base=0;
    Stamp files[5]{};
};
constexpr const char* files[]={"model.safetensors","meta.json","optimizer","host","sampler"};
inline void ensure(bool ok,const std::string& tag){
    if(!ok)throw std::runtime_error("checkpoint: "+tag);
}
struct Handle {
    int n;
    explicit Handle(const fs::path& f,int flag=O_RDONLY):n(::open(f.c_str(),flag|O_NOFOLLOW|O_CLOEXEC,0600)){
        ensure(n>=0,"open "+f.string());
    }
    Handle(const Handle&)=delete;
    ~Handle(){::close(n);}
    void sync(){ensure(!::fsync(n),"sync");}
};
inline void sync_dir(const fs::path& d){Handle(d,O_RDONLY|O_DIRECTORY).sync();}
inline Stamp stamp(const fs::path& f,bool sync){
    Handle h(f);
    struct stat before{},after{};
    ensure(!fstat(h.n,&before)&&S_ISREG(before.st_mode)&&before.st_size>0,"invalid "+f.string());
    if(sync)h.sync();
    alignas(64) uint8_t bytes[65536];
    uint64_t sum=0;
    off_t pos=0;
    for(;;){
        ssize_t got=::read(h.n,bytes,sizeof(bytes));
        if(got==0)break;
        ensure(got>0,"read "+f.string());
        ssize_t j=0;
        for(;j+8<=got;j+=8){
            uint64_t w;memcpy(&w,bytes+j,8);sum=_mm_crc32_u64(sum,w);
        }
        for(;j<got;++j)sum=_mm_crc32_u8(unsigned(sum),bytes[j]);
        pos+=got;
    }
    ensure(!fstat(h.n,&after)&&before.st_size==pos&&after.st_size==pos&&
           before.st_mtim.tv_sec==after.st_mtim.tv_sec&&before.st_mtim.tv_nsec==after.st_mtim.tv_nsec,
           "changed during verification");
    return {uint64_t(pos),sum};
}
inline bool folder(const fs::path& p){
    return fs::is_directory(p)&&!fs::is_symlink(p);
}
inline bool verify(const fs::path& dir,bool base,Footer* result=nullptr){
    try{
        if(!folder(dir))return false;
        Footer x{};Handle h(dir/"commit");
        if(::read(h.n,&x,sizeof x)!=sizeof x||fs::file_size(dir/"commit")!=sizeof x||
           x.version!=Footer{}.version||x.base!=unsigned(base)||!x.step)return false;
        for(int i=0;i<(base?5:4);++i){
            Stamp z=stamp(dir/files[i],false);
            if(z.size!=x.files[i].size||z.crc!=x.files[i].crc)return false;
        }
        if(result)*result=x;
        return true;
    }catch(const std::exception&){return false;}
}
inline void seal(const fs::path& dir,uint64_t step,bool base){
    Footer x{};x.step=step;x.base=base;
    for(int i=0;i<(base?5:4);++i)x.files[i]=stamp(dir/files[i],true);
    {
        Handle h(dir/"commit",O_WRONLY|O_CREAT|O_EXCL);
        ensure(::write(h.n,&x,sizeof x)==sizeof x,"footer write");h.sync();
    }
    sync_dir(dir);
    ensure(verify(dir,base),"readback failed");
}
inline void exchange(const fs::path& a,const fs::path& b){
    ensure(!syscall(SYS_renameat2,AT_FDCWD,a.c_str(),AT_FDCWD,b.c_str(),RENAME_EXCHANGE),"atomic exchange");
}
inline int choose(const fs::path& root,bool base){
    if(verify(root/"resume",base))return 0;
    if(verify(root/"resume.prev",base))return 1;
    throw std::runtime_error("no complete checkpoint. Both recovery generations failed validation");
}
inline void publish(const fs::path& tmp,const fs::path& root,bool base){
    ensure(tmp.parent_path()==root&&folder(tmp),"unexpected staging directory");
    const auto live=root/"resume",prev=root/"resume.prev";
    if(!fs::exists(live)){
        fs::rename(tmp,live);sync_dir(root);return;
    }
    ensure(folder(live)&&(!fs::exists(prev)||folder(prev)),"invalid checkpoint location");
    exchange(tmp,live);
    sync_dir(root);
    if(!verify(tmp,base)){
        // The validated fallback remains available after a corrupt primary.
        fs::rename(tmp,tmp.string()+".invalid");
    }else if(fs::exists(prev)){
        exchange(tmp,prev);sync_dir(root);
        fs::remove_all(tmp);
    }else fs::rename(tmp,prev);
    sync_dir(root);
}
} // namespace recovery
