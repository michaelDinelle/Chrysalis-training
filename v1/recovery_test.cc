#include "recovery.h"
#include <cassert>
#include <iostream>
#include <vector>
using namespace recovery;
int main(int argc,char** argv){
    if(argc!=2)return 2;
    const fs::path root=argv[1];
    for(bool base:{false,true}){
        fs::path r=root/(base?"pretrain":"post");
        fs::create_directories(r);
        auto make=[&](int n,int cut=5){
            fs::path temp=r/("temp"+std::to_string(n));
            if(!fs::create_directory(temp))throw std::runtime_error("unsafe temporary location");
            for(int i=0;i<(base?5:4)&&i<cut;i++)std::ofstream(temp/files[i])<<n<<" "<<i<<'\n';
            return temp;
        };
        auto first=make(1);seal(first,1,base);publish(first,r,base);
        for(int cut=0;cut<=(base?5:4);cut++){
            auto partial=make(10+cut,cut);
            assert(!verify(partial,base)&&choose(r,base)==0);
        }
        auto b=make(2);seal(b,2,base);assert(choose(r,base)==0);
        publish(b,r,base);
        Footer live{},older{};
        assert(verify(r/"resume",base,&live)&&live.step==2);
        assert(verify(r/"resume.prev",base,&older)&&older.step==1);
        auto c=make(3);seal(c,3,base);publish(c,r,base);
        assert(verify(r/"resume.prev",base,&older)&&older.step==2);
        assert(verify(r/"resume",base,&live)&&live.step==3);
        std::fstream f(r/"resume"/"optimizer",std::ios::in|std::ios::out);f<<'x';f.close();
        assert(choose(r,base)==1);
        auto e=make(4);seal(e,4,base);publish(e,r,base);
        assert(choose(r,base)==0&&verify(r/"resume.prev",base,&older)&&older.step==2);
        fs::resize_file(r/"resume"/"commit",1);
        fs::remove(r/"resume.prev"/"host");
        bool rejected=false;
        try{choose(r,base);}catch(...){rejected=true;}
        assert(rejected);
        std::cout<<(base?"pretrain":"post")<<" interruption, rotation, damaged primary, fail-closed: PASS\n";
    }
}
