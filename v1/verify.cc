// Read-only native replay. This target cannot train, write a model or
// change any score. It consumes the same sealed pack as the original run.
#include "eval.h"
#include <cmath>
#include <cstdint>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
extern "C" {
int ch_init(int);
int ch_restore(uint64_t*,size_t);
int ch_measure(const uint16_t*,int,const int*,int,const int*,const uint16_t*,int,int,float*);
int ch_close();
}
static int packet(void*,const uint16_t* ids,int n,const int* cu,int k,const int* rows,const uint16_t* targets,int count,bool hit,float* results){
    return ch_measure(ids,n,cu,k,rows,targets,count,hit,results);
}
int main(int argc,char**argv){
    if(argc!=3)return 2;
    std::cout<<std::setprecision(17);
    bool valid=true;
    for(auto h:{"300","900","1800","3600"}){
        auto start=std::chrono::steady_clock::now();
        std::string dir=std::string(argv[1])+"/at-"+h;
        std::ifstream expected(dir+"/scores");
        uint64_t meta[5]={};
        double got[6];
        if(setenv("CH_AT",h,1)||setenv("CH_RESUME",argv[1],1)||setenv("CH_OUT",argv[1],1)||
           ch_init(2)||ch_restore(meta,5)||!meta[0]||!meta[2]||run_eval(argv[2],packet,nullptr,got)||ch_close())return 3;
        std::cout<<h<<" "<<meta[0]<<" "<<meta[2];
        for(int i=0;i<6;i++){
            double target=0;
            if(!(expected>>target)||!std::isfinite(got[i])||!std::isfinite(target))return 4;
            double error=std::abs(got[i]-target);
            std::cout<<" "<<target<<" "<<got[i]<<" "<<error;
            if(error>(i==1?1.e-4:1.e-5))valid=false;
        }
        std::cout<<" "<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<std::endl;
    }
    return valid?0:5;
}
