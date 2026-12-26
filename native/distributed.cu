#include "distributed.h"
#include <nccl.h>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <time.h>
#include <unistd.h>

namespace {
struct Control { double progress; int phase, stop; };
ncclComm_t comm;
cudaStream_t channel;
Control *cpu, *gpu;
int rank_id, local_id, world=1, timeout_sec=120;
bool ready;

int fail(const char *op, const char *why) {
    fprintf(stderr, "[rank %d] %s: %s\n", rank_id, op, why);
    dist_abort();
    return -1;
}
#define CUDA(f) do { cudaError_t rc_=(f); if(rc_!=cudaSuccess) return fail(#f,cudaGetErrorString(rc_)); } while(0)

long now_ms() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec*1000 + t.tv_nsec/1000000;
}
int env(const char *name, int fallback) {
    const char *s=getenv(name);
    if(!s) return fallback;
    char *end;
    long v=strtol(s,&end,10);
    return !*s || *end || v<0 || v>INT_MAX ? -1 : int(v);
}
int issued(ncclResult_t status, const char *op) {
    if(status==ncclSuccess) return 0;
    long deadline=now_ms()+1000L*timeout_sec;
    while(status==ncclInProgress && comm) {
        if(now_ms()>=deadline) return fail(op,"NCCL timeout");
        auto rc=ncclCommGetAsyncError(comm,&status);
        if(rc!=ncclSuccess) return fail(op,ncclGetErrorString(rc));
        if(status==ncclInProgress) usleep(30);
    }
    return status==ncclSuccess ? 0 : fail(op,ncclGetErrorString(status));
}

// One private, fresh directory shared by all nodes. Publish a complete ID atomically.
int exchange(ncclUniqueId &id) {
    const char *dir=getenv("DIST_DIR");
    if(!dir || !*dir) return fail("DIST_DIR","missing shared job directory");
    char path[PATH_MAX], tmp[PATH_MAX];
    if(snprintf(path,sizeof path,"%s/id",dir)>=int(sizeof path) ||
       snprintf(tmp,sizeof tmp,"%s/new",dir)>=int(sizeof tmp)) return fail("DIST_DIR","path too long");
    if(!rank_id) {
        if(issued(ncclGetUniqueId(&id),"ncclGetUniqueId")) return -1;
        int fd=open(tmp,O_CREAT|O_EXCL|O_WRONLY|O_CLOEXEC,0600);
        if(fd<0) return fail("create rendezvous",strerror(errno));
        bool wrote=write(fd,&id,sizeof id)==sizeof id;
        if(close(fd) || !wrote || link(tmp,path)) return fail("publish rendezvous","use a fresh private directory");
        unlink(tmp);
        return 0;
    }
    long deadline=now_ms()+1000L*timeout_sec;
    int fd;
    while((fd=open(path,O_RDONLY|O_NOFOLLOW|O_CLOEXEC))<0) {
        if(errno!=ENOENT) return fail("open rendezvous",strerror(errno));
        if(now_ms()>=deadline) return fail("rendezvous","timeout");
        usleep(10000);
    }
    bool ok=read(fd,&id,sizeof id)==sizeof id;
    close(fd);
    return ok ? 0 : fail("rendezvous","incomplete unique ID");
}
int broadcast_control(size_t bytes) {
    if(!rank_id) CUDA(cudaMemcpyAsync(gpu,cpu,bytes,cudaMemcpyHostToDevice,channel));
    if(dist_broadcast(gpu,bytes,channel)) return -1;
    if(rank_id) CUDA(cudaMemcpyAsync(cpu,gpu,bytes,cudaMemcpyDeviceToHost,channel));
    return dist_sync(channel);
}
}

int dist_init() {
    if(ready || comm) return fail("dist_init","already initialized");
    world=env("WORLD_SIZE",1);
    rank_id=env("RANK",world==1?0:-1);
    local_id=env("LOCAL_RANK",world==1?0:-1);
    timeout_sec=env("DIST_TIMEOUT_S",120);
    if(world<=0 || rank_id<0 || rank_id>=world || local_id<0 || timeout_sec<1)
        return fail("dist_init","invalid WORLD_SIZE, RANK, LOCAL_RANK or timeout");
    if(world>1 || local_id) CUDA(cudaSetDevice(local_id));
    if(world>1) {
        if(env("NCCL_COMM_BLOCKING",0)!=0) return fail("dist_init","requires nonblocking NCCL");
        ncclUniqueId id;
        if(exchange(id)) return -1;
        ncclConfig_t cfg=NCCL_CONFIG_INITIALIZER;
        cfg.blocking=0;
        if(issued(ncclCommInitRankConfig(&comm,world,id,rank_id,&cfg),"ncclCommInitRankConfig")) return -1;
        CUDA(cudaStreamCreateWithFlags(&channel,cudaStreamNonBlocking));
        CUDA(cudaMallocHost(&cpu,sizeof(Control)));
        CUDA(cudaMalloc(&gpu,sizeof(Control)));
    }
    ready=true;
    return dist_barrier();
}
int dist_rank() { return rank_id; }
int dist_local() { return local_id; }
int dist_world() { return world; }

int dist_average(float *g,size_t n,cudaStream_t s) {
    if(!ready) return -1;
    if(world==1 || !n) return 0;
    return issued(ncclAllReduce(g,g,n,ncclFloat32,ncclAvg,comm,s),"mean FP32");
}
int dist_average_bf16(void *g,size_t n,cudaStream_t s) {
    if(!ready) return -1;
    if(world==1 || !n) return 0;
    return issued(ncclAllReduce(g,g,n,ncclBfloat16,ncclAvg,comm,s),"mean BF16");
}
int dist_sum(float *g,size_t n,cudaStream_t s) {
    if(!ready) return -1;
    if(world==1 || !n) return 0;
    return issued(ncclAllReduce(g,g,n,ncclFloat32,ncclSum,comm,s),"sum");
}
int dist_broadcast(void *p,size_t n,cudaStream_t s) {
    if(!ready) return -1;
    if(world==1 || !n) return 0;
    return issued(ncclBroadcast(p,p,n,ncclUint8,0,comm,s),"broadcast");
}
int dist_allgather(const void *src,void *dst,size_t n,cudaStream_t s) {
    if(!ready || n>SIZE_MAX/size_t(world)) return -1;
    if(!n) return 0;
    if(world>1) return issued(ncclAllGather(src,dst,n,ncclUint8,comm,s),"gather");
    if(src!=dst) CUDA(cudaMemcpyAsync(dst,src,n,cudaMemcpyDeviceToDevice,s));
    return 0;
}
int dist_sync(cudaStream_t s) {
    if(!ready) return -1;
    if(world==1) { CUDA(cudaStreamSynchronize(s)); return 0; }
    long deadline=now_ms()+1000L*timeout_sec;
    for(;;) {
        auto rc=cudaStreamQuery(s);
        if(rc!=cudaSuccess && rc!=cudaErrorNotReady) return fail("stream",cudaGetErrorString(rc));
        ncclResult_t state;
        auto nr=ncclCommGetAsyncError(comm,&state);
        if(nr!=ncclSuccess) return fail("poll",ncclGetErrorString(nr));
        if(state!=ncclSuccess && state!=ncclInProgress) return fail("collective",ncclGetErrorString(state));
        if(rc==cudaSuccess && state==ncclSuccess) return 0;
        if(now_ms()>=deadline) return fail("collective","timeout");
        usleep(50);
    }
}
int dist_barrier() {
    if(!ready) return -1;
    if(world==1) return 0;
    CUDA(cudaMemsetAsync(gpu,0,sizeof(int),channel));
    if(issued(ncclAllReduce(gpu,gpu,1,ncclInt32,ncclSum,comm,channel),"barrier")) return -1;
    return dist_sync(channel);
}
uint64_t dist_clock(uint64_t ns) {
    if(!ready) return UINT64_MAX;
    if(world==1) return ns;
    if(!rank_id) memcpy(cpu,&ns,sizeof ns);
    if(broadcast_control(sizeof ns)) return UINT64_MAX;
    memcpy(&ns,cpu,sizeof ns);
    return ns;
}
int dist_control(double *p,int *phase,int *stop) {
    if(!ready || !p || !phase || !stop) return -1;
    if(world==1) return 0;
    if(!rank_id) *cpu=Control{*p,*phase,*stop};
    if(broadcast_control(sizeof(Control))) return -1;
    *p=cpu->progress; *phase=cpu->phase; *stop=cpu->stop;
    return 0;
}
int dist_abort() {
    ready=false;
    auto c=comm;
    comm=nullptr;
    // A fatal rank exits; avoid CUDA cleanup that may implicitly block on its peers.
    return c && ncclCommAbort(c)!=ncclSuccess ? -1 : 0;
}
int dist_close() {
    if(!ready) return -1;
    if(world>1) {
        if(issued(ncclCommFinalize(comm),"finalize")) return -1;
        auto c=comm;
        comm=nullptr;
        if(issued(ncclCommDestroy(c),"destroy")) return -1;
        CUDA(cudaFree(gpu));
        CUDA(cudaFreeHost(cpu));
        CUDA(cudaStreamDestroy(channel));
        cpu=nullptr; gpu=nullptr; channel=nullptr;
    }
    ready=false;
    return 0;
}
