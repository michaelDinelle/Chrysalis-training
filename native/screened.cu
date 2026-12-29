// Compile the existing sampler once. Apply the release's document exclusions
// to its private mappings before opening the first batch.
#include "../model/stream.cuh"
extern "C" void ch_screen_stream(void *handle,const char *dir,const char *masks){
    auto& stream=*static_cast<Data*>(handle);
    check(stream.rng.step==0&&stream.used==stream.count,"screen before the first draw");
    first::screened(stream,dir,masks,"");
}
