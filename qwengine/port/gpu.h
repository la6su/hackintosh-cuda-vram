#pragma once
#include "core/device.h"
#include <cuda.h>
#include <cstdlib>
#include <cstdio>
#include <stdexcept>
#include <string>

inline void cu_ok(CUresult r, const char* op) {
    if (r != CUDA_SUCCESS) throw std::runtime_error(std::string(op)+" failed "+std::to_string(int(r)));
}
#define DRIVER_CHECK(x) cu_ok((x),#x)
struct QweGpu {
    qwengine::DeviceContext dev{0};
    CUmodule mod{};
    CUfunction pick{}, shape{};
    CUdeviceptr scores{}, best{};
    explicit QweGpu() {
        auto file=std::getenv("QWE_KERNEL");
        if (!file || dev.compute_capability()!=89) throw std::runtime_error("Need compiled sm_89 kernels + Ada");
        DRIVER_CHECK(cuModuleLoad(&mod,file));
        DRIVER_CHECK(cuModuleGetFunction(&pick,mod,"argmax_tiled_atomic_kernel"));
        DRIVER_CHECK(cuModuleGetFunction(&shape,mod,"shape_kernel"));
        DRIVER_CHECK(cuMemAlloc(&scores,248320*sizeof(float)));
        DRIVER_CHECK(cuMemAlloc(&best,sizeof(int)));
        std::fprintf(stderr,"Qwengine DeviceContext %s, sm_%d, %zu MiB. argmax and draft kernels loaded\n",
                     dev.props.name,dev.compute_capability(),dev.total_vram()>>20);
    }
    int argmax(const float *host,int n){
        if(!host || n<=0 || n>248320) throw std::runtime_error("bad logits");
        int token=-1,rows=n;
        DRIVER_CHECK(cuMemcpyHtoD(scores,host,n*sizeof(float)));
        DRIVER_CHECK(cuMemsetD32(best,0,1));
        void* args[]={&scores,&best,&n,&rows};
        DRIVER_CHECK(cuLaunchKernel(pick,(n+4095)/4096,1,1,512,1,1,0,dev.stream,args,nullptr));
        DRIVER_CHECK(cuStreamSynchronize(dev.stream));
        DRIVER_CHECK(cuMemcpyDtoH(&token,best,sizeof(token)));
        if(token<0 || token>=n) throw std::runtime_error("invalid token");
        return token;
    }
    ~QweGpu(){cuMemFree(best);cuMemFree(scores);cuModuleUnload(mod);}
};
