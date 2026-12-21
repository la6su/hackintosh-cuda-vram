#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#define MIB ((size_t)1024*1024)
#define BLOCK (1024*MIB)
#define CHUNK (8*MIB)
#define CHECK(expr) do { CUresult rc=(expr); if(rc!=CUDA_SUCCESS) {fprintf(stderr,"%s: error %d\n",#expr,rc);goto cleanup;} } while(0)
static uint32_t pattern(unsigned i, size_t off) {
    return 0x71a60000u ^ (i<<12) ^ (uint32_t)(off/CHUNK);
}
int main(int argc, char **argv) {
    unsigned blocks=14;
    if (argc==2 && !strcmp(argv[1],"15")) blocks=15;
    else if (argc!=1) return 2;
    CUdevice dev;
    CUcontext ctx=NULL;
    CUdeviceptr ptr[15]={0};
    size_t avail, total;
    uint32_t *readback=malloc(CHUNK), *expected=malloc(CHUNK);
    int status=1;
    setbuf(stdout,NULL);
    if (!readback || !expected) goto cleanup;
    CHECK(cuInit(0));
    CHECK(cuDeviceGet(&dev,0));
    CHECK(cuCtxCreate(&ctx,0,dev));
    CHECK(cuMemGetInfo(&avail,&total));
    printf("Initial free budget %zu / %zu MiB\n",avail/MIB,total/MIB);
    if (total<16000*MIB || avail<14000*MIB) goto cleanup;
    for(unsigned i=0;i<blocks;i++){
        CHECK(cuMemGetInfo(&avail,&total));
        if (avail < BLOCK + (i==14 ? 256 : 1024)*MIB) {fprintf(stderr,"budget low, stopping\n"); goto cleanup;}
        CHECK(cuMemAlloc(&ptr[i],BLOCK));
        for(size_t off=0;off<BLOCK;off+=CHUNK){
            CHECK(cuMemsetD32(ptr[i]+off,pattern(i,off),CHUNK/4));
        }
        CHECK(cuCtxSynchronize());
        CHECK(cuMemGetInfo(&avail,&total));
        printf("%u GiB held. Free budget %zu MiB\n",i+1,avail/MIB);
    }
    for(unsigned i=0;i<blocks;i++){
        for(size_t off=0;off<BLOCK;off+=CHUNK){
            uint32_t word=pattern(i,off);
            for(size_t k=0;k<CHUNK/4;k++) expected[k]=word;
            CHECK(cuMemcpyDtoH(readback,ptr[i]+off,CHUNK));
            if(memcmp(readback,expected,CHUNK)) {fprintf(stderr,"mismatch at %u + %zu\n",i,off);goto cleanup;}
        }
        printf("Verified block %u/%u\n",i+1,blocks);
    }
    status=0;
cleanup:
    for(unsigned i=0;i<blocks;i++) if(ptr[i] && cuMemFree(ptr[i])) status=1;
    if(ctx && cuCtxDestroy(ctx)) status=1;
    free(expected);
    free(readback);
    if(!status) printf("PASS %u GiB simultaneous, full readback\n",blocks);
    return status;
}
