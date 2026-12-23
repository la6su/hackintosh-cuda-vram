// sm_89 only. One row per CTA, four logical warps. Q6_K (210B) x Q8_1 (36B).
using u32=unsigned int;
using u16=unsigned short;
struct Q6 {u16 lo[64],hi[32]; signed char sc[16];u16 d;};
struct Q8 {u32 ds, q[8];};
static_assert(sizeof(Q6)==210 && sizeof(Q8)==36);
__device__ __forceinline__ float fp(u16 h) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h));
    return x;
}
__device__ __forceinline__ int dot4(u32 a,int b,int c){
    int r;asm("dp4a.s32.s32 %0,%1,%2,%3;":"=r"(r):"r"(a),"r"(b),"r"(c));return r;
}
__device__ __forceinline__ u32 two(const u16 *p) {
    return p[0] | (u32(p[1]) << 16);
}
struct Act {int u[2][2];float d[2];int fix[2];};
__device__ __forceinline__ Act read_act(const Q8* y,int q) {
    Act a;
    int group=4*(q/16)+(q%16)/8;
#pragma unroll
    for(int i=0;i<2;++i){
        const Q8 &b=y[group+2*i];
        a.d[i]=fp((u16)b.ds);
        a.u[i][0]=b.q[q%8]; a.u[i][1]=b.q[q%8+1];
        a.fix[i]=dot4(0xe0e0e0e0,a.u[i][1],dot4(0xe0e0e0e0,a.u[i][0],0));
    }
    return a;
}
__device__ __forceinline__ float update(const Q6 &x,const Act &a,int q,float acc){
    const int h=8*(q/16)+q%8, sh=2*((q%16)/8), sc=8*(q/16)+(q%16)/4;
    float sum=0.f;
#pragma unroll
    for(int i=0;i<2;++i){
        int z=a.fix[i];
#pragma unroll
        for(int j=0;j<2;++j){
            u32 lo=two(x.lo+2*(q+j)),hi=two(x.hi+2*(h+j))>>sh;
            u32 v=((lo>>(4*i))&0x0f0f0f0fu)|(((hi>>(4*i))<<4)&0x30303030u);
            z=dot4(v,a.u[i][j],z);
        }
        sum+=a.d[i]*(z*int(x.sc[sc+4*i]));
    }
    return acc+fp(x.d)*sum;
}

extern "C" __global__ void duo(const Q6 *a,const Q6 *b,const Q8 *x,const float *bias,const float *gate,float *alpha,float *beta){
    int lane=threadIdx.x,q=2*(lane%16),r=blockIdx.x;
    float u=0,v=0;
#pragma unroll
    for(int i=0;i<4;i++){
        float f=0,g=0;
#pragma unroll
        for(int j=0;j<16;j+=8){
            int t=j+2*i+lane/16;
            Act z=read_act(x+8*t,q);
            f=update(a[r*16+t],z,q,f);
            g=update(b[r*16+t],z,q,g);
        }
        if(i==0){u=f;v=g;}else{u+=f;v+=g;}
    }
#pragma unroll
    for(int i=16;i;i/=2){
        u+=__shfl_xor_sync(0xffffffffu,u,i);
        v+=__shfl_xor_sync(0xffffffffu,v,i);
    }
    if(!lane){
        float t=u+bias[r];
        alpha[r]=(t>20.f?t:log1pf(expf(t)))*gate[r];
        beta[r]=v;
    }
}
