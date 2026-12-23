// sm_89, one CTA of 1024 threads. Retain the float output for fan-out.
struct Q8 { unsigned short d,s; signed char q[32]; };
static_assert(sizeof(Q8)==36);
__device__ __forceinline__ unsigned short h16(float x){
    unsigned short h;asm("cvt.rn.f16.f32 %0,%1;":"=h"(h):"f"(x));return h;
}
__device__ __forceinline__ float reduce(float x){
#pragma unroll
    for(int i=16;i;i/=2)x+=__shfl_xor_sync(0xffffffff,x,i);
    return x;
}
extern "C" __global__ __launch_bounds__(1024) void rms8(const float4 *x,float4 *dst,const float4 *mul,float eps,Q8 *out){
    __shared__ float sums[32];
    int i=threadIdx.x;
    float4 a=x[i],m=mul[i];
    float v=a.x*a.x + a.y*a.y + a.z*a.z + a.w*a.w;
    float t=reduce(v);
    if(!(i&31))sums[i>>5]=t;
    __syncthreads();
    float scale=rsqrtf(reduce(sums[i&31])/4096.f+eps);
    float4 b=make_float4(scale*a.x*m.x,scale*a.y*m.y,scale*a.z*m.z,scale*a.w*m.w);
    dst[i]=b;
    float z=fmaxf(fmaxf(fabsf(b.x),fabsf(b.y)),fmaxf(fabsf(b.z),fabsf(b.w)));
#pragma unroll
    for(int j=4;j;j/=2)z=fmaxf(z,__shfl_xor_sync(0xffffffff,z,j,8));
    float d=z/127.f;
    float r[4]={b.x,b.y,b.z,b.w};
    unsigned word=0;
    int sum=0;
#pragma unroll
    for(int j=0;j<4;j++){
        signed char q=z==0.f?0:roundf(r[j]/d);
        word|=unsigned((unsigned char)q)<<(j*8);
        sum+=int(q);
    }
#pragma unroll
    for(int j=4;j;j/=2)sum+=__shfl_xor_sync(0xffffffff,sum,j,8);
    Q8 *block=out+(i>>3);
    ((unsigned *)block->q)[i&7]=word;
    if(!(i&7)){block->d=h16(d);block->s=h16(d*sum);}
}
