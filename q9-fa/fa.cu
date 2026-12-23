// Q [head,query,D] f32, K,V [kv_head,key,D] half, mask [query,key] half.
// Strides in elements. 4 GQA heads per K/V. One sequence per call.
#include <cuda_fp16.h>
#include <math_constants.h>
using u=unsigned;
#define D __device__ __forceinline__
#define ARGS const float* q,const half* k,const half* v,const half* mask,float* out,int nq,int nk,int qs,int qh,int ks,int kh,int vs,int vh,int ms,float scale
D u pairh(float a,float b){half2 h=__floats2half2_rn(a,b);return reinterpret_cast<u&>(h);}
D void mma(float* d,u a,u b,u c,u e,u x,u y){
 asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
  :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a),"r"(b),"r"(c),"r"(e),"r"(x),"r"(y));
}
D int ix(int r,int c){return r*256+(c^((r&7)*8));}
D void stage(half* sm,const half* g,int stride,int n){
 #pragma unroll
 for(int i=threadIdx.x;i<1024;i+=128){
  int r=i>>5,c=(i&31)*8;
  u a=__cvta_generic_to_shared(sm+ix(r,c));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"::"r"(a),"l"(g+(r<n?r:0)*stride+c),"r"(r<n?16:0):"memory");
 }
}
D float factor(float x,float m){return x==-CUDART_INF_F?0.f:__expf(x-m);}
extern "C" __global__ __launch_bounds__(128,1) void flash256(ARGS){
 __shared__ __align__(16) half sk[32*256],sv[32*256];
 int w=threadIdx.x>>5,l=threadIdx.x&31,g=l>>2,t=l&3,h=blockIdx.y;
 int row=blockIdx.x*64+w*16+g;
 u a[16][4];
 #pragma unroll
 for(int i=0;i<16;i++){
  #pragma unroll
  for(int j=0;j<4;j++){
   int r=row+(j&1)*8;
   auto p=q+h*qh+(r<nq?r:0)*qs+i*16+(j>>1)*8+t*2;
   a[i][j]=pairh(p[0],p[1]);
  }
 }
 float o[32][4]={},m[2]={-CUDART_INF_F,-CUDART_INF_F},z[2]={};
 for(int base=0;base<nk;base+=32){
  int left=nk-base;
  stage(sk,k+(h/4)*kh+base*ks,ks,left);
  asm volatile("cp.async.commit_group;":::"memory");
  stage(sv,v+(h/4)*vh+base*vs,vs,left);
  asm volatile("cp.async.commit_group; cp.async.wait_group 1;":::"memory");
  __syncthreads();
  float s[4][4]={};
  #pragma unroll 4
  for(int i=0;i<16;i++){
   #pragma unroll
   for(int j=0;j<4;j++){
    u x,y,ptr=__cvta_generic_to_shared(sk+ix(8*j+(l&7),i*16+((l>>3)&1)*8));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];":"=r"(x),"=r"(y):"r"(ptr));
    mma(s[j],a[i][0],a[i][1],a[i][2],a[i][3],x,y);
   }
  }
  u p[4][2];
  #pragma unroll
  for(int b=0;b<2;b++){
   int r=row+8*b;float mx=m[b];
   #pragma unroll
   for(int j=0;j<8;j++){
    int c=base+(j/2)*8+t*2+(j&1);
    float& x=s[j/2][b*2+(j&1)];
    x=(r<nq && c<nk)?fmaf(x,scale,__half2float(mask[r*ms+c])):-CUDART_INF_F;
    mx=fmaxf(mx,x);
   }
   mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,1));mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,2));
   float corr=factor(m[b],mx), sum=0;
   #pragma unroll
   for(int j=0;j<4;j++){
    float a0=factor(s[j][b*2],mx),a1=factor(s[j][b*2+1],mx);
    p[j][b]=pairh(a0,a1);sum+=a0+a1;
   }
   sum+=__shfl_xor_sync(~0u,sum,1);sum+=__shfl_xor_sync(~0u,sum,2);
   z[b]=z[b]*corr+sum;m[b]=mx;
   #pragma unroll
   for(int j=0;j<32;j++){o[j][2*b]*=corr;o[j][2*b+1]*=corr;}
  }
  asm volatile("cp.async.wait_group 0;":::"memory");__syncthreads();
  #pragma unroll
  for(int j=0;j<32;j++){
   #pragma unroll
   for(int i=0;i<4;i+=2){
    u x,y,ptr=__cvta_generic_to_shared(sv+ix(i*8+(l&15),j*8));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1},[%2];":"=r"(x),"=r"(y):"r"(ptr));
    mma(o[j],p[i][0],p[i][1],p[i+1][0],p[i+1][1],x,y);
   }
  }
  __syncthreads();
 }
 #pragma unroll
 for(int b=0;b<2;b++)if(row+8*b<nq){
  float inv=z[b]>0?1.f/z[b]:0;
  #pragma unroll
  for(int j=0;j<32;j++){
   int d=((row+8*b)*16+h)*256+j*8+t*2;
   out[d]=o[j][2*b]*inv;out[d+1]=o[j][2*b+1]*inv;
  }
 }
}
// One warp per head, 4 warps read a common KV slice. The partial buffer is per launch stream.
extern "C" __global__ void split256(ARGS){
 int lane=threadIdx.x&31,h=blockIdx.y*4+(threadIdx.x>>5),base=blockIdx.x*128;
 float a[8],o[8]={},m=-CUDART_INF_F,z=0;
 #pragma unroll
 for(int i=0;i<8;i++)a[i]=q[h*qh+lane*8+i];
 k+=kh*(h/4)+lane*8;v+=vh*(h/4)+lane*8;
 #pragma unroll 4
 for(int j=base;j<min(nk,base+128);j++){
  uint4 x=*(const uint4*)(k+j*ks),y=*(const uint4*)(v+j*vs);
  float s=0;
  #pragma unroll
  for(int i=0;i<8;i++)s=fmaf(a[i],__half2float(((half*)&x)[i]),s);
  #pragma unroll
  for(int i=16;i;i/=2)s+=__shfl_xor_sync(~0u,s,i);
  s=fmaf(s,scale,__half2float(mask[j]));
  float mx=fmaxf(s,m),corr=factor(m,mx),p=factor(s,mx);
  z=z*corr+p;m=mx;
  #pragma unroll
  for(int i=0;i<8;i++)o[i]=o[i]*corr+p*__half2float(((half*)&y)[i]);
 }
 float* d=out+(blockIdx.x*16+h)*260;
 #pragma unroll
 for(int i=0;i<8;i++)d[lane*8+i]=o[i];
 if(!lane){d[256]=m;d[257]=z;}
}
extern "C" __global__ void join256(const float* tmp,float* dst,int parts){
 int h=blockIdx.x,l=threadIdx.x;float v=0,m=-CUDART_INF_F,z=0;
 for(int i=0;i<parts;i++){
  const float* p=tmp+(i*16+h)*260;
  float mx=fmaxf(m,p[256]),r=factor(m,mx),a=factor(p[256],mx);
  z=z*r+p[257]*a;v=v*r+p[l]*a;m=mx;
 }
 dst[h*256+l]=z>0?v/z:0;
}
