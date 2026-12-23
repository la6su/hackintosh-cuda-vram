#include <cuda.h>
#include <cstdlib>
#include <stdint.h>
#include <stdio.h>
#include <vector>
#include <array>
#include <string>
#include <fstream>
#include <algorithm>
#include <random>
#include <chrono>
#include <cstring>
#include <cmath>
#define CHECK(x) do {int r_=(x);if(r_){fprintf(stderr,"line %d %s failed: %d\n",__LINE__,#x,r_);exit(1);}}while(0)
using namespace std;
using Bytes=vector<uint8_t>;
mt19937 rng(4901);
CUdeviceptr alloc(size_t n,const void *h=nullptr){
 CUdeviceptr p;CHECK(cuMemAlloc(&p,n));if(h)CHECK(cuMemcpyHtoD(p,h,n));return p;
}
using H=_Float16;
int main(int argc,char **argv){
 if(argc!=2){fprintf(stderr,"Usage: micro path/to/fa.cubin\n");return 2;}
 if(!getenv("ALLOW_GPU_TESTS") || strcmp(getenv("ALLOW_GPU_TESTS"),"1")){fprintf(stderr,"GPU test disabled. Read RESULTS.md before opting in.\n");return 2;}
 setbuf(stdout,nullptr);CHECK(cuInit(0));CUdevice dev;CUcontext ctx;CHECK(cuDeviceGet(&dev,0));CHECK(cuCtxCreate(&ctx,0,dev));
 CUmodule mod;CHECK(cuModuleLoad(&mod,argv[1]));CUfunction f,s,j;
 CHECK(cuModuleGetFunction(&f,mod,"flash256"));CHECK(cuModuleGetFunction(&s,mod,"split256"));CHECK(cuModuleGetFunction(&j,mod,"join256"));
 int total=0;
 for(auto [n,L,mode]:vector<array<int,3>>{{1,1,1},{15,15,0},{16,16,2},{17,17,0},{31,31,0},{32,32,1},{33,33,0},{63,127,0},{65,255,1},{7,256,2},{1,257,0},{256,512,0},{1,32768,0},{256,32768,0}}){
  int qs=4096,qh=256,ks=1024,kh=256,ms=L,parts=(L+127)/128;float scale=0.0625;
  vector<float> q(n*qs);vector<H> k(L*ks),v(L*ks),mask(n*L);
  normal_distribution<float> norm;
  for(auto&x:q)x=norm(rng);
  for(auto&x:k)x=mode==1?0:norm(rng);
  for(int i=0;i<v.size();i++)v[i]=mode==2?(i%256==(i/ks)%256):norm(rng);
  for(int r=0;r<n;r++)for(int t=0;t<L;t++){
   bool closed=(n>1 && r==0)||(t>r+L-n)||(r%3==0&&t<32&&L>64);
   mask[r*L+t]=closed?-INFINITY:(mode==1?0:float(int(rng()%5)-2)/8);
  }
  auto a=alloc(q.size()*4,q.data()),b=alloc(k.size()*2,k.data()),c=alloc(v.size()*2,v.data()),d=alloc(mask.size()*2,mask.data());
  size_t count=q.size(),nt=parts*16*260;
  auto raw=alloc((count+128)*4),dst=raw+256,buf=alloc((nt+128)*4),tmp=buf+256;
  vector<float> res(count+128),other;
  for(int split=0;split<=(n==1);split++){
   CHECK(cuMemsetD8(raw,0xa5,res.size()*4));CHECK(cuMemsetD8(buf,0xa5,(nt+128)*4));
   auto ptr=split?tmp:dst;
   void* args[]={&a,&b,&c,&d,&ptr,&n,&L,&qs,&qh,&ks,&kh,&ks,&kh,&ms,&scale};void* args2[]={&tmp,&dst,&parts};
   auto launch=[&](){
    CHECK(cuLaunchKernel(split?s:f,split?parts:(n+63)/64,split?4:16,1,128,1,1,0,0,args,nullptr));
    if(split)CHECK(cuLaunchKernel(j,16,1,1,256,1,1,0,0,args2,nullptr));
    CHECK(cuCtxSynchronize());};
   launch();CHECK(cuMemcpyDtoH(res.data(),raw,res.size()*4));
   auto start=chrono::steady_clock::now();launch();double ms1=chrono::duration<double,milli>(chrono::steady_clock::now()-start).count();
   vector<float> again(res.size());CHECK(cuMemcpyDtoH(again.data(),raw,res.size()*4));
   if(memcmp(res.data(),again.data(),res.size()*4))return 4;
   for(auto [p0,len]:vector<pair<CUdeviceptr,size_t>>{{raw,count},{buf,nt}})for(auto off:{size_t(0),len+64}){
    uint8_t bb[256];CHECK(cuMemcpyDtoH(bb,p0+off*4,256));for(auto x:bb)if(x!=0xa5)return 5;}
   for(int i=0;i<count;i++)if(!isfinite(res[64+i]))return 6;
   double absmax=0,se=0,ss=0;int tests=0;
   for(int r=0;r<n;r++)for(int h=0;h<16;h++){
    if(L>1024 && n>1 && (!(r==0||r==17||r==255)||h%4!=3))continue;
    vector<double> scores(L);double mx=-INFINITY,z=0;
    for(int t=0;t<L;t++){double x=0;for(int e=0;e<256;e++)x+=double(q[r*qs+h*qh+e])*double(k[t*ks+(h/4)*kh+e]);
     mx=max(mx,scores[t]=x*scale+mask[r*L+t]);}
    double acc[256]={};
    for(int t=0;t<L;t++)if(isfinite(scores[t])){double x=exp(scores[t]-mx);z+=x;
     for(int e=0;e<256;e++)acc[e]+=x*double(v[t*ks+(h/4)*kh+e]);}
    for(int e=0;e<256;e++){
     double ref=z>0?acc[e]/z:0,err=abs(ref-res[64+r*qs+h*qh+e]);if(!z && err)return 7;
     absmax=max(absmax,err);ss+=ref*ref;se+=err*err;tests++;
    }
   }
   printf("n=%d L=%d split=%d tests=%d max=%g rel=%g ms=%.4f\n",n,L,split,tests,absmax,sqrt(se/max(1e-20,ss)),ms1);
   if(absmax>.004 || se>.002*.002*ss)return 9;
   total+=tests;
  }
  for(auto p:{a,b,c,d,raw,buf})CHECK(cuMemFree(p));
 }
 CHECK(cuModuleUnload(mod));CHECK(cuCtxDestroy(ctx));printf("PASS values=%d\n",total);
}
