#include <dlfcn.h>
#include <cstring>
#include <cmath>
// Isolated b12921, one CUDA0 backend and stream, one sequence.
namespace qfa {
static bool enabled(){static bool active=getenv("QFA_CUBIN")!=nullptr;return active;}
static bool gpu(ggml_backend_dev_t d){return d && !strcmp(ggml_backend_dev_name(d),"CUDA0");}
static bool shape(const ggml_tensor *o){
 if(!o || o->op!=GGML_OP_FLASH_ATTN_EXT || o->src[4] || o->src[5])return false;
 auto q=o->src[0],k=o->src[1],v=o->src[2],m=o->src[3];
 if(!q||!k||!v||!m)return false;
 auto n=q->ne[1],L=k->ne[1];
 float p[3];memcpy(p,o->op_params,sizeof p);
 auto valid=[](const ggml_tensor*t,ggml_type type,int a,int b,int c){
   return t->type==type&&t->ne[0]==a&&t->ne[1]==b&&t->ne[2]==c&&t->ne[3]==1&&t->nb[0]==ggml_type_size(type);
 };
 return n>=1 && n<=256 && L>=1 && L<=33024 && n<=L &&
  valid(q,GGML_TYPE_F32,256,n,16)&&valid(k,GGML_TYPE_F16,256,L,4)&&valid(v,GGML_TYPE_F16,256,L,4)&&
  valid(m,GGML_TYPE_F16,L,n,1)&&valid(o,GGML_TYPE_F32,256,16,n)&&ggml_is_contiguous(o)&&
  k->nb[1]==2048&&v->nb[1]==2048&&k->nb[2]==512&&v->nb[2]==512&&
  q->nb[1]%4==0&&q->nb[2]%4==0&&q->nb[1]<=65536&&q->nb[2]<=65536&&
  m->nb[1]==2*size_t(L)&&std::isfinite(p[0])&&p[0]>0 && p[1]==0&&p[2]==0;
}
static void describe(const ggml_tensor*o){
 fprintf(stderr,"QFA node %s %s",o->name,shape(o)?"ok":"unsupported");
 for(int i=0;i<6;i++)if(auto t=o->src[i])fprintf(stderr," s%d=%s[%lld,%lld,%lld,%lld](%zu,%zu,%zu)",i,ggml_type_name(t->type),(long long)t->ne[0],(long long)t->ne[1],(long long)t->ne[2],(long long)t->ne[3],t->nb[0],t->nb[1],t->nb[2]);
 fprintf(stderr,"\n");
}
static void* driver;
static void *module,*f,*split,*join,*stream;
static uint64_t scratch;
static ggml_backend_t owner;
static int pp,tg;
#define BIND(name,...) auto name=reinterpret_cast<int(*)(__VA_ARGS__)>(dlsym(driver,#name));GGML_ASSERT(name)
#define SUCCESS(expr) do{int status=(expr);if(status!=0){fprintf(stderr,"QFA %s failed %d\n",#expr,status);return false;}}while(0)
static bool dispatch(ggml_backend_t be,ggml_tensor*o){
 if(!shape(o)){describe(o);return false;}
 if(!driver)driver=dlopen(getenv("QFA_LIB"),RTLD_NOW|RTLD_LOCAL);
 if(!driver)return false;
 BIND(cuStreamGetFlags,void*,unsigned*);
 BIND(cuLaunchKernel,void*,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void*,void**,void**);
 // Pinned sm89 plugin, Mac libc++ context prefix: int, std::string, copy_event, streams[0][0].
 void *st=nullptr;memcpy(&st,(const char*)be->context+40,sizeof st);
 if(!st || (owner && (owner!=be||st!=stream)))return false;
 if(!owner){
  unsigned flags=0;SUCCESS(cuStreamGetFlags(st,&flags));
  BIND(cuModuleLoad,void**,const char*);BIND(cuModuleGetFunction,void**,void*,const char*);
  BIND(cuMemAlloc_v2,uint64_t*,size_t);
  SUCCESS(cuModuleLoad(&module,getenv("QFA_CUBIN")));
  SUCCESS(cuModuleGetFunction(&f,module,"flash256"));
  SUCCESS(cuModuleGetFunction(&split,module,"split256"));
  SUCCESS(cuModuleGetFunction(&join,module,"join256"));
  SUCCESS(cuMemAlloc_v2(&scratch,258*16*260*4));
  owner=be;stream=st;describe(o);
 }
 auto q=o->src[0],k=o->src[1],v=o->src[2],m=o->src[3];
 for(int i=0;i<4;i++){
  auto t=o->src[i];
  if(!t->data||!t->buffer||ggml_backend_buffer_is_host(t->buffer))return false;
 }
 if(!o->data||((uintptr_t(k->data)|uintptr_t(v->data))&15))return false;
 int n=q->ne[1],L=k->ne[1],qs=q->nb[1]/4,qh=q->nb[2]/4,ks=k->nb[1]/2,kh=k->nb[2]/2,vs=v->nb[1]/2,vh=v->nb[2]/2,ms=m->nb[1]/2;
 float scale;memcpy(&scale,o->op_params,4);
 int parts=(L+127)/128;void *out=n==1?(void*)scratch:o->data;
 void* args[]={&q->data,&k->data,&v->data,&m->data,&out,&n,&L,&qs,&qh,&ks,&kh,&vs,&vh,&ms,&scale};
 SUCCESS(cuLaunchKernel(n==1?split:f,n==1?parts:(n+63)/64,n==1?4:16,1,128,1,1,0,st,args,nullptr));
 if(n==1){
  void *a2[]={&scratch,&o->data,&parts};
  SUCCESS(cuLaunchKernel(join,16,1,1,256,1,1,0,st,a2,nullptr));
  tg++;
 }else pp++;
 if(getenv("QFA_TRACE"))fprintf(stderr,"QFA exec n=%d L=%d scale=%g\n",n,L,scale);
 return true;
}
static void close(ggml_backend_t be){
 if(!owner || be!=owner)return;
 BIND(cuMemFree_v2,uint64_t);BIND(cuModuleUnload,void*);
 ggml_backend_synchronize(be);GGML_ASSERT(!cuMemFree_v2(scratch));GGML_ASSERT(!cuModuleUnload(module));
 fprintf(stderr,"QFA complete pp=%d tg=%d\n",pp,tg);
 owner=nullptr;stream=nullptr;module=nullptr;scratch=0;pp=tg=0;
 dlclose(driver);driver=nullptr;
}
#undef SUCCESS
#undef BIND
static ggml_status graph(ggml_backend_t be,ggml_cgraph *cg){
 int start=0;
 for(int i=0;i<cg->n_nodes;i++){
  auto node=cg->nodes[i];if(node->op!=GGML_OP_FLASH_ATTN_EXT)continue;
  if(start<i){
   auto gv=ggml_graph_view(cg,start,i);auto rc=be->iface.graph_compute(be,&gv);if(rc!=GGML_STATUS_SUCCESS)return rc;
  }
  if(!dispatch(be,node)){fprintf(stderr,"QFA dispatch refused\n");return GGML_STATUS_FAILED;}
  start=i+1;
 }
 if(start==cg->n_nodes)return GGML_STATUS_SUCCESS;
 if(!start)return be->iface.graph_compute(be,cg);
 auto gv=ggml_graph_view(cg,start,cg->n_nodes);return be->iface.graph_compute(be,&gv);
}
}
