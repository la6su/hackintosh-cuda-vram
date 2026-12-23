#include <stdint.h>
#include <stdio.h>
#include <stdbool.h>
#include <string.h>
#include <stdlib.h>
static uint32_t rd4(const void *p){uint32_t t; memcpy(&t,p,4); return t;}
static uint64_t rd8(const void *p){uint64_t t; memcpy(&t,p,8); return t;}
#include "guard.inc"
static int tested=0;
#define TRY(expr,expected) do{tested++;if((expr)!=(expected)){fprintf(stderr,"failed at %d: %s\n",__LINE__,#expr);exit(1);}}while(0)
int main(void){
 const int rows[]={4096,4096,8192,12288},b[]={16,48,16,16};
 for(int h=0;h<4;h++){
  uint32_t x[29][3]={0};const void *p[29];for(int i=0;i<29;i++)p[i]=x[i];
  int f=h==3,w=f+1,r=rows[h],k=b[h];
  x[0][0]=16;x[1][0]=f*32;x[2][0]=48;x[5][0]=64;x[8][0]=2;
  x[12][2]=x[15][0]=k;x[13][0]=x[17][0]=r;x[14][0]=x[16][0]=256;x[28][2]=4;
  for(int j=18;j<=23;j+=5){
   x[j][2]=x[j+1][2]=1;x[j+2][0]=r*k;x[j+3][0]=k*72*256;x[j+4][0]=r*256;
  }
  unsigned dims[]={29,w,f?4:r/32,f?192:1,1,32,8,1,48384};
#define MATCH matched(p,dims[0],dims[1],dims[2],dims[3],dims[4],dims[5],dims[6],dims[7],dims[8])
  TRY(MATCH,true);
  for(int j=0;j<9;j++){dims[j]++;TRY(MATCH,false);dims[j]--;}
  for(int i=0;i<29;i++){
   if(i==9 || (!f && i==8))continue;
   unsigned *a=&x[i][i==12||i==18||i==19||i==23||i==24||i==28?2:0];
   unsigned old=*a; *a=old?0:1; TRY(MATCH,false); *a=old;
  }
  for(int j=1;j<16;j++){x[2][0]=48+j;TRY(MATCH,false);}x[2][0]=48;
  x[14][0]=x[16][0]=192;TRY(MATCH,false);
 }
 printf("PASS %d dispatch checks\n",tested);
}
