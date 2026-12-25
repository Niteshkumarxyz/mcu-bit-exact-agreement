// Miss rate of four digests when k values of one channel change by +-1 (byte lane = channel mod 4)
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static uint64_t s[2]={0x1234567,0x9abcdef1};
static inline uint64_t rn(){uint64_t a=s[0],b=s[1];s[0]=b;a^=a<<23;s[1]=a^b^(a>>17)^(b>>26);return s[1]+b;}
static uint32_t T[256];
static uint32_t fw(const uint32_t*w,int n){uint32_t h=2166136261u;for(int i=0;i<n;++i)h=(h^w[i])*16777619u;return h;}
static uint32_t wd(const uint32_t*w,int n){uint32_t h=2166136261u;for(int i=0;i<n;++i){h^=w[i];h=((h<<13)|(h>>19))*0x9E3779B1u;}return h;}
static uint32_t fb(const uint8_t*p,int n){uint32_t h=2166136261u;for(int i=0;i<n;++i)h=(h^p[i])*16777619u;return h;}
static uint32_t cr(const uint8_t*p,int n){uint32_t c=~0u;for(int i=0;i<n;++i)c=T[(c^p[i])&255]^(c>>8);return ~c;}
int main(int ac,char**av){
  long N=atol(av[1]);
  for(int i=0;i<256;++i){uint32_t c=i;for(int k=0;k<8;++k)c=c&1?0xEDB88320u^(c>>1):c>>1;T[i]=c;}
  static uint32_t a[64],b[64];
  for(int lane=0;lane<4;++lane){
    long m[4]={0};
    for(long t=0;t<N;++t){
      for(int i=0;i<64;i+=2){uint64_t r=rn();a[i]=(uint32_t)r;a[i+1]=r>>32;}
      memcpy(b,a,sizeof a);
      int k=2+rn()%31,ch=0;
      for(int q=0;q<k;++q){int w=rn()&63;int8_t*v=(int8_t*)&b[w]+lane;int8_t o=((int8_t*)&a[w])[lane];int d=(rn()&1)?1:-1;int x=o+d;if(x>127||x<-128)continue;*v=x;}
      for(int i=0;i<64;++i)ch+=a[i]!=b[i];
      if(ch<2){--t;continue;}
      m[0]+=fw(a,64)==fw(b,64);m[1]+=wd(a,64)==wd(b,64);
      if(t<N/8){m[2]+=fb((uint8_t*)a,256)==fb((uint8_t*)b,256);m[3]+=cr((uint8_t*)a,256)==cr((uint8_t*)b,256);}
    }
    printf("lane %d trials %ld missed: FNV-1a words %ld, word digest %ld; of %ld: FNV-1a bytes %ld, CRC-32 %ld\n",lane,N,m[0],m[1],N/8,m[2],m[3]);
  }
}
