// Lower bounds on the number of final masks needed by a Static profile.
#include <cstdint>
#include <algorithm>
#include <array>
using U=uint64_t;
struct Bound {
  static const int n=42;
  U neighbor[n]{}, best=0;
  int size=0;
  static int pick(U v) { return __builtin_ctzll(v); }
  static U one(int j) { return U(1)<<j; }
  void search(U left,U chosen,int s) {
    // Cover remaining candidates by independent sets to limit the depth.
    int order[n], color[n], k=0, nc=0;
    for(U a=left;a;){
      U b=a;
      nc++;
      while(b) {
        int j=pick(b);
        order[k]=j; color[k++]=nc;
        a^=one(j); b^=one(j); b&=~neighbor[j];
      }
    }
    for (int i=k-1;i>=0;i--) {
      if(s+color[i]<=size) return;
      int j=order[i];
      U x=left&neighbor[j];
      if (x) search(x,chosen|one(j),s+1);
      else if (s+1>size) {size=s+1; best=chosen|one(j);}
      left^=one(j);
    }
  }
  U solve(const unsigned char* ranking){
    int need[n], ban[n];
    for(int r=0;r<6;r++){
      int skip=0;
      for(int t=0;t<7;t++){
        int j=r*7+t;
        need[j]=(1<<ranking[8*r+t])|(1<<ranking[8*r+t+1]);
        ban[j]=skip;
        skip|=1<<ranking[8*r+t];
        for(int k=0;k<j;k++){
          if((need[j]&ban[k])||(need[k]&ban[j])){
            neighbor[j]|=one(k);
            neighbor[k]|=one(j);
          }
        }
      }
    }
    search(one(n)-1,0,0);
    return best;
  }
};
extern "C" void certificate(int n,const unsigned char* ranking,U* out){
  for(int i=0;i<n;i++) out[i]=Bound{}.solve(ranking+48*i);
}
