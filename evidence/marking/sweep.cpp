// Exact support, including operational duplicates. Each word occupies one byte.
#include <cstdint>
#include <algorithm>
using U=uint64_t;
static inline U past(U z,U stop){
    U carry=~stop & 0xfefefefefefefefeULL;
    z |= (z<<1)&carry;
    carry &= carry<<1;
    z |= (z<<2)&carry;
    carry &= carry<<2;
    z |= (z<<4)&carry;
    return (z<<1)&0xfefefefefefefefeULL;
}
extern "C" int marking_all(int len,int n,int count,const U* src,const U* fs,const U* y,int* out){
    if((len!=2 && len!=4) || n<0 || count!=12168)return -1;
    for(int j=0;j<n;++j){
        const U* g=src+4*len*j;
        const U* a=g+len;
        const U* b=a+len;
        const U* p=b+len;
        auto r=out+6*j;
        bool unedited=true;
        for(int i=0;i<len;++i) if((g[i]&p[i])!=y[i])unedited=false;
        for(int locus=0;locus<3;++locus){
            int first=unedited?-1:count,matches=0;
            for(int k=0;k<count;++k){
                const U* f=fs+k*len;
                int t=0;
                for(;t<len;++t){
                    U active=locus==0?(p[t]&f[t]):locus==1?past(a[t]&f[t],b[t]):past(a[t],b[t]|f[t]);
                    if((active&g[t])!=y[t]) break;
                }
                if(t==len){
                    ++matches;
                    first=std::min(first,k);
                }
            }
            r[2*locus]=first;
            r[2*locus+1]=matches;
        }
    }
    return 0;
}
