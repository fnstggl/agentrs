// Exact incremental error vector over complete byte-aligned reset orders.
#include <cstdint>
using U=uint64_t;
static U state(U z,U stop){
    U g=~stop & 0xfefefefefefefefeULL;
    z|=g&(z<<1);
    g&=g<<1;
    z|=g&(z<<2);
    g&=g<<2;
    z|=g&(z<<4);
    return (z<<1)&0xfefefefefefefefeULL;
}
extern "C" int marking_loss(int n,int from,int site,const U* active,const U* terms,const U* target,int* out){
    if(n<1 || n>32 || from<0 || from>=n || from%4 || n%4 || site<0 || site>2)return -1;
    int len=(n+7)/8;
    for(int j=0;j<12168;++j){
        int err=0;
        for(int i=from/8;i<len;++i){
            U g=active[i],a=active[len+i],b=active[2*len+i],p=active[3*len+i],f=terms[len*j+i];
            U r=site==0?(p&f):site==1?state(a&f,b):state(a,b|f);
            U mask=(i==from/8 && from%8)?0xffffffff00000000ULL:~U(0);
            err+=__builtin_popcountll(((g&r)^target[i])&mask);
        }
        out[j]+=err;
    }
    return 0;
}
