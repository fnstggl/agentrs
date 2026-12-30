// Batch proposed D01 semantics. No score labels, graph prior or host access.
#include <cstdint>
#include <cmath>
#include <algorithm>

namespace {
using Byte = std::int8_t;

int rounded(int n) {
    int t=std::abs(n), v=t/8;
    v+=(t%8>4 || (t%8==4 && (v&1)));
    return n<0 ? -v:v;
}

template<int step=8>
void advance(const Byte *g, const Byte *weights, const Byte *u, int tapes,
             int duration, std::int16_t *out, Byte *states) {
    // A command shifts the unquantized temperature by an even integer.
    // Translating before or after rounding gives identical ties.
    for (int b=0;b<tapes;b+=step) {
        int width=std::min(step,tapes-b);
        int a[8][step]={},prev[8][step]={},next[8][step];
        for (int t=0;t<duration;++t) {
            int reading[step]={};
            for(int j=0;j<8;++j) {
                int *p=g[3*j+2]?prev[g[3*j]]:a[g[3*j]];
                int *q=a[g[3*j+1]];
                for(int k=0;k<width;++k) {
                    int index=(b+k)*duration+t;
                    int v=rounded(3*a[j][k]+2*p[k]+q[k])+2*u[8*index+j];
                    next[j][k]=v;
                    reading[k]+=weights[j]*v;
                    if(states) states[8*index+j]=v;
                }
            }
            for(int k=0;k<width;++k) out[(b+k)*duration+t]=reading[k];
            for(int j=0;j<8;++j)
                for(int k=0;k<width;++k) {
                    prev[j][k]=a[j][k];
                    a[j][k]=next[j][k];
                }
        }
    }
}
}

extern "C" int compute(int n,const Byte *graphs,const Byte *weights,
                       int tapes,int duration,const Byte *u,std::int16_t *out,Byte *states) {
    if(n<1 || n>100000 || tapes<1 || tapes>1024 || duration<1 || duration>16) return 1;
    for(int j=0;j<8;++j) if(weights[j]<1 || weights[j]>4) return 2;
    for(int i=0;i<8*tapes*duration;++i) if(u[i]<-1 || u[i]>1) return 3;
    for(int j=0;j<n;++j) {
        const Byte *g=graphs+24*j;
        for(int k=0;k<24;++k) if(g[k]<0 || g[k]>(k%3==2?1:7)) return 4;
        int64_t idx=int64_t(j)*tapes*duration;
        advance(g,weights,u,tapes,duration,out+idx,states?states+8*idx:nullptr);
    }
    return 0;
}
