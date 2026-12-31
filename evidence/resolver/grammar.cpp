// Responses and integrated likelihood for the two independent tests on a stored item.
#include <cstdint>
#include <cmath>
#include <algorithm>
using Count=unsigned __int128;
extern "C" int answers(int m,const int *rule,const int *mask,int n,int width,
                       const int *events,int8_t *pred) {
    if(m<1 || n<1 || width<1 || width>18) return 1;
    for(int i=0;i<n*width;i++) if(events[i]<0 || events[i]>20) return 2;
    for(int j=0;j<m;j++) if(rule[j]<0 || rule[j]>=64 || mask[j]<0 || mask[j]>=1024) return 3;
    for(int i=0;i<n;i++) for(int j=0;j<m;j++) {
        int a=-1,z=0,r=rule[j],u=mask[j];
        for(int s=0;s<width;s++) {
            int t=events[i*width+s],k=t/2;
            if(!(u>>k&1)) continue;
            int h=(a<0)?0:(a==k)?1:2;
            if(r>>h&1) a=k;
            if(r>>(h+3)&1) z=t%2;
        }
        pred[i*m+j]=z;
    }
    return 0;
}

// Marginals sum to integrated likelihood, separately for one and multiple versions.
extern "C" int marginal(int classes,int q,int n,int k,const uint32_t *bits,double *out) {
    if(n<1 || n>32 || q<1 || q>120 || (k!=2 && k!=3) || classes<1) return 1;
    const uint32_t mask=n==32?~uint32_t(0):(uint32_t(1)<<n)-1;
    uint64_t cube[33]={1};
    for(int i=1;i<=32;i++) cube[i]=cube[i-1]*3;
    const double scale=std::pow(double(q),k)*k*std::pow(double(k),n);
    for(int j=0;j<classes;j++,bits+=q,out+=2*q) {
        Count m[120]={};
        for(int a=0;a<q;a++) {
            out[a]=bits[a]==mask?1./q:0;
            for(int b=a;b<q;b++) {
                uint32_t any=bits[a]|bits[b],both=bits[a]&bits[b];
                if(k==2) {
                    if(any==mask) {
                        Count u=Count(a==b?1:2)<<__builtin_popcount(both);
                        m[a]+=u;m[b]+=u;
                    }
                    continue;
                }
                for(int c=b;c<q;c++) {
                    if((any|bits[c])!=mask) continue;
                    int all=__builtin_popcount(both&bits[c]);
                    int two=__builtin_popcount(both|(any&bits[c]))-all;
                    int mult=a==c?1:(a==b||b==c)?3:6;
                    Count u=(Count(cube[all])<<two)*mult;
                    m[a]+=u;m[b]+=u;m[c]+=u;
                }
            }
        }
        for(int i=0;i<q;i++) out[i+q]=double(m[i])/scale;
    }
    return 0;
}
