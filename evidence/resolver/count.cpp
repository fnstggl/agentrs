// Exact integer likelihoods on unordered triples. Real division only at the end.
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <vector>
using Count=unsigned __int128;
constexpr int r=120,d=1+2*r;
extern "C" int resolver(int n,const uint32_t *bits,double *second,double *laws,
                        int *best,int64_t *work,double *diag) {
    if(n<1 || n>32) return 1;
    uint32_t mask=n==32?~uint32_t(0):((uint32_t(1)<<n)-1);
    for(int i=0;i<d;i++) if((bits[i]&mask)!=bits[i]) return 2;
    std::vector<Count> post(d*d);
    uint64_t base[33]={1};
    for(int j=1;j<=32;j++) base[j]=base[j-1]*3;
    Count modes[4]={},total=0,maximum=0;
    auto add=[&](int family,int a,int b,int c,Count num) {
        modes[family]+=num;
        total+=num;
        work[family]++;
        if(num>maximum) {
            maximum=num;
            best[0]=a; best[1]=b; best[2]=c;
        }
        for(int u:{a,b,c}) for(int v:{a,b,c}) post[u*d+v]+=num;
    };
    Count m=Count(base[n])*r*r*r;
    if(bits[0]==mask) add(0,0,0,0,2*m);
    for(int i=1;i<=r;i++) if(bits[i]==mask) add(1,i,i,i,m/r);
    for(int k=0;k<2;k++) {
        int first=1+k*r,end=first+r;
        for(int a=first;a<end;a++) for(int b=a;b<end;b++) {
            auto xy=bits[a]|bits[b],both=bits[a]&bits[b];
            for(int c=b;c<end;c++) {
                work[4]++;
                if((xy|bits[c])!=mask) continue;
                int all=__builtin_popcount(both&bits[c]);
                int two=__builtin_popcount(both|(xy&bits[c]))-all;
                int mult=(a==c)?1:(a==b||b==c)?3:6;
                add(k+2,a,b,c,(Count(base[all])<<two)*mult);
            }
        }
    }
    if(!total) return 3;
    for(int i=0;i<d*d;i++) second[i]=double(post[i])/double(9*total);
    for(int i=0;i<4;i++) laws[i]=double(modes[i])/double(total);
    diag[0]=double(total)/double(5*m);
    diag[1]=double(maximum)/double(total);
    diag[2]=double(total);
    return 0;
}
