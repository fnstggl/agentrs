// Cross moments of votes under the unordered triple likelihood.
#include <cstdint>
#include <array>
#include <cmath>
using Count=unsigned __int128;

extern "C" int belief(int n,int r,const uint32_t *bits,double *single,double *multi) {
    constexpr int m=120;
    if(n<1 || n>32 || r<1) return 1;
    const uint32_t mask=n==32?~uint32_t(0):(uint32_t(1)<<n)-1;
    uint64_t power[33]={1};
    for(int i=1;i<=32;i++) power[i]=power[i-1]*3;
    const double divisor=9.*power[n]*m*m*m;
    for(int i=0;i<r;i++,bits+=m,single+=m,multi+=m*m) {
        std::array<Count,m*m> value{};
        for(int a=0;a<m;a++) {
            single[a]=bits[a]==mask?1./m:0;
            for(int b=a;b<m;b++){
                uint32_t xy=bits[a]|bits[b],both=bits[a]&bits[b];
                for(int c=b;c<m;c++) {
                    if((xy|bits[c])!=mask) continue;
                    int all=__builtin_popcount(both&bits[c]);
                    int two=__builtin_popcount(both|(xy&bits[c]))-all;
                    Count add=(Count(power[all])<<two)*(a==c?1:a==b||b==c?3:6);
                    value[a*m+a]+=add;
                    value[b*m+b]+=add;
                    value[c*m+c]+=add;
                    value[a*m+b]+=add; value[b*m+a]+=add;
                    value[a*m+c]+=add; value[c*m+a]+=add;
                    value[b*m+c]+=add; value[c*m+b]+=add;
                }
            }
        }
        for(int j=0;j<m*m;j++) multi[j]=double(value[j])/divisor;
    }
    return 0;
}
