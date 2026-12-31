// Marginalize disjoint failure-pattern cases on the public vote grammar.
#include <cstdint>
#include <array>
#include <cmath>
using Int=unsigned __int128;
constexpr int L=120;
extern "C" int deadline(int n,int nclass,const std::uint32_t *miss,double *v){
    if(n<1||n>32||nclass!=12) return 1;
    std::uint64_t pow3[33]={1};
    for(int i=0;i<n;i++)pow3[i+1]=pow3[i]*3;
    const double den=(L*L*L*3.)*pow3[n];
    for(int r=0;r<nclass;r++){
        std::array<Int,L> slots{};
        const auto *bad=miss+L*r;
        for(int c=0;c<L;c++){
            if(n<32 && bad[c]>>n) return 2;
            v[2*r*L+c]=!bad[c]?1./L:0.;
            for(int b=0;b<=c;b++){
                auto disallow=bad[c]&bad[b];
                auto parity=bad[c]^bad[b];
                auto either=bad[c]|bad[b];
                for(int a=0;a<=b;a++){
                    if(bad[a]&disallow) continue;
                    int perfect=n-__builtin_popcount(either|bad[a]);
                    int partial=__builtin_popcount(parity^bad[a]);
                    int ways=(a==c)?1:((a==b||b==c)?3:6);
                    Int weight=(Int(pow3[perfect])*ways)<<partial;
                    for(int idx:{a,b,c})slots[idx]+=weight;
                }
            }
        }
        for(int i=0;i<L;i++)v[(2*r+1)*L+i]=double(slots[i])/den;
    }
    return 0;
}
