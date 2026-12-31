// Independent three-route integration, after grouping equal mismatch bit strings.
// Only the first path is distinguished. Sum all possibilities for its two partners.
#include <algorithm>
#include <cstdint>
using Acc = unsigned __int128;
struct Group {uint32_t misses; unsigned copies; int count;};
struct Pair {uint32_t both,any; int count,mult;};

extern "C" int verify_three(int n,int rules,int q,const uint32_t* bits,double* out) {
    if(n<1 || n>32 || q<1 || q>120 || rules<1) return 1;
    Acc powers[33]={1};
    for(int j=1;j<=32;j++) powers[j]=3*powers[j-1];
    for(int r=0; r<rules; ++r, bits+=q, out+=2*q) {
        Group alternatives[120]={};
        int groups=0,ptr[120];
        for(int a=0;a<q;a++){
            if(n<32 && bits[a]>>n) return 2;
            out[a]=bits[a]?0.:1./q;
            int i=0;
            while(i<groups && alternatives[i].misses!=bits[a]) ++i;
            if(i==groups){
                alternatives[i].misses=bits[a];
                alternatives[i].count=__builtin_popcount(bits[a]);
                groups++;
            }
            alternatives[i].copies++;
            ptr[a]=i;
        }
        Pair pairs[7260];
        int total=0;
        for(int j=0;j<groups;j++)for(int k=0;k<=j;k++){
            const auto& x=alternatives[j];
            const auto& y=alternatives[k];
            int mult=int(x.copies*y.copies)*(j==k?1:2);
            pairs[total++]={x.misses&y.misses,x.misses|y.misses,x.count+y.count,mult};
        }
        double weights[120];
        for(int i=0;i<groups;i++){
            const auto& x=alternatives[i];
            Acc mass=0;
            for(int j=0;j<total;j++){
                const auto& p=pairs[j];
                if(x.misses&p.both) continue;
                int bad=__builtin_popcount(x.misses|p.any);
                // Each bad row has either one or two mismatches.
                int once=2*bad-p.count-x.count;
                if(once<0 || once>bad) return 3;
                mass+=(powers[n-bad]*p.mult)<<once;
            }
            // Equivalent fractions with the stored three-vote normalization.
            weights[i]=double(3*mass)/double(3*q*q*q*powers[n]);
        }
        for(int j=0;j<q;j++) out[q+j]=weights[ptr[j]];
    }
    return 0;
}
