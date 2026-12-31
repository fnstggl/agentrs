// Integer likelihood reconstruction using disagreement signatures.
#include <cstdint>
#include <vector>
#include <array>
#include <algorithm>
using Int=unsigned __int128;
constexpr unsigned R=120,L=2*R+1;

extern "C" int reconstruct(int n,const std::uint32_t *bad,double *joint,double *info,
                  std::int64_t *counts,unsigned *mode) {
    if(n<1 || n>32) return 1;
    std::uint64_t pow3[33]={1};
    for(int i=0;i<n;i++)pow3[i+1]=pow3[i]*3;
    std::vector<Int> diagonal(L),cross(L*L);
    Int weights[4]={},peak=0;
    unsigned first=0;
    auto add=[&](unsigned family,unsigned a,unsigned b,unsigned c,Int mass){
        unsigned rank=((family*L+a)*L+b)*L+c;
        if(mass>peak || (mass==peak && rank<first)) first=rank,peak=mass;
        ++counts[family];
        weights[family]+=mass;
        // Three draws from the empirical distribution give a
        // diagonal contribution for matching positions and two
        // opposite directions for each unordered pair of positions.
        diagonal[a]+=mass;diagonal[b]+=mass;diagonal[c]+=mass;
        cross[a*L+b]+=mass;cross[a*L+c]+=mass;cross[b*L+c]+=mass;
    };
    Int scale=Int(pow3[n])*R*R*R;
    if(!bad[0]) add(0,0,0,0,2*scale);
    for(unsigned j=1;j<=R;j++)if(!bad[j]) add(1,j,j,j,scale/R);
    for(unsigned e=1;e<=R+1;e+=R) {
        for(unsigned c=e;c<e+R;c++)for(unsigned b=e;b<=c;b++){
            auto forbidden=bad[b]&bad[c];
            auto parity=bad[b]^bad[c];
            auto present=bad[b]|bad[c];
            for(unsigned a=e;a<=b;a++) {
                ++counts[4];
                if(bad[a]&forbidden) continue;
                // With three misses excluded, the odd parity positions
                // have exactly one miss. No misses gives a factor of three.
                int one=__builtin_popcount(parity^bad[a]);
                int zero=n-__builtin_popcount(present|bad[a]);
                if(zero<0) return 2;
                int multiplicity=a==c?1:(a==b || b==c?3:6);
                add(e==1?2:3,a,b,c,(Int(pow3[zero])*multiplicity)<<one);
            }
        }
    }
    Int total=0;
    for(Int z:weights)total+=z;
    if(!total) return 3;
    for(unsigned i=0;i<L;i++)for(unsigned j=0;j<L;j++){
        Int count=cross[i*L+j]+cross[j*L+i]+(i==j?diagonal[i]:0);
        joint[i*L+j]=double(count)/double(9*total);
    }
    for(int i=0;i<4;i++) info[i]=double(weights[i])/double(total);
    info[4]=double(total)/double(5*scale);
    info[5]=double(peak)/double(total);
    info[6]=double(total);
    for(int i=2;i>=0;i--) {
        mode[i]=first%L;
        first/=L;
    }
    return 0;
}
