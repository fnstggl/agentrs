// Independent paid calls precompute which item each ranking would choose.
// No per-installation state survives the function.
#include <algorithm>
#include <array>
#include <cstdint>
using B=std::uint8_t;
constexpr int N=40320;

extern "C" int offers(int n,const B* x,B* ranks,B* ans){
    std::array<int,8> p={0,1,2,3,4,5,6,7};
    int j=0;
    do {
        std::copy(p.begin(),p.end(),ranks+8*j);
        for(int i=0;i<n;i++){
            B item=8;
            for(int k=0;k<3;k++){
                int mask=x[3*i+k];
                if(!(mask&(1<<item)))
                    for(int b:p) if(mask&(1<<b)){item=b;break;}
            }
            ans[(n+i)*N+j]=item;
            for(int b:p) if(x[3*i+2]&(1<<b)){ans[i*N+j]=b;break;}
        }
        j++;
    } while(std::next_permutation(p.begin(),p.end()));
    return j;
}

// For a fixed set of five other contributions, a new vote helps exactly
// when a bin has positive remaining demand. Score every possible ranking.
extern "C" void gains(int n,const B* choices,const B* deficits,B* score){
    for(int i=0;i<n;i++){
        auto c=choices+i*N;
        auto w=deficits+8*i;
        for(int j=0;j<N;j++) score[j]+=w[c[j]];
    }
}
