// Conventional fitter. Translate a bit field by two cyclic coordinate shifts.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

using U=std::uint64_t;
using I=std::int32_t;

namespace {
U translated(U x,int t) {
    int column=t%8;
    int row=t-column;
    U lsb=0x0101010101010101ULL*((1u<<column)-1);
    U out=((x<<column)&~lsb)|((x>>(8-column))&lsb);
    return row ? (out<<row)|(out>>(64-row)) : out;
}

template<bool second>
int loss(U tile,int n,const I* x,const I* target) {
    int total=0;
    for (int i=0;i<n;++i,x+=7) {
        U once=0,twice=0;
        for (int j=1;j<=x[0];++j) {
            U bits=translated(tile,x[j]);
            if (second) twice|=bits&once;
            once|=bits;
        }
        int d=__builtin_popcountll(once)+(second?__builtin_popcountll(twice):0)-target[i];
        total+=d*d;
    }
    return total;
}
}

extern "C" I moves(I n,const I* x,const I* target,I second,I runs,I steps,
                   std::uint32_t seed,I* results) {
    if (n<3 || n>32 || (second!=0 && second!=1) || steps<1 || steps>8192 ||
        runs<1 || runs>256) return -1;
    for(int i=0;i<n;++i) {
        if (x[7*i]<1 || x[7*i]>6 || target[i]<17 || target[i]>102) return -1;
        for (int j=1;j<=x[7*i];++j) if (x[7*i+j]<0 || x[7*i+j]>=64) return -1;
    }
    auto score=second?loss<true>:loss<false>;
    std::mt19937 rng(seed);
    std::vector<double> temp(steps);
    for (int j=0;j<steps;++j) temp[j]=(n*.8+.5)*std::exp(-5.2*j/steps);
    int accepted=0;
    for (int h=0;h<runs;++h) {
        std::array<int,64> group;
        for (int j=0;j<64;++j) group[j]=j;
        std::shuffle(group.begin(),group.end(),rng);
        U tile=0;
        for (int j=0;j<17;++j) tile|=U(1)<<group[j];
        int current=score(tile,n,x,target);
        U best=tile;
        int low=current;
        for (int k=1;k<steps;++k) {
            int a=rng()%17,b=17+rng()%47;
            U trial=tile^(U(1)<<group[a])^(U(1)<<group[b]);
            int d=score(trial,n,x,target);
            if (d<=current || std::exp((current-d)/temp[k])>(rng()+.5)/4294967296.) {
                ++accepted;
                tile=trial;
                current=d;
                std::swap(group[a],group[b]);
                if (current<low) { best=tile; low=current; }
            }
        }
        *results++=low;
        for (int j=0;j<64;++j) if ((best>>j)&1) *results++=j;
    }
    return accepted;
}
