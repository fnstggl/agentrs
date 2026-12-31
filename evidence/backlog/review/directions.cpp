// Exhaust all outcome trajectories under one 12-poll same-type order.
// Each trajectory likelihood has denominator 20^12.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
using U=uint64_t;
using Vec=std::array<U,4>;
struct Risk { U exact=0,absolute=0; };

template<bool undo>
void branch(int bits,int t,int a,int b,int c,Vec w,Risk& total) {
    if (t==12) {
        const auto [u,v,x,y]=w;
        total.exact+=std::max({u,v,x,y});
        total.absolute+=std::min({v+3*x+4*y,u+2*x+3*y,3*u+2*v+y,4*u+3*v+x});
        return;
    }
    int d=(bits&(1<<(11-t)))?-1:1;
    int r=d*(2*a+b+c);
    const auto [u,v,x,y]=w;
    Vec yes={u*(10-2*r),v*(10-r),x*(10+r),y*(10+2*r)};
    Vec no={u*(10+2*r),v*(10+r),x*(10-r),y*(10-2*r)};
    branch<undo>(bits,t+1,d,a,b,yes,total);
    branch<undo>(bits,t+1,undo?b:a,undo?c:b,undo?0:c,no,total);
}

int main() {
    for(int bits=0;bits<2048;bits++) {
        Risk h,u;
        branch<false>(bits,0,0,0,0,{1,1,1,1},h);
        branch<true>(bits,0,0,0,0,{1,1,1,1},u);
        std::cout<<bits<<' '<<h.exact<<' '<<h.absolute<<' '<<u.exact<<' '<<u.absolute<<'\n';
    }
}
