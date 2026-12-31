// Independent permutations and paid-loss annealing. No hidden inputs.
#include <algorithm>
#include <array>
#include <numeric>
#include <random>
#include <cmath>
#include <cstdint>
namespace {
using Map=std::array<int,48>;
struct Position {
    int next[49][49];
    Position(){
        for(int i=0;i<49;i++)for(int j=0;j<49;j++)
            next[i][j]=7*((i/7+j/7)%7)+(i+j)%7;
    }
};
template<bool toggle>
int loss(int n,const int *x,const int *y,const Map &p){
    static Position jumps;
    int missed=0;
    for(int t=0;t<n;t++){
        std::uint64_t plane=1;
        int cursor=0;
        for(int step=0;step<32;step++){
            cursor=jumps.next[cursor][p[*x++]];
            std::uint64_t bit=std::uint64_t{1}<<cursor;
            missed+=int((plane&bit)!=0)^*y++;
            if(toggle)plane^=bit;
            else plane|=bit;
        }
    }
    return std::min(missed,8+32*n-missed);
}
struct Random {
    std::mt19937 rng;
    int pick(int n){return rng()%n;}
    Map fresh(){
        Map p;
        std::iota(p.begin(),p.end(),1);
        for(int i=47;i>0;i--)std::swap(p[i],p[pick(i+1)]);
        return p;
    }
};
}
extern "C" void run(int n,const int *x,const int *y,int seed,int method,int starts,int iters,int *z){
    for(int m=2;m<=3;m++){
        Random r{std::mt19937(seed+97*m)};
        for(int i=0;i<starts;i++){
            Map current=r.fresh(),best=current;
            int old=32*n+9,low=old,accepted=0;
            for(int t=0;t<iters;t++){
                Map v=current;
                if(t>0){
                    if(method<=0)v=r.fresh();
                    else {
                        int a=r.pick(48),b=(a+1+r.pick(47))%48;
                        std::swap(v[a],v[b]);
                        if(method==2&&r.pick(4)==0)std::swap(v[b],v[r.pick(48)]);
                    }
                }
                int e=m==2?loss<false>(n,x,y,v):loss<true>(n,x,y,v);
                if(e<low){
                    best=v;
                    low=e;
                }
                if(method>0&&(e<=old||std::exp((old-e)/(4.*std::sqrt(n/14.)*
                           std::exp(-4.*t/iters)))>(r.rng()+.5)/4294967296.)){
                    old=e;
                    current=v;
                    ++accepted;
                }
            }
            *z++=m;
            for(int k:best)*z++=k;
            *z++=low;
            *z++=accepted;
        }
    }
}
