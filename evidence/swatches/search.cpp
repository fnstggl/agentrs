// Conventional permutation search. Missing a boundary can corrupt an entire run.
// Compare replaying the consequences to taking the observed boundaries as given.
#include <array>
#include <algorithm>
#include <random>
#include <numeric>
#include <cmath>
namespace {
using Map=std::array<int,64>;
struct Tape {
    int n;
    const int *x,*y;
    template<bool vote,bool force>
    int error(const Map &p)const{
        int loss=0;
        for(int i=0;i<32*n;i+=32){
            int center=p[x[i]],last=center;
            for(int j=i+1;j<i+32;j++){
                int v=p[x[j]];
                int hit=__builtin_popcount(v^center)<=2;
                loss+=hit^y[j];
                int majority=center^((center^last)&(center^v));
                int joined=vote?majority:center;
                center=(force?y[j]:hit)?joined:v;
                last=v;
            }
        }
        return loss;
    }
    int score(const Map &p,int m,int scheme)const{
        if(scheme==2)return m==3?error<true,true>(p):error<false,true>(p);
        if(scheme==3){
            int loss=0;
            for(int i=0;i<32*n;i+=32){
                int root=i;
                for(int j=i+1;j<i+32;j++){
                    if(m==2||j<=root+2)
                        loss+=(__builtin_popcount(p[x[root]]^p[x[j]])<=2)^y[j];
                    if(!y[j])root=j;
                }
            }
            return loss;
        }
        int e=m==3?error<true,false>(p):error<false,false>(p);
        return std::min(e,32*n-e);
    }
};
struct Random {
    std::mt19937 gen;
    int pick(int n){return gen()%n;}
    Map fresh(){
        Map p;
        std::iota(p.begin(),p.end(),0);
        for(int i=63;i>0;--i)std::swap(p[i],p[pick(i+1)]);
        return p;
    }
};
// Switch a coordinate with the appended parity. This preserves proximity,
// and need not preserve majority. Give every optimizer this whole orbit.
Map parity(Map p,int i){
    if(i<6)for(int &v:p)v=(v&~(1<<i))|(__builtin_parity(v)<<i);
    return p;
}
}
extern "C" void optimize(int n,const int *x,const int *y,int seed,int scheme,int starts,
                         int steps,int *out){
    Tape tape{n,x,y};
    for(int m=2;m<=3;m++){
        Random r{std::mt19937(seed+411*(scheme==-1?0:m))};
        for(int j=0;j<starts;++j){
            Map p=r.fresh(),reply=p;
            int best=n*32+1,old=best,count=0;
            for(int i=0;i<steps;++i){
                Map v=p;
                if(i>0){
                    if(scheme<=0)v=r.fresh();
                    else {
                        int a=r.pick(64),b=(1+a+r.pick(63))%64;
                        std::swap(v[a],v[b]);
                    }
                }
                int score=tape.score(v,m,scheme);
                if(score<best){
                    best=score;
                    reply=v;
                }
                if(scheme<=0)continue;
                double t=2.9*std::sqrt(n/16.)*std::exp(-3.8*i/steps);
                if(score<=old||(r.gen()+.5)/4294967296.<std::exp((old-score)/t)){
                    ++count;
                    p=v;
                    old=score;
                }
            }
            for(int side=0;side<(m==2?1:7);side++){
                Map v=parity(reply,side==0?6:side-1);
                *out++=m;
                for(int q:v)*out++=q;
                *out++=tape.score(v,m,1);
                *out++=best;
                *out++=count;
                *out++=side;
            }
        }
    }
}
