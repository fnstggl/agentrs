// Independent reference kernels. No stochastic nonlinear moves.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace {
using U=std::uint64_t;
using Byte=std::uint8_t;
constexpr int levels[3][4]={{4,4,4,4},{4,6,4,2},{1,3,5,7}};
constexpr int states=362880;
using Counts=std::array<U,6>;
struct Rankings {
    // Pack eight ordinary-row hit counts in each word. A count never exceeds 9.
    Counts add[9][9]{};
    double scale[46][10];
    std::vector<double> terms;
    Rankings(const Byte *x,const std::int8_t *status): terms() {
        terms.reserve(states);
        for(int i=0;i<46;++i) {
            for(int j=0;j<9;++j) for(int a=0;a<9;++a) if(x[36*i+9+a]==x[36*i+27+j])
                add[j][a][i/8]|=(U(1)<<(8*(i%8)));
            for(int hits=0;hits<=9;++hits) {
                double link=std::pow(14.,hits)*double(1<<(9-hits))/1953125;
                scale[i][hits]=status[i]==1 ? link : status[i]==0 ? 1.0 : (1.+link)/2;
            }
        }
    }
    void visit(int depth,int unused,const Counts &parent) {
        if(!unused) {
            double z=1;
            for(int i=0;i<46;++i) z*=scale[i][(parent[i/8]>>(8*(i%8)))&255];
            terms.push_back(z);
            return;
        }
        for(int t=unused;t;t&=t-1) {
            int index=__builtin_ctz(unsigned(t));
            Counts next;
            for(int k=0;k<6;++k) next[k]=parent[k]+add[depth][index][k];
            visit(depth+1,unused^(1<<index),next);
        }
    }
};
}

extern "C" void review_direct(const Byte *x,const std::int8_t *status,double *logs,int *draw) {
    Rankings all(x,status);
    all.visit(0,511,Counts{});
    long double sum=0;
    for(double m:all.terms) sum+=m;
    double base=-414*std::log(4.);
    logs[0]=base+std::log(all.terms[0]);
    logs[1]=base+std::log(sum/states);
    std::mt19937_64 rng(9390621);
    long double offset=((rng()>>12)+.5L)/4503599627370496.L;
    int rank=0;
    long double prefix=all.terms[0];
    for(int i=0;i<256;++i) {
        long double p=(offset+i)*sum/256;
        while(rank+1<states && prefix<p) prefix+=all.terms[++rank];
        draw[i]=rank;
    }
}

// On the common denominator 80^9, linked and unrelated have integer
// numerators product(2c + 48 hit) and product(5c), both below 2^54.
extern "C" void review_mix(int n,int m,const Byte *x,const Byte *spec,const double *mass,
                           int pool,double *p,Byte *decision) {
    for(int i=0;i<n;++i,x+=36) {
        long double z=0,r=0;
        for(int k=0;k<m;++k) {
            const Byte *item=spec+19*k;
            int law=item[0];
            U linked=1,base=1;
            for(int j=0;j<9;++j) {
                int a=x[9+item[1+j]],b=x[27+j],c=levels[law][b];
                if(law==1) a=std::abs(a-x[18+item[10+j]]);
                if(law==2) a=std::max(a,int(x[item[10+j]]));
                linked*=2*c+48*(a==b);
                base*=5*c;
            }
            decision[n*k+i]=(linked>=base);
            if(pool) z+=mass[k]*static_cast<long double>(linked)/(linked+base);
            else {
                z+=static_cast<long double>(mass[k])*linked;
                r+=static_cast<long double>(mass[k])*base;
            }
        }
        p[i]=double(pool ? z : z/(z+r));
    }
}
