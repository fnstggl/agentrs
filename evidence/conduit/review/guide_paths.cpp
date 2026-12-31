// Independent bit-sliced permutation audit. Reconstruct every chain from its seed.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <numeric>
using V=std::uint64_t __attribute__((vector_size(32)));
using P=std::array<int,30>;

struct Panel {
    V x[60]{};
    V v{};
    Panel(const int* word, const int* reply,int n){
        for(int r=0;r<n;r++)for(int j=0;j<8;j++){
            int u=8*r+j;
            auto mask=std::uint64_t(1)<<(u%64);
            if(reply[u]!=reply[0])v[u/64]|=mask;
            for(int k=0;k<30;k++){
                if((word[u]>>k)&1)x[k][u/64]|=mask;
                if(j&&((word[u-1]>>k)&1))x[k+30][u/64]|=mask;
            }
        }
    }
    int errors(const P& wire) const {
        V lanes[3]={~V{},~V{},~V{}};
        for(int j=0;j<30;j+=6){
            V next[3]{};
            for(int i=0;i<3;i++){
                next[i]|=lanes[i]&x[wire[j+2*i]];
                next[(i+1)%3]|=lanes[i]&x[wire[j+2*i+1]];
            }
            std::copy(next,next+3,lanes);
        }
        V diff=(lanes[0]|lanes[1]|lanes[2])^v;
        return __builtin_popcountll(diff[0])+__builtin_popcountll(diff[1])+
               __builtin_popcountll(diff[2])+__builtin_popcountll(diff[3]);
    }
};

static double utility(const P& wire,const double *first,const double* pair){
    double sum=0;
    for(int j:wire)sum+=first[j];
    for(int out=6;out<30;out+=2){
        int a=out-6;
        int b=out-(out%6?7:1);
        const double *x=pair+60*wire[a],*y=pair+60*wire[b];
        int i=wire[out],j=wire[out+1];
        sum+=0.5*(x[i]+x[j]+y[i]+y[j]);
    }
    return sum;
}

extern "C" void guide_paths(const int* x,const int* y,const double* first,const double* pair,
        int n,int mode,int broad,int *out,double *utility_out,int* earliest){
    Panel measures(x,y,n);
    std::uint64_t state=0x94d049bb133111ebULL*std::uint64_t(broad?681149:71469);
    auto word=[&](){
        state^=state<<13;state^=state>>7;state^=state<<17;
        return state>>32;
    };
    auto draw=[&](int radix){return int(word()*radix>>32);};
    const int starts=broad?128:64,period=(1<<19)/starts;
    int minimum=257;
    for(int run=0;run<starts;run++){
        P selected{},current{};
        std::iota(current.begin(),current.end(),0);
        for(int k=30;k>1;--k)std::swap(current[k-1],current[draw(k)]);
        if(mode==2)for(int i=0;i<12;i++)current[i]+=30;
        double temp=(1.6+.4*(run%5))*std::sqrt(n/16.);
        double cool=std::pow(.05/temp,1./period);
        int mismatches=0,best=257,moves=0,improved=0,rejected_records=0;
        double prev=0,high=0,coef=(run%8?.24:0.);
        for(int t=0;t<period;t++){
            P candidate=current;
            if(t){
                int a=draw(30),b=draw(29);b+=b>=a;
                std::swap(candidate[a],candidate[b]);
                if(mode==2&&((a<12)!=(b<12))){
                    candidate[a]+=a<12?30:-30;
                    candidate[b]+=b<12?30:-30;
                }
            }
            int error=measures.errors(candidate);
            double reward=utility(candidate,first,pair);
            if(error<minimum){
                minimum=error;
                for(int i=0;i<30;i++)earliest[i]=candidate[i]%30;
            }
            bool record=error<best||(error==best&&reward>high);
            if(record){best=error;high=reward;selected=candidate;improved+=t>0;}
            double increase=(error-mismatches)-coef*(reward-prev);
            bool take=t==0||increase<=0||word()<std::exp(-increase/temp)*0x1p32;
            if(t)temp*=cool;
            if(take){
                moves+=t>0;
                current=candidate;prev=reward;mismatches=error;
            }else if(record)rejected_records++;
        }
        for(int i:selected)*out++=i%30;
        *out++=best;
        *out++=improved;
        *out++=moves;
        *out++=rejected_records;
        *utility_out++=high;
    }
}
