// Supply only affinity forecasts, public orders and observed magnitudes.
// The two sources of guidance can be independently removed.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>

namespace {
using Byte=uint8_t;
using P=std::array<Byte,24>;

template<bool Extend>
int observed(int n,const Byte* x,const Byte* y,const P& p){
    int ok=0;
    for(int i=0;i<n;++i){
        int stamp[4]={-4,-4,-4,-4};
        int spent=0,now=0;
        for(int j=0;j<8;++j){
            int word=x[8*i+j];
            now+=1+word%4;
            int g=p[word/4];
            bool charge=now-stamp[g]>3;
            if(Extend||charge)stamp[g]=now;
            spent+=charge;
        }
        ok+=spent==y[i];
    }
    return ok;
}

int gain(const int*value,const P&p){
    int score=0;
    for(int a=0;a<24;++a)for(int b=a+1;b<24;++b)
        if(p[a]==p[b])score+=value[24*a+b];
    return score;
}

int change(const int*value,const P&p,int a,int b){
    int delta=0;
    for(int i=0;i<24;++i){
        if(i==a||i==b)continue;
        delta+=((p[i]==p[b])-(p[i]==p[a]))*(value[24*a+i]-value[24*b+i]);
    }
    return delta;
}
}

extern "C" void guided(int n,int chains,int steps,int seed,int only,
        const Byte*x,const Byte*y,const int*value,Byte*out,int*score,uint64_t*bill){
    for(int k=0;k<chains*2;++k){
        std::mt19937 rng(seed+2909*k);
        auto sample=[&](int m){return (uint64_t(rng())*m)>>32;};
        auto rank=[&](const P&p,int links){
            int hits=only?0:(k<chains?observed<false>(n,x,y,p):observed<true>(n,x,y,p));
            return links+8192*hits;
        };
        P p;
        for(int j=0;j<24;++j)p[j]=j/6;
        for(int j=23;j>0;--j)std::swap(p[j],p[sample(j+1)]);
        P best=p;
        int links=gain(value,p);
        int current=rank(p,links),high=current;
        ++bill[0];
        for(int j=1;j<steps;++j){
            int a=sample(24),b=sample(23);
            b+=b>=a;
            double u=(rng()+.5)/4294967296.;
            ++bill[0];
            if(p[a]==p[b]){++bill[1];continue;}
            int next=links+change(value,p,a,b);
            std::swap(p[a],p[b]);
            int candidate=rank(p,next);
            if(candidate>high){
                best=p;
                high=candidate;
                ++bill[2];
            }
            double temp=8192.*(k%2?1.6:1.05)*std::exp(-3.6*j/steps);
            if(candidate>=current||u<std::exp((candidate-current)/temp)){
                current=candidate;
                links=next;
                ++bill[3];
            }else std::swap(p[a],p[b]);
        }
        std::copy(best.begin(),best.end(),out+24*k);
        score[k]=high;
    }
}
