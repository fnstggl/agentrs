// Group reassignment by low-temperature swaps and independent library draws.
#include <array>
#include <random>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>

namespace {
using P=std::array<uint8_t,24>;
struct Draw {
    std::mt19937 t;
    explicit Draw(int seed):t(seed){}
    int operator()(int n){return (uint64_t(t())*n)>>32;}
    double u(){return (t()+.5)/4294967296.;}
};

struct Order { uint8_t i[8],h[8]; int y; };

template<bool Extend> inline int forecast(const Order&o,const P&p,int gap){
    int last[4]={-8,-8,-8,-8};
    int now=0,amount=0;
    for(int j=0;j<8;++j){
        int g=p[o.i[j]];
        now+=o.h[j];
        bool charge=now-last[g]>gap;
        if(charge||Extend)last[g]=now;
        amount+=charge;
    }
    return amount;
}

template<bool Extend> int cost(int n,const Order*orders,const P&p,int gap,bool soft){
    int err=0;
    for(int i=0;i<n;++i){
        int d=std::abs(forecast<Extend>(orders[i],p,gap)-orders[i].y);
        err+=(d>0)*(soft?3:4)+(soft?std::min(d,4):0);
    }
    return err;
}

template<bool Extend> void sample(int n,const Order*orders,int gap,int size,int chains,
             int steps,int kind,Draw&r,uint8_t*out,int*errors,uint64_t*bill){
    for(int m=0;m<chains;++m){
        P init{};
        for(int j=0;j<24;++j)init[j]=j/size;
        // Only the first 4*size routes are available on a smaller practice device.
        auto reset=[&](P&p){
            p=init;
            for(int j=4*size-1;j>0;--j)std::swap(p[j],p[r(j+1)]);
        };
        P p;
        reset(p);
        P best=p;
        bool soft=kind!=2&&(m%2);
        int low=cost<Extend>(n,orders,p,gap,soft);
        int here=low;
        ++bill[0];
        for(int t=1;t<steps;++t){
            P q=p;
            if(kind==2)reset(q);
            else {
                int k=r(100);
                int edits=1+(k<18)+(k<4)*2;
                for(int j=0;j<edits;++j){
                    int a=r(4*size),b;
                    do{b=r(4*size);++bill[1];}while(q[a]==q[b]);
                    std::swap(q[a],q[b]);
                    ++bill[2];
                }
            }
            int next=cost<Extend>(n,orders,q,gap,soft);
            ++bill[0];
            if(next<low){low=next;best=q;++bill[3];}
            if(kind==2)continue;
            double start=kind==1?6.4:4.4;
            double temperature=start*std::exp(-3.4*t/steps);
            if(next<=here||r.u()<std::exp((here-next)/temperature)){
                p=q;here=next;++bill[4];
            }
        }
        errors[m]=cost<Extend>(n,orders,best,gap,false)/4;
        std::copy(best.begin(),best.end(),out+24*m);
    }
}
}

extern "C" void exchange(int n,int gap,int size,int chains,int steps,int kind,int seed,
                         const uint8_t*x,const uint8_t*y,uint8_t*out,int*errors,uint64_t*bill){
    Order orders[32]={};
    for(int i=0;i<n;++i){
        orders[i].y=y[i];
        for(int j=0;j<8;++j){
            orders[i].i[j]=x[8*i+j]/4;
            orders[i].h[j]=1+x[8*i+j]%4;
        }
    }
    Draw r(seed);
    sample<false>(n,orders,gap,size,chains,steps,kind,r,out,errors,bill);
    sample<true>(n,orders,gap,size,chains,steps,kind,r,out+24*chains,errors+chains,bill);
}

// Evaluate public model proposals on independent simulated journeys.
extern "C" void evaluate(int count,int n,int len,int gap,const uint8_t*models,
                         const uint8_t*words,uint8_t*out){
    for(int a=0;a<count;++a){
        const uint8_t*s=models+26*a;
        for(int i=0;i<n;++i){
            int amount=0,now=0,last[4]={-8,-8,-8,-8};
            for(int j=0;j<len;++j){
                int v=words[i*len+j],r=v/4;
                if(s[0]<2){
                    amount+=s[0]==0||s[1]!=r;
                    continue;
                }
                int g=s[2+r];
                now+=v%4+1;
                bool charge=now-last[g]>gap;
                if(charge||s[0]==3)last[g]=now;
                amount+=charge;
            }
            out[a*n+i]=amount;
        }
    }
}
