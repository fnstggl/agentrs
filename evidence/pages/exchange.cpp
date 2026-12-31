// Group reassignment by low-temperature swaps and independent library draws.
#include <array>
#include <random>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>

namespace {
using P=std::array<uint8_t,28>;
struct Draw {
    std::mt19937 t;
    explicit Draw(int seed):t(seed){}
    int operator()(int n){return (uint64_t(t())*n)>>32;}
    double u(){return (t()+.5)/4294967296.;}
};

struct Order { uint8_t i[6],h[6]; int y; };

template<bool Header> inline int forecast(const Order&o,const P&p,int gap){
    int at=p[o.i[0]],used=o.h[0],word=0;
    for(int j=1;j<6;++j){
        int g=p[o.i[j]];
        int z=used+o.h[j]+gap*(at!=g);
        bool wrap=z>12;
        word+=int(wrap)<<j;
        used=wrap?o.h[j]:z;
        if(!Header||wrap)at=g;
    }
    return word;
}
template<bool Header> int cost(int n,const Order*orders,const P&p,int gap){
    int err=0;
    for(int i=0;i<n;++i)
        err+=__builtin_popcount(forecast<Header>(orders[i],p,gap)^orders[i].y);
    return std::min(err,6*n-err);
}

template<bool Header> void sample(int n,const Order*orders,int gap,int size,int chains,
             int steps,int kind,Draw&r,uint8_t*out,int*errors,uint64_t*bill){
    for(int m=0;m<chains;++m){
        P init{};
        for(int j=0;j<28;++j)init[j]=j/size;
        // Only the first 4*size styles are available on a smaller practice device.
        auto reset=[&](P&p){
            p=init;
            for(int j=4*size-1;j>0;--j)std::swap(p[j],p[r(j+1)]);
        };
        P p;
        reset(p);
        P best=p;
        int low=cost<Header>(n,orders,p,gap);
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
            int next=cost<Header>(n,orders,q,gap);
            ++bill[0];
            if(next<low){low=next;best=q;++bill[3];}
            if(kind==2)continue;
            double start=kind==1?3.2:2.2;
            double temperature=start*std::exp(-3.4*t/steps);
            if(next<=here||r.u()<std::exp((here-next)/temperature)){
                p=q;here=next;++bill[4];
            }
        }
        errors[m]=low;
        std::copy(best.begin(),best.end(),out+28*m);
    }
}
}

extern "C" void exchange(int n,int gap,int size,int chains,int steps,int kind,int seed,
                         const uint8_t*x,const uint8_t*y,uint8_t*out,int*errors,uint64_t*bill){
    Order orders[32]={};
    for(int i=0;i<n;++i)for(int j=0;j<6;++j){
        orders[i].i[j]=x[6*i+j]/8;
        orders[i].h[j]=1+x[6*i+j]%8;
        orders[i].y+=int(y[6*i+j])<<j;
    }
    Draw r(seed);
    sample<false>(n,orders,gap,size,chains,steps,kind,r,out,errors,bill);
    sample<true>(n,orders,gap,size,chains,steps,kind,r,out+28*chains,errors+chains,bill);
}
