// Score median trees by simultaneous threshold comparisons on <=128 readings.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>

namespace {
using Mask=unsigned __int128;
using Order=std::array<int,32>;
struct Signs { Mask x[4]; };
inline Mask three(Mask a,Mask b,Mask c) {
    return (a&b)|((a|b)&c);
}
inline Mask five(Mask a,Mask b,Mask c,Mask d,Mask e) {
    return (a&b&c)|(three(a,b,c)&(d|e))|((a|b|c)&d&e);
}
template<int W> inline Mask group(const Signs *r,const int*p,int i) {
    if constexpr(W==3)return three(r[p[0]].x[i],r[p[1]].x[i],r[p[2]].x[i]);
    return five(r[p[0]].x[i],r[p[1]].x[i],r[p[2]].x[i],r[p[3]].x[i],r[p[4]].x[i]);
}
template<int W> inline Mask vote(const Signs*r,const int*p,int i) {
    auto a=group<W>(r,p,i),b=group<W>(r,p+W,i),c=group<W>(r,p+2*W,i);
    if constexpr(W==5)return three(a,b,c);
    return five(a,b,c,group<W>(r,p+9,i),group<W>(r,p+12,i));
}
inline int counts(Mask a) {
    return __builtin_popcountll(a)+__builtin_popcountll(a>>64);
}
template<int W> inline int loss(const Signs*r,const Order&p) {
    int best=129;
    for(int i=0;i<4;i+=2){
        int u=counts(vote<W>(r,p.data(),i)|vote<W>(r,p.data(),i+1));
        best=std::min(u,best);
    }
    return best;
}

struct Draw {
    std::mt19937 t;
    explicit Draw(int seed):t(seed){}
    int operator()(int n){return (uint64_t(t())*n)>>32;}
    double u(){return (t()+.5)/4294967296.;}
    void shuffle(Order &p,int n) {
        for(int i=n-1;i>0;--i)std::swap(p[i],p[(*this)(i+1)]);
    }
};

template<int W>
void sample(const Signs*r,const double*prior,int chains,int count,int method,
            Draw&draw,int*out,int*errors,uint64_t*bill){
    double warm=method==1?3.9:2.6;
    for(int m=0;m<chains;++m){
        Order p;
        std::iota(p.begin(),p.end(),0);
        if(method==2||m%3==0)draw.shuffle(p,32);
        else {
            double value[32];
            for(int i=0;i<32;++i)value[i]=prior[i]-(m%3==1?.4:2.5)*std::log(-std::log(draw.u()));
            std::sort(p.begin(),p.end(),[&](int i,int j){return value[i]>value[j];});
            draw.shuffle(p,15);
        }
        Order best=p;
        int low=loss<W>(r,p),here=low;
        ++bill[0];
        for(int j=1;j<count;++j){
            Order q=p;
            int u=draw(100);
            if(method==2)draw.shuffle(q,32);
            else if(u<4){draw.shuffle(q,15);++bill[1];}
            else{
                for(int k=0;k<1+(u>=87);++k){
                    int a=draw(15),b;
                    if(draw(100)<(method==1?55:42)){b=15+draw(17);++bill[2];}
                    else {
                        int g=draw(15/W-1);
                        b=W*(g+(g>=a/W))+draw(W);
                        ++bill[3];
                    }
                    std::swap(q[a],q[b]);
                }
            }
            int l=loss<W>(r,q);
            ++bill[0];
            if(l<low){best=q;low=l;++bill[4];}
            if(method==2)continue;
            double temperature=warm*std::exp(-3.*j/count);
            if(l<=here||draw.u()<std::exp((here-l)/temperature)){
                p=q;here=l;++bill[5];
            }
        }
        errors[m]=low;
        out[m*16]=W;
        std::copy_n(best.data(),15,out+16*m+1);
    }
}
}

extern "C" void grouped(int n,int chains,int count,int method,int seed,
                        const uint8_t *x,const uint8_t *y,const double*prior,
                        int*out,int*errors,uint64_t*bill) {
    Signs r[32]={};
    for(int i=0;i<n;++i){
        for(int j=0;j<32;++j)for(int d=0;d<=1;++d){
            int a=x[i*32+j],b=d?7-y[i]:y[i];
            if(a!=b)r[j].x[2*d+(a>b)]|=Mask(1)<<i;
        }
    }
    Draw draw(seed);
    sample<5>(r,prior,chains,count,method,draw,out,errors,bill);
    sample<3>(r,prior,chains,count,method,draw,out+16*chains,errors+chains,bill);
}
