// Conventional empirical-risk search. No generator constants or ordering labels.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <utility>

using Bits=uint64_t;
using Decode=std::array<int,30>;
struct Random {
    Bits state;
    uint32_t next() {
        state^=state<<13;
        state^=state>>7;
        state^=state<<17;
        return uint32_t(state>>32);
    }
    int pick(int n) { return (uint64_t(next())*n)>>32; }
    void permute(Decode& p) {
        for(int i=29;i>0;i--) std::swap(p[i],p[pick(i+1)]);
    }
};

struct Examples {
    Bits col[60][4]{}, truth[4]{};
    void add(int i,int v,int y) {
        Bits b=Bits(1)<<(i%64);
        if(y) truth[i/64]|=b;
        while(v) {
            int j=__builtin_ctz(v);
            col[j][i/64]|=b;
            if(i%8!=7) col[j+30][i/64]|=b<<1;
            v&=v-1;
        }
    }
    int loss(int mode, const Decode& p, int words) const {
        int miss=0;
        for(int b=0;b<words;b++) {
            auto bit=[&](int j,int offset=0){ return col[p[j]+offset][b]; };
            int delay=mode==2 ? 30 : 0;
            Bits x=bit(0,delay)|bit(5,delay);
            Bits y=bit(2,delay)|bit(1,delay);
            Bits z=bit(4,delay)|bit(3,delay);
            for(int a=6;a<30;a+=6) {
                int lag=a==6?delay:0;
                Bits u=(x&bit(a,lag))|(z&bit(a+5,lag));
                Bits v=(y&bit(a+2,lag))|(x&bit(a+1,lag));
                z=(z&bit(a+4,lag))|(y&bit(a+3,lag));
                x=u; y=v;
            }
            miss+=__builtin_popcountll((x|y|z)^truth[b]);
        }
        return miss;
    }
};

extern "C" void search(const int* x,const int* y,int n,int first,int last,
                        int trials,int method,int seed,int* result,int* work) {
    Examples data;
    for(int i=0;i<n*8;i++) data.add(i,x[i],y[i]^y[0]);
    Random rnd{uint64_t(seed)*0x94d049bb133111ebULL};
    Decode p{},answer{};
    std::iota(p.begin(),p.end(),0);
    int minimum=999,best=0,changes=0,kept=0;
    int words=(n+7)/8;
    constexpr int period=8192;
    // Cooling table is independent of the transcript.
    double prob[64][257]{};
    if(method==2) for(int t=0;t<64;t++) {
        double temp=std::sqrt(n/16.)*2.4*std::pow(.043,t/63.);
        for(int d=1;d<=256;d++) prob[t][d]=std::exp(-d/temp)*4294967296.;
    }
    int mode=first,loss=0;
    for(int i=0;i<trials;i++) {
        int t=i%period;
        int a=0,b=0;
        if(method!=2 || t==0) {
            if(method==0) {
                mode=1+(i%2);
                if(mode==1) rnd.permute(p);
            } else {
                mode=first+((method==2?i/period:i)%(last-first+1));
                rnd.permute(p);
            }
        } else {
            a=rnd.pick(30);
            b=rnd.pick(29);
            if(b>=a) b++;
            std::swap(p[a],p[b]);
        }
        int v=data.loss(mode,p,words);
        if(v<minimum) {
            changes++;
            minimum=v;
            answer=p;
            best=mode;
        }
        if(method!=2 || !t || v<=loss || rnd.next()<prob[t/128][v-loss]) {
            kept++;
            loss=v;
        } else {
            std::swap(p[a],p[b]);
        }
    }
    result[0]=best;
    std::copy(answer.begin(),answer.end(),result+1);
    work[0]=minimum;
    work[1]=trials;
    work[2]=changes;
    work[3]=kept;
}
