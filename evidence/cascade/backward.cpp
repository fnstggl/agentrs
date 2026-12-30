// Exhaustive backward search under two public cascade inventories.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>

namespace {
using U = uint8_t;
using Mask = uint32_t;
constexpr int N = 192;
enum Meter { EXT, TEST, DROP, HIT, LIMIT, IMAGES, RTEST, RTABLE, DEAD, NODE, INCOMPAT, PARTIAL };
struct Span { U low,high; };
struct Worker {
    int n;
    int64_t *log;
    int64_t max_steps;
    int max_paths;
    U *out;
    U path[8],order[N],source[N],goal[N];
    // threshold[e][i][v] is the first state mapping to at least v, or 25.
    U threshold[64][N][26];
    Mask transitions[8][N][25];
    Mask reach[240][N];
    Span spans[9][N];

    static int update(int op,int side,int value) {
        int z = (op&1)? -side:side;
        if (op<2) return std::clamp(value+z,-12,12);
        int p = value*(8+z);
        int whole = std::abs(p)/8, rem = std::abs(p)%8;
        if (rem>4 || (rem==4 && (whole&1))) ++whole;
        whole = std::min(whole,12);
        return p<0? -whole:whole;
    }
    void init(const int8_t *samples) {
        for(int j=0;j<n;++j) {
            const int8_t* row = samples+j*18;
            order[j]=j; source[j]=row[0]; goal[j]=row[1];
            spans[8][j]={goal[j],U(goal[j]+1)};
            for(int token=0;token<64;++token) {
                int role=token/4, mode=role%4, op=token%4;
                int side=row[2+role];
                int lower=0;
                for(int v=0;v<25;++v) {
                    int y=update(op,side,v-12)+12;
                    transitions[mode*2+op/2][j][v] |= Mask(1)<<y;
                    while(lower<=y) threshold[token][j][lower++]=v;
                }
                while(lower<26) threshold[token][j][lower++]=25;
            }
        }
        log[IMAGES]=64*n*25;
    }
    // m0 + 4*m1 + 12*m_lag + 48*g; each count indexes a smaller prefix.
    void reachable(int lag) {
        std::memset(reach,0,sizeof(reach));
        for(int j=0;j<n;++j) reach[0][j]=Mask(1)<<source[j];
        for(int g=0;g<=4;++g) for(int c=0;c<=3;++c)
        for(int b=0;b<=2;++b) for(int a=0;a<=3;++a) {
            int d=a+b+c;
            if (!d || d<g || d-g>4) continue;
            int id=a+4*b+12*c+48*g;
            for(int m=0;m<3;++m) {
                if (!(m==0?a:m==1?b:c)) continue;
                for(int gain=0;gain<2;++gain) {
                    if (!(gain?g:d-g)) continue;
                    int before=id-(m==0?1:m==1?4:12)-gain*48;
                    int bucket=(m==2?lag:m)*2+gain;
                    for(int j=0;j<n;++j) {
                        Mask v=reach[before][j];
                        log[RTEST]+=__builtin_popcount(v);
                        while(v) {
                            reach[id][j] |= transitions[bucket][j][__builtin_ctz(v)];
                            v &= v-1;
                        }
                    }
                    log[RTABLE]+=n;
                }
            }
        }
    }
    bool branch(int d,int id,int lag) {
        ++log[NODE];
        if (!d) {
            if (log[HIT]>=max_paths) { log[LIMIT]=2; return false; }
            std::memcpy(out+8*log[HIT],path,8);
            ++log[HIT];
            return true;
        }
        int g=id/48;
        int available[4]={id%4,(id%12)/4,0,0};
        available[lag]=(id%48)/12;
        for(int token=0;token<64;++token) {
            int m=(token/4)%4, gain=(token/2)%2;
            if (!available[m] || !(gain?g:d-g)) continue;
            if(log[TEST]+log[EXT]>=max_steps) { log[LIMIT]=1; return false; }
            int before=id-(m==0?1:m==1?4:12)-gain*48;
            ++log[EXT];
            path[d-1]=token;
            int t=0;
            for(;t<n;++t) {
                if(log[TEST]+log[EXT]>=max_steps) {
                    log[PARTIAL]=1; log[LIMIT]=1; return false;
                }
                ++log[TEST];
                int j=order[t];
                auto *map=threshold[token][j];
                Span z=spans[d][j];
                Mask possible=reach[before][j]&((Mask(1)<<map[z.high])-(Mask(1)<<map[z.low]));
                if (!possible) {
                    std::swap(order[0],order[t]);
                    ++log[DROP];
                    break;
                }
                spans[d-1][j]={U(__builtin_ctz(possible)),U(32-__builtin_clz(possible))};
            }
            if(t==n && !branch(d-1,before,lag)) return false;
        }
        return true;
    }
    void run() {
        for(int lag=2;lag<=3;++lag) {
            reachable(lag);
            bool ok=true;
            for(int i=0;i<n;++i) {
                if(!(reach[239][i]&(Mask(1)<<goal[i]))) {
                    ok=false; ++log[DEAD]; break;
                }
            }
            if(ok && !branch(8,239,lag)) return;
        }
    }
};
}

extern "C" int recover(int n,const int8_t *samples,U *out,int paths,int64_t *log,int64_t steps) {
    if (n<1 || n>N || paths<1 || steps<1) return 1;
    for (int j=0;j<n;++j) {
        auto x=samples+18*j;
        if (x[0]<0 || x[0]>24 || x[1]<0 || x[1]>24) return 2;
        for (int k=2;k<18;++k) if(x[k]<-8 || x[k]>8) return 3;
    }
    auto s=std::make_unique<Worker>();
    s->n=n; s->log=log; s->out=out; s->max_paths=paths; s->max_steps=steps;
    s->init(samples);
    s->run();
    return 0;
}
