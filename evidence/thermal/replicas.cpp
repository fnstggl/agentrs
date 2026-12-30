// Integer simulation and a bounded bank of graph candidates.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <set>
#include <vector>
#include <unordered_set>

namespace {
using Key = uint64_t;
struct RNG {
    Key state;
    uint32_t raw() {
        state ^= state>>12;
        state ^= state<<25;
        state ^= state>>27;
        return uint32_t((state*2685821657736338717ULL)>>32);
    }
    int pick(int n) {return int((uint64_t(raw())*n)>>32);}
    bool accept(double penalty) {
        return penalty<=0 || double(raw())+0.5 < 4294967296.0*std::exp(-penalty);
    }
};
int code(Key k,int i) {return int((k>>(8*i))&127);}
Key put(Key k,int i,int c) {return k^(Key(c^code(k,i))<<(8*i));}
bool allowed(int i,int x) {return (x&7)!=i && ((x>>3)&7)!=i && (x&7)!=((x>>3)&7);}
int other(RNG& rng,int i,int a=-1,int b=-1) {
    int x;
    do {x=rng.pick(8);} while(x==i || x==a || x==b);
    return x;
}
Key random_graph(RNG& rng,int lag) {
    Key x=0;
    int left=lag;
    for(int i=0;i<8;++i) {
        int p=other(rng,i),q=other(rng,i,p);
        int d=rng.pick(8-i)<left;
        x=put(x,i,p+8*q+64*d);
        left-=d;
    }
    return x;
}

Key source_edit(Key key,int i,int pos,int x) {
    return key^(Key(((code(key,i)>>pos)&7)^x)<<(8*i+pos));
}
Key mutate(Key key,RNG &rng,bool lag) {
    int i=rng.pick(8), a=code(key,i), op=rng.pick(100);
    if(lag && op>=88) {
        int j;
        do {j=rng.pick(8);} while(!((code(key,j)^a)&64));
        Key x=key^(64ULL<<(8*i))^(64ULL<<(8*j));
        return x;
    }
    if(op>=68 && op<88) {
        int j=other(rng,i),b=code(key,j);
        int s=rng.pick(2)*3,t=rng.pick(2)*3;
        int p=(a>>s)&7,q=(b>>t)&7;
        if(p!=q && allowed(i,a^((p^q)<<s)) && allowed(j,b^((p^q)<<t)))
            return source_edit(source_edit(key,i,s,q),j,t,p);
        return key;
    }
    if(op>=62 && op<68) return put(key,i,(a&64)+8*(a&7)+((a>>3)&7));
    if(op>=54 && op<62) {
        int p=other(rng,i),q=other(rng,i,p);
        return put(key,i,(a&64)+p+8*q);
    }
    return source_edit(key,i,rng.pick(2)*3,other(rng,i,a&7,(a>>3)&7));
}

struct Score {
    int sse,ones,twos,miss;
    double likelihood_cost() const {
        return ones*std::log(1.5)+twos*std::log(6.);
    }
};
template<int N> struct Lane;
#define WIDTH(N) template<> struct Lane<N> { \
    using V=short __attribute__((vector_size(N*2))); \
    using I=int __attribute__((vector_size(N*4))); };
WIDTH(8) WIDTH(16) WIDTH(32)
#undef WIDTH

template<int N> struct Meter {
    using V=typename Lane<N>::V;
    using I=typename Lane<N>::I;
    V input[8][8],goal[8];
    int w[8];
    void init(int count,const int16_t* x,const int16_t* y,const int16_t* weights) {
        for(int i=0;i<8;++i) w[i]=weights[i];
        for(int t=0;t<8;++t) {
            for(int i=0;i<8;++i) {
                V a{};
                for(int n=0;n<count;++n) a[n]=2*x[64*n+8*t+i];
                input[t][i]=a;
            }
            V v{};
            for(int n=0;n<count;++n) v[n]=y[8*n+t];
            goal[t]=v;
        }
    }
    __attribute__((noinline)) Score run(Key key,bool noisy) const {
        V series[10][8];
        for(int i=0;i<8;++i) {
            series[0][i]=series[1][i]=V{};
            series[2][i]=input[0][i];
        }
        I accum{};
        V n1{},n2{},bad{};
        int a[8],b[8];
        for(int i=0;i<8;++i) {
            auto edge=code(key,i);
            a[i]=(edge&7)-((edge>>6)*8);
            b[i]=(edge>>3)&7;
        }
        for(int t=0;t<8;++t) {
            const V* base=series[t+1];
            V z=goal[t];
            #pragma GCC unroll 8
            for(int i=0;i<8;++i) {
                V value=input[t][i];
                if(t) {
                    auto prev=series[t+1-(a[i]<0)][a[i]&7];
                    auto numerator=base[i]*short(3)+prev*short(2)+base[b[i]];
                    value+= (numerator+short(3)+((numerator>>3)&short(1)))>>3;
                    series[t+2][i]=value;
                }
                z-=short(w[i])*value;
            }
            V mag=(z^(z>>15))-(z>>15);
            I wide=__builtin_convertvector(z,I); accum+=wide*wide;
            n1-=mag==short(1);
            n2-=mag==short(2);
            bad-=noisy?(mag>short(2)):(mag>short(0));
        }
        Score s{};
        for(int j=0;j<N;++j) {
            s.sse+=accum[j]; s.ones+=n1[j]; s.twos+=n2[j]; s.miss+=bad[j];
        }
        return s;
    }
};

struct Fit {Key key;Score score;int family;};
struct Rank {
    bool operator()(const Fit& x,const Fit& y) const {
        auto a=x.score,b=y.score;
        if(!a.miss && !b.miss && x.family!=0 && y.family!=0) {
            auto u=a.likelihood_cost()+(x.family==2?std::log(56.):0.);
            auto v=b.likelihood_cost()+(y.family==2?std::log(56.):0.);
            if(u!=v) return u<v;
        }
        if(!a.miss != !b.miss) return !a.miss;
        if(!a.miss && x.family!=y.family && (x.family==0 || y.family==0)) return x.family==0;
        return a.sse!=b.sse?a.sse<b.sse:x.key<y.key;
    }
};
constexpr int K=32;
struct Archive {
    std::set<Fit,Rank> kept;
    std::unordered_set<Key> supported;
    int64_t hits=0,stores=0,replaced=0;
    bool lost=false;
    int cutoff=INT32_MAX;
    void add(Fit f) {
        if(!f.score.miss) {
            ++hits;
            if(!lost) {
                supported.insert(f.key);
                if(supported.size()>4096) lost=true;
            }
        }
        if(f.score.miss && f.score.sse>cutoff) return;
        if(!kept.emplace(f).second) return;
        ++stores;
        if(int(kept.size())>K) {
            ++replaced; kept.erase(std::prev(kept.end()));
        }
        if(kept.size()==K) {
            auto worst=kept.rbegin()->score;
            cutoff=worst.miss?worst.sse:-1;
        }
    }
};
enum Counter { SIM,INITIAL,MUTATE,ACCEPT,SWAP,TAKE,SELF,SUPPORT,HITS,STORES,OVERFLOW,
               DISTINCT,TRUNCATED,PROFILE,SWEEPS,FIXED,CROSS,CYCLES,MAXSTAT };

template<int N> struct Search {
    Meter<N> model;
    bool noisy;
    RNG rng;
    Archive records[3];
    int64_t* log;
    Fit evaluate(Key k,int family) {
        Fit f{k,model.run(k,noisy),family};
        ++log[family*MAXSTAT+SIM];
        records[family].add(f);
        return f;
    }
    void anneal(int family,int block,int steps) {
        auto* costs=log+family*MAXSTAT;
        const int m=12;
        double temp[m];
        Fit walker[m];
        for(int i=0;i<m;++i) temp[i]=std::max(1.2,0.1*N)*std::pow(1.60,i);
        ++costs[CYCLES];
        // A softened objective allows crossing zero-likelihood regions.
        int extra=block%2?(noisy?4:1):0;
        auto energy=[extra](const Fit& f){return f.score.sse+extra*f.score.miss;};
        {
            for(int i=0;i<m;++i) {
                Key k=random_graph(rng,family==1?0:3);
                walker[i]=evaluate(k,family);
                ++costs[INITIAL];
            }
            for(int s=0;s<steps;++s) {
                for(int i=0;i<m;++i) {
                    auto& w=walker[i];
                    Key proposal=mutate(w.key,rng,family==2);
                    ++costs[MUTATE];
                    if(proposal==w.key) {++costs[SELF];continue;}
                    auto f=evaluate(proposal,family);
                    if(rng.accept((energy(f)-energy(w))/temp[i])) {
                        ++costs[ACCEPT];
                        w=f;
                    }
                }
                if(s%8==7) {
                    for(int i=(s/8)%2;i<m-1;i+=2) {
                        ++costs[SWAP];
                        if(rng.accept((energy(walker[i+1])-energy(walker[i]))
                                      *(1/temp[i]-1/temp[i+1]))) {
                            ++costs[TAKE];
                            std::swap(walker[i],walker[i+1]);
                        }
                    }
                }
            }
        }
    }
    // Every placement of three delays on the better immediate graph,
    // and removal of delays on the best time-lagged graph.
    void transfer() {
        Key ordinary=records[1].kept.begin()->key;
        Key delayed=records[2].kept.begin()->key;
        evaluate(delayed&0x3f3f3f3f3f3f3f3fULL,1);
        ++log[MAXSTAT+CROSS];
        for(int i=0;i<8;++i) for(int j=0;j<i;++j) for(int k=0;k<j;++k) {
            auto key=ordinary|(64ULL<<(8*i))|(64ULL<<(8*j))|(64ULL<<(8*k));
            evaluate(key,2);
            ++log[2*MAXSTAT+CROSS];
        }
    }
    void profile(int family) {
        auto* costs=log+family*MAXSTAT;
        for(int iteration=0;iteration<3;++iteration) {
            Key center=records[family].kept.begin()->key;
            ++costs[SWEEPS];
            for(int i=0;i<8;++i) for(int a=0;a<128;++a) {
                if(!allowed(i,a) || a==code(center,i)) continue;
                int diff=(a>>6)-(code(center,i)>>6);
                Key partial=put(center,i,a);
                if(!diff) {evaluate(partial,family); ++costs[PROFILE];}
                for(int j=0;j<i;++j) {
                    int delay=(code(center,j)>>6)-diff;
                    if(delay<0 || delay>1) continue;
                    for(int b=delay*64;b<(delay+1)*64;++b) {
                        if(!allowed(j,b) || b==code(center,j)) continue;
                        evaluate(put(partial,j,b),family);
                        ++costs[PROFILE];
                    }
                }
            }
            if(center==records[family].kept.begin()->key) {
                costs[FIXED]=1;
                break;
            }
        }
    }
    int fit(int epochs,int steps,uint64_t* keys,int64_t* report) {
        Key old=0;
        for(int i=0;i<8;++i) old=put(old,i,9*i);
        evaluate(old,0);
        ++log[INITIAL];
        for(int block=0;block<epochs;++block) {
            anneal(1,block,steps);
            anneal(2,block,steps);
            transfer();
            if(block>=11 && (records[0].hits || records[1].hits || records[2].hits)) break;
        }
        profile(1);
        profile(2);
        std::set<Fit,Rank> results;
        for(int t=0;t<3;++t) {
            auto& archive=records[t];
            auto* h=log+t*MAXSTAT;
            for(const auto& entry:archive.kept) {
                results.insert(entry);
                h[SUPPORT]+=!entry.score.miss;
            }
            h[HITS]=archive.hits;
            h[STORES]=archive.stores;
            h[OVERFLOW]=archive.replaced;
            h[DISTINCT]=archive.supported.size();
            h[TRUNCATED]=archive.lost;
        }
        int n=0;
        for(const auto& f:results) {
            keys[n]=f.key;
            auto* z=report+5*n;
            z[0]=f.family; z[1]=f.score.sse; z[2]=f.score.ones;
            z[3]=f.score.twos; z[4]=f.score.miss;
            ++n;
        }
        return n;
    }
};
template<int N> int go(int n,const int16_t* x,const int16_t* y,const int16_t* w,
                        int noisy,int epochs,int steps,uint64_t* keys,int64_t* report,int64_t* log) {
    Search<N> solver;
    solver.noisy=noisy;
    solver.rng.state=0xd52d1ad432b6a901ULL;
    solver.model.init(n,x,y,w);
    solver.log=log;
    return solver.fit(epochs,steps,keys,report);
}
}
extern "C" int thermal_search(int n,const int16_t* x,const int16_t* y,const int16_t* w,
                                int noisy,int epochs,int steps,uint64_t* keys,int64_t* report,int64_t* log) {
    if(n<1 || n>32 || epochs<1 || steps<1) return -1;
    try {
        if(n<=8)return go<8>(n,x,y,w,noisy,epochs,steps,keys,report,log);
        if(n<=16)return go<16>(n,x,y,w,noisy,epochs,steps,keys,report,log);
        return go<32>(n,x,y,w,noisy,epochs,steps,keys,report,log);
    } catch (...) {return -2;}
}
