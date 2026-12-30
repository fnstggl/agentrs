#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <vector>
#ifdef __BMI2__
#include <immintrin.h>
#endif

namespace {
using U = uint32_t;
using V = uint64_t;
constexpr int H=16, MAXQ=32;
struct Pair { int a,b; };
struct Node {
    int mask;
    std::vector<Pair> options;
    std::vector<int> next;
};
int cover(int a) { return ((7<<a)>>1)&4095; }
bool linked(Pair x,Pair y) { return std::abs(x.a-y.a)<=1 && std::abs(x.b-y.b)<=1; }

std::vector<Node> graph() {
    // Subset construction on center pairs whose coverage labels coincide.
    std::vector<Node> states(1);
    std::map<std::vector<int>,int> codes;
    for(size_t k=0;k<states.size();++k) {
        std::map<int,std::vector<int>> choices;
        for(int a=0;a<12;++a) for(int b=a;b<12;++b) {
            bool ok=k==0;
            for(auto p:states[k].options) ok|=linked(p,{a,b});
            if(ok) choices[cover(a)|cover(b)].push_back(12*a+b);
        }
        for(const auto &entry:choices) {
            auto [it,added]=codes.emplace(entry.second,int(states.size()));
            if(added) {
                Node z;
                z.mask=entry.first;
                for(int v:entry.second) z.options.push_back({v/12,v%12});
                states.push_back(z);
            }
            states[k].next.push_back(it->second);
        }
    }
    return states;
}
const auto states=graph();
const int N=states.size();
inline int bits(U x){return __builtin_popcount(x);}
inline U extract(U x,U mask) {
#ifdef __BMI2__
    return _pext_u32(x,mask);
#else
    U v=0,i=1;
    while(mask) {
        if(x&(mask&-mask)) v|=i;
        i<<=1; mask&=mask-1;
    }
    return v;
#endif
}
struct Group {
    std::vector<int> q,stride;
    std::vector<V> possible;
    std::vector<int> shift;
    int length=1,words=0,target=0;
};
struct Cut {
    U hit=0,known=0,forced=0;
    V odd=0;
    int signal=0;
};
struct Track {
    std::array<U,MAXQ> hit{};
    std::array<int,MAXQ> residual{};
    std::array<int,24> goal{};
};

struct Solver {
    int nq,mode,cap,limit;
    int linear_cells=0;
    int trials=0,accepted=0,found=0;
    int *out;
    bool stopped=false;
    std::vector<std::array<Cut,MAXQ>> cuts;
    std::vector<std::array<V,MAXQ>> singles;
    std::vector<std::array<float,MAXQ>> forecast;
    std::vector<Group> groups;
    std::array<int,MAXQ> target{};
    std::vector<int> additive,interacting;
    int path[H]{};
    Solver(int n,int m,int budget,int maxsol,int *buffer):
      nq(n),mode(m),cap(maxsol),limit(budget),out(buffer),
      cuts(H*N),singles(H*N),forecast(H*N) {}
    bool prepare(const int *data) {
        for(int j=0;j<nq;j++,data+=33) {
            int count=data[32]; bool simple=true;
            for(int t=1;t<32;++t) if(data[t]!=192 && data[t-1]!=192 && data[t]/12!=data[t-1]/12) simple=false;
            bool linear=!mode||simple;
            int lower=0,upper=0;
            for(int i=0;i<H;++i) {
                int lo=33,hi=0;
                for(int s=1;s<N;++s) {
                    Cut &entry=cuts[i*N+s][j];
                    for(int t=0;t<32;++t) if(data[t]/12==i && (states[s].mask>>(data[t]%12)&1))
                        entry.hit|=1u<<t;
                    int v=mode?bits(entry.hit&~(entry.hit<<1)):bits(entry.hit);
                    entry.signal=v;
                    lo=std::min(lo,v); hi=std::max(hi,v);
                }
                lower+=lo; upper+=hi;
                for(int s=1;s<N;++s) cuts[i*N+s][j].signal-=lo;
                cuts[i*N][j].signal=hi-lo;
            }
            target[j]=count;
            if(linear) {
                if(count<lower || count>upper) return false;
                target[j]=count-lower;
                if(count-lower>upper-count) {
                    target[j]=upper-count;
                    for(int i=0;i<H;++i) for(int s=1;s<N;++s)
                        cuts[i*N+s][j].signal=cuts[i*N][j].signal-cuts[i*N+s][j].signal;
                }
                if(upper!=lower) additive.push_back(j);
            } else {
                if(count>16) return false;
                interacting.push_back(j);
            }
        }
        return true;
    }
    void force(const int *rows) {
        // Future sites that every continuation must hit or miss.
        for(int s=1;s<N;++s) {
            std::array<int,H> always{},sometimes{};
            std::set<int> reach{s};
            for(int d=1;d<H;++d) {
                std::set<int> more;
                for(int a:reach) more.insert(states[a].next.begin(),states[a].next.end());
                always[d]=4095;
                for(int a:more) {
                    always[d]&=states[a].mask;
                    sometimes[d]|=states[a].mask;
                }
                reach.swap(more);
            }
            for(int i=0;i<H;++i) for(int j:interacting) {
                Cut &z=cuts[i*N+s][j];
                int last=-1,edge=0;
                for(int t=0;t<32;++t) {
                    int x=rows[33*j+t],d=x/12-i;
                    bool known=x==192||d<=0;
                    if(!known) {
                        int mask=1<<(x%12);
                        if(always[d]&mask) {
                            known=true;
                            z.forced|=1u<<t;
                        }
                        if(!(sometimes[d]&mask)) known=true;
                    }
                    if(known) {
                        z.known|=1u<<t;
                        z.odd|=V((t-last)&1)<<edge++;
                        last=t;
                    }
                }
                z.odd|=V((32-last)&1)<<edge;

            }
        }
    }
    void single() {
        for(int i=H-1;i>=0;--i) for(int s=1;s<N;++s) for(int j:additive) {
            int index=i*N+s;
            V feasible=1;
            float expected=0;
            if(i+1<H) {
                feasible=0;
                for(int a:states[s].next) {
                    feasible|=singles[index+N-s+a][j];
                    expected+=forecast[index+N-s+a][j];
                }
                expected/=states[s].next.size();
            }
            int v=cuts[index][j].signal;
            singles[index][j]=feasible<<v;
            forecast[index][j]=expected+v;
        }
    }
    // Mixed-radix residual table. Per-digit masks suppress carries from
    // any coordinate whose contribution exceeds its available budget.
    void add_group(const std::vector<int>& terms) {
        Group g;
        g.q=terms;
        for(int j:terms) {
            g.stride.push_back(g.length);
            g.target+=g.length*target[j];
            g.length*=target[j]+1;
        }
        int m=g.words=(g.length+63)/64;
        linear_cells+=H*N*m;
        std::vector<std::vector<std::vector<V>>> valid;
        for(size_t j=0;j<terms.size();++j) {
            int width=1+target[terms[j]];
            valid.emplace_back(width,std::vector<V>(m,0));
            auto &v=valid.back();
            for(int x=0;x<g.length;++x) {
                int c=(x/g.stride[j])%width;
                for(int r=0;r<=c;++r) v[r][x/64]|=V(1)<<(x%64);
            }
        }
        g.possible.resize(H*N*m);
        g.shift.resize(H*N);
        std::vector<V> suffix(m);
        for(int i=H-1;i>=0;--i) for(int s=1;s<N;++s) {
            int index=i*N+s,shift=0;
            bool allowed=true;
            for(size_t j=0;j<terms.size();++j) {
                int k=terms[j],v=cuts[index][k].signal;
                if(v>target[k]) allowed=false;
                shift+=g.stride[j]*v;
            }
            if(!allowed) continue;
            g.shift[index]=shift;
            std::fill(suffix.begin(),suffix.end(),0);
            if(i==H-1) suffix[0]=1;
            else for(int a:states[s].next) {
                auto *bits=g.possible.data()+((i+1)*N+a)*m;
                for(int j=0;j<m;++j) suffix[j]|=bits[j];
            }
            int off=shift/64,r=shift%64;
            auto *dst=g.possible.data()+index*m;
            for(int k=off;k<m;++k) {
                dst[k]=suffix[k-off]<<r;
                if(r && k>off) dst[k]|=suffix[k-off-1]>>(64-r);
            }
            for(size_t j=0;j<terms.size();++j) {
                int v=cuts[index][terms[j]].signal;
                if(v) for(int k=0;k<m;++k) dst[k]&=valid[j][v][k];
            }
        }
        groups.push_back(std::move(g));
    }
    void grouped() {
        std::vector<int> q;
        for(int j:additive) if(target[j]>0) q.push_back(j);
        if(q.size()<2) return;
        std::mt19937 generator(913714);
        std::set<std::vector<int>> used;
        int cells=0;
        for(int pass=0;pass<8 && cells<75000 && groups.size()<20;++pass) {
            if(pass) std::shuffle(q.begin(),q.end(),generator);
            std::vector<int> remain=q;
            while(!remain.empty() && cells<75000 && groups.size()<20) {
                std::vector<int> chosen,other;
                int size=1;
                for(int j:remain) {
                    if(size*(1+target[j])<=12000) {
                        chosen.push_back(j);
                        size*=1+target[j];
                    } else other.push_back(j);
                }
                std::sort(chosen.begin(),chosen.end());
                if(chosen.size()>=2 && used.insert(chosen).second) {
                    cells+=size; add_group(chosen);
                }
                remain.swap(other);
            }
        }
    }

    void walk(int i,int prev,const Track& before) {
        std::array<std::pair<float,int>,128> cand;
        int size=0;
        for(int s:states[prev].next) {
            if(trials>=limit) {stopped=true;return;}
            ++trials;
            int idx=i*N+s;
            bool feasible=true;
            for(int j:additive) {
                if(!(singles[idx][j]>>before.residual[j]&1)) {feasible=false;break;}
            }
            if(!feasible) continue;
            int k=0;
            for(const auto &g:groups) {
                int u=before.goal[k++];
                if(!(g.possible[idx*g.words+u/64]>>(u%64)&1)) {feasible=false;break;}
            }
            if(!feasible) continue;
            for(int j:interacting) {
                auto &z=cuts[idx][j];
                U known=before.hit[j]|z.hit|z.forced;
                V hits=extract(known,z.known);
                // Adjacent known bits, with a virtual zero at either end.
                // Each intervening gap can add transitions up to its
                // length, less one if the endpoint parity forbids it.
                V change=hits^(hits<<1);
                int val=2*target[j];
                if(__builtin_popcountll(change)>val || 33-__builtin_popcountll(change^z.odd)<val) {feasible=false;break;}
            }
            if(!feasible) continue;
            ++accepted;
            // This approximate prediction only changes traversal order.
            float score=0;
            if(i<8) for(int j:additive) {
                float residual=forecast[idx][j]-before.residual[j];
                score+=residual*residual;
            }
            cand[size++]={score,s};
        }
        if(i<8) std::sort(cand.begin(),cand.begin()+size);
        for(int k=0;k<size;++k) {
            int s=cand[k].second,idx=i*N+s;
            path[i]=s;
            if(i==H-1) {
                for(int a:path) *out++=states[a].mask;
                if(++found>=cap) {stopped=true;return;}
            } else {
                Track z=before;
                for(int j:additive) z.residual[j]-=cuts[idx][j].signal;
                for(int j:interacting) z.hit[j]|=cuts[idx][j].hit;
                for(size_t g=0;g<groups.size();++g) z.goal[g]-=groups[g].shift[idx];
                walk(i+1,s,z);
                if(stopped) return;
            }
        }
    }
    void solve(const int *rows) {
        if(!prepare(rows)) return;
        if(!interacting.empty()) force(rows);
        single();
        grouped();
        Track initial;
        initial.residual=target;
        for(size_t i=0;i<groups.size();++i) initial.goal[i]=groups[i].target;
        walk(0,0,initial);
    }
};
}
extern "C" int bands(const int *rows,int n,int mode,int budget,int limit,int *out,int *log) {
    if(!rows||!out||!log||n<=0||n>32||budget<=0||budget>100000000||limit<=0||limit>1024||mode<0||mode>1) return -1;
    for(int j=0;j<n;++j) {
        for(int t=0;t<32;++t) if(rows[33*j+t]<0 || rows[33*j+t]>192) return -1;
        if(rows[33*j+32]<0 || rows[33*j+32]>32) return -1;
    }
    Solver s(n,mode,budget,limit,out);
    s.solve(rows);
    log[0]=s.trials; log[1]=s.accepted; log[2]=s.groups.size(); log[3]=s.stopped;
    log[4]=s.linear_cells; log[5]=s.additive.size(); log[6]=s.interacting.size();
    return s.found;
}
