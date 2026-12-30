// Exact joining of second-sample residuals, third-sample filter and full replay.
#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int N=8, M=32;
using Vec = std::array<int,N>;
using Profile = std::array<int,M>;
struct Edge { int p,q,d; };
using Graph = std::array<Edge,N>;
struct Option {
    Profile delta{};
    uint64_t key=0;
    int delayed=0;
    std::vector<Edge> refinements;
};
struct Entry { uint64_t key; uint32_t code,prev; };
struct Stop {};
struct Counts {
    int64_t lag_rows=0, zone_proposals=0, lag_values=0, unique_options=0;
    int64_t left=0, right=0, bytes=0, visits=0, hits=0, legal=0;
    int64_t sums=0, compatible=0, attempted=0, replay=0, solutions=0;
    int64_t third_values=0, refinements=0, stopped=0, old_match=0;
};

// Signed nearest integer with ties to even. The thermal numerator is bounded.
inline int rounded(int x,int denominator) {
    const int a=std::abs(x), q=a/denominator, r=2*(a%denominator);
    const int y=q+(r>denominator || (r==denominator && (q&1)));
    return x<0 ? -y:y;
}

struct Solver {
    const int n;
    const int *weights,*input,*obs;
    const int64_t limit;
    const int capacity;
    int *out;
    Counts c{};
    Graph g{};
    std::array<std::vector<Option>,N> pool{};
    std::array<const Option*,N> selected{};
    Vec order{0,1,2,3,4,5,6,7};
    int first[M]{};
    int target[M]{};
    uint64_t target_key=0, third_key=0, factor[M]{}, subkey[N][42]{};
    Vec visit{};
    int bits=0;
    std::vector<uint32_t> heads{};
    std::vector<Entry> entries{};

    bool fits() {
        for(int t=0;t<n;t++) {
            Vec now{},prev{},after{};
            for(int j=0;j<8;j++) {
                ++c.replay;
                int response=0;
                const int *u=input+64*t+8*j;
                for(int i=0;i<N;i++) {
                    const auto e=g[i];
                    const int source=e.d?prev[e.p]:now[e.p];
                    after[i]=2*u[i]+rounded(3*now[i]+2*source+now[e.q],8);
                    response+=weights[i]*after[i];
                }
                if(response!=obs[8*t+j]) return false;
                prev=now;
                now=after;
            }
        }
        return true;
    }

    void save() {
        if(c.solutions>=capacity) { c.stopped=3; throw Stop{}; }
        for(const auto &edge:g) {
            *out++=edge.p; *out++=edge.q; *out++=edge.d;
        }
        ++c.solutions;
    }

    void prepare() {
        std::mt19937_64 rng(10341223);
        uint64_t factors[M]{};
        for(int row=0;row<n;row++) {
            int t=0;
            for(;t<7;t++) {
                const int *u=input+64*row+8*t;
                if(std::any_of(u,u+8,[](int x){return x!=0;})) break;
            }
            if(t==7) continue;
            const int r=c.lag_rows++;
            first[r]=64*row+8*t;
            int adjusted=obs[8*row+t+1];
            for(int i=0;i<N;i++) adjusted-=2*input[first[r]+8+i]*weights[i];
            target[r]=adjusted;
            factors[r]=rng();
            target_key+=uint64_t(adjusted)*factors[r];
            if(t<6) {
                int residual=obs[8*row+t+2];
                for(int i=0;i<N;i++) residual-=2*input[first[r]+16+i]*weights[i];
                factor[r]=rng();
                third_key+=uint64_t(residual)*factor[r];
            }
        }
        for(int i=0;i<N;i++) {
            for(int d=0;d<=1;d++) {
                for(int q=0;q<N;q++) if(q!=i) {
                    for(int p=0;p<(d?1:N);p++) {
                        if(!d && (p==q || p==i)) continue;
                        ++c.zone_proposals;
                        Option item;
                        item.delayed=d;
                        for(int s=0;s<c.lag_rows;s++) {
                            const int *u=input+first[s];
                            int value=rounded(3*u[i]+2*(d?0:u[p])+u[q],4);
                            item.delta[s]=value*weights[i];
                            item.key+=uint64_t(item.delta[s])*factors[s];
                            ++c.lag_values;
                        }
                        auto &bank=pool[i];
                        auto it=std::find_if(bank.begin(),bank.end(),[&](const Option& prev) {
                            return prev.delayed==d && prev.delta==item.delta;
                        });
                        if(it==bank.end()) {
                            bank.push_back(item);
                            it=bank.end()-1;
                            ++c.unique_options;
                        }
                        if(d) {
                            for(int r=0;r<N;r++) if(r!=q && r!=i)
                                it->refinements.push_back({r,q,1});
                        } else it->refinements.push_back({p,q,0});
                    }
                }
            }
        }
        std::stable_sort(order.begin(),order.end(),[&](int i,int j){
            return pool[i].size()<pool[j].size();
        });
    }

    // The projection fixes every T2, including where it conflates multiple
    // graphs. Hence T3 is a fresh additive equation in the remaining choices.
    void refine() {
        visit=order;
        std::stable_sort(visit.begin(),visit.end(),[&](int i,int j) {
            return selected[i]->refinements.size()<selected[j]->refinements.size();
        });
        for(int i=0;i<N;i++)
            std::fill_n(subkey[i],selected[i]->refinements.size(),uint64_t(0));
        for(int k=0;k<c.lag_rows;k++) {
            if(factor[k]==0) continue;
            const int *u=input+first[k];
            Vec t{};
            for(int i=0;i<N;i++) t[i]=selected[i]->delta[k]/weights[i]+2*u[8+i];
            for(int i=0;i<N;i++) {
                int j=0;
                for(const auto &e:selected[i]->refinements) {
                    const int source=e.d?2*u[e.p]:t[e.p];
                    const int delta=rounded(3*t[i]+2*source+t[e.q],8);
                    subkey[i][j++]+=factor[k]*uint64_t(weights[i]*delta);
                    ++c.third_values;
                }
            }
        }
        complete(0,third_key);
    }

    void complete(int depth,uint64_t remaining) {
        const int i=visit[depth];
        int j=0;
        for(const auto &e:selected[i]->refinements) {
            const uint64_t next=remaining-subkey[i][j++];
            g[i]=e;
            if(depth+1<N) {
                complete(depth+1,next);
                continue;
            }
            if(c.refinements/64>=limit) {c.stopped=4; throw Stop{};}
            ++c.refinements;
            if(next) continue;
            if(c.attempted>=limit) {c.stopped=2; throw Stop{};}
            ++c.attempted;
            if(fits()) save();
        }
    }

    void combine(uint32_t l,uint32_t r) {
        const int delay=(l>>24)+(r>>24);
        if(delay!=0 && delay!=3) return;
        ++c.legal;
        for(int i=0;i<N;i++) {
            const unsigned id=((i<4 ? l:r)>>(6*(i%4)))&63u;
            selected[order[i]]=&pool[order[i]][id];
        }
        for(int k=0;k<c.lag_rows;k++) {
            int sum=0;
            for(const auto *q:selected) sum+=q->delta[k];
            ++c.sums;
            if(sum!=target[k]) return;
        }
        ++c.compatible;
        refine();
    }

    // Group the contribution of two zones by additive residue.
    // Each four-zone half then needs only one small live table.
    static constexpr int BINS=512, MASK=BINS-1;
    struct Chunk {
        std::vector<Entry> values;
        std::array<unsigned,BINS+1> base{};
        void group() {
            for(const auto &v:values) ++base[1+(v.key&MASK)];
            for(int j=1;j<=BINS;j++) base[j]+=base[j-1];
            auto index=base;
            std::vector<Entry> sorted(values.size());
            for(const auto &v:values) sorted[index[v.key&MASK]++]=v;
            values.swap(sorted);
        }
    };

    void pairs(Chunk &part,int j) {
        const auto &a=pool[order[j]], &b=pool[order[j+1]];
        part.values.reserve(a.size()*b.size());
        for(unsigned i=0;i<a.size();i++) for(unsigned k=0;k<b.size();k++) {
            uint64_t key=a[i].key+b[k].key;
            if(j>=4) key=(j==4?target_key:0)-key;
            const unsigned code=((i|(k<<6))<<(6*(j%4)))|((a[i].delayed+b[k].delayed)<<24);
            part.values.push_back({key,code,0});
        }
        if(j%4) part.group();
    }

    template<bool store>
    void half(const Chunk &a,const Chunk &b,unsigned residue) {
        for(const auto &v:a.values) {
            unsigned j=(residue-v.key)&MASK;
            for(unsigned k=b.base[j];k<b.base[j+1];k++) {
                const auto &w=b.values[k];
                const uint32_t code=v.code+w.code;
                if(code>=(4u<<24)) continue;
                const uint64_t key=v.key+w.key;
                auto &head=heads[key>>(64-bits)];
                if constexpr(store) {
                    entries.push_back({key,code,head});
                    head=static_cast<uint32_t>(entries.size());
                    ++c.left;
                } else {
                    ++c.right;
                    for(uint32_t index=head;index;) {
                        const Entry &entry=entries[index-1];
                        ++c.visits;
                        if(entry.key==key) {
                            if(c.hits>=limit) {c.stopped=1; throw Stop{};}
                            ++c.hits;
                            combine(entry.code,code);
                        }
                        index=entry.prev;
                    }
                }
            }
        }
    }

    void run() {
        for(int i=0;i<N;i++) g[i]={i,i,0};
        if(fits()) { c.old_match=1; return; }
        prepare();
        Chunk parts[4];
        size_t pair_bytes=sizeof(parts);
        for(int j=0;j<4;j++) {
            pairs(parts[j],2*j);
            pair_bytes+=parts[j].values.capacity()*sizeof(Entry);
        }
        bits=14;
        heads.resize(size_t(1)<<bits);
        entries.reserve(16384);
        for(unsigned r=0;r<BINS;r++) {
            entries.clear();
            std::fill(heads.begin(),heads.end(),0);
            half<true>(parts[0],parts[1],r);
            c.bytes=pair_bytes+heads.capacity()*sizeof(uint32_t)+entries.capacity()*sizeof(Entry);
            half<false>(parts[2],parts[3],r);
        }
    }

    std::string summary() const {
        std::ostringstream out;
        out<<"{";
        #define FIELD(x) out<<"\"" #x "\":"<<c.x<<","
        FIELD(lag_rows); FIELD(zone_proposals); FIELD(lag_values); FIELD(unique_options);
        FIELD(left); FIELD(right); FIELD(bytes); FIELD(visits); FIELD(hits); FIELD(legal);
        FIELD(sums); FIELD(compatible); FIELD(attempted); FIELD(replay); FIELD(solutions);
        FIELD(third_values); FIELD(refinements); FIELD(stopped); FIELD(old_match);
        #undef FIELD
        out<<"\"complete\":"<<int(!c.stopped && !c.old_match)<<"}";
        return out.str();
    }
};
}

extern "C" const char *thermal(int rows,const int *w,const int *x,const int *y,
                               int64_t limit,int capacity,int *buffer) {
    thread_local std::string report;
    try {
        Solver s{rows,w,x,y,limit,capacity,buffer};
        try { s.run(); } catch(Stop&) {}
        report=s.summary();
        return report.c_str();
    } catch(...) { return nullptr; }
}
