// Demand-driven exact inversion of a hidden-state terminal binary readout.
// Only named, reachable states need individual branches. Every untouched cell
// and free decoder bit still contributes to the count of labelled completions.
#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <vector>

namespace {
using Byte=std::uint8_t;
using Stamp=std::uint64_t;
using I=long long;
constexpr int MAXCELLS=256, N=6;
enum Stat {
    VISITS, OBS, QUERY, SCANS, EVENTS, TRIALS, TRIAL_EVENTS, FIXED, SPLITS,
    EXTEND, INFEASIBLE, CONFLICTS, LEAVES, SCORES, PEAK, NAMES, SYMMETRY,
    CONSTANT, TAILS, BATCHES, PROJECTED, SHARED, UNIVERSAL, END
};

struct Word {
    const Byte *s;
    int len, label;
    std::array<int,33> tail{};
};

struct Item {int next,index,position;};
struct Frame {
    std::vector<Item> pending;
    std::array<int,MAXCELLS> head,keys;
};

struct Solver {
    const int n,k,cells;
    const I limit;
    I *out,*stats;
    Byte *witness;
    std::vector<Word> rows,queries;
    std::vector<int> link, position;
    std::array<int,MAXCELLS> op, history, head, priority;
    std::array<bool,MAXCELLS> novel;
    std::array<int,N> decoder;
    std::array<int,N+1> permutations{};
    std::vector<Stamp> required, tentative;
    std::vector<Frame> buffers;
    I shared[2][MAXCELLS+1]{};
    int used=1, assigned=0, claimed=0, uniform=-1, labels=0, scale=0;
    int terminal[2]{};

    Solver(int states,int symbols,I cap,I *counts,I *cost,Byte *first):
        n(states),k(symbols),cells(n*k),limit(cap),out(counts),stats(cost),witness(first) {
        op.fill(-1);
        permutations[1]=1;
        for(int i=2;i<=n;++i) permutations[i]=permutations[i-1]*(n+1-i);
    }

    void prepare() {
        // Intern event tails. An obligation (state, tail) has a unique bit,
        // even when the intervening execution has not yet been determined.
        std::map<std::pair<int,int>,int> index;
        for(auto &w:rows) {
            labels|=1<<w.label;
            for(int j=w.len-1;j>=0;--j) {
                const auto key=std::make_pair(int(w.s[j]),w.tail[j+1]);
                w.tail[j]=index.emplace(key,int(index.size())+1).first->second;
            }
        }
        stats[TAILS]=I(index.size())+1;
        required.resize(n*stats[TAILS]);
        tentative.resize(required.size());
        link.resize(rows.size());
        position.resize(rows.size());
        int depth=0;
        for(const auto &w:queries) depth=std::max(depth,w.len);
        buffers.resize(depth);
        for(auto &frame:buffers) frame.pending.resize(queries.size());
    }
    int free() const {return cells-assigned;}
    bool start(Stat kind) {
        if(stats[VISITS]>=limit) return false;
        ++stats[VISITS];
        ++stats[kind];
        return true;
    }
    void put(int key,int value) {
        novel[assigned]=(value==used);
        if(value==used) ++used;
        history[assigned++]=key;
        op[key]=value;
        stats[PEAK]=std::max(stats[PEAK],I(assigned));
        stats[NAMES]=std::max(stats[NAMES],I(used));
    }
    void restore(int previous) {
        while(assigned>previous) {
            op[history[--assigned]]=-1;
            if(novel[assigned]) --used;
        }
    }

    // Check this candidate jointly across all blocked words at the key.
    bool possible(int key,int value) {
        const Stamp epoch=Stamp(++stats[TRIALS])<<1;
        const Stamp prior=Stamp(stats[SCANS])<<1;
        for(int i=head[key];i>=0;i=link[i]) {
            const Word &w=rows[i];
            int state=value;
            for(int t=position[i];; ++t) {
                const int slot=w.tail[t]*n+state;
                if(required[slot]==(prior|Stamp(1-w.label)) ||
                   tentative[slot]==(epoch|Stamp(1-w.label))) return false;
                tentative[slot]=epoch|Stamp(w.label);
                if(t==w.len) break;
                ++stats[TRIAL_EVENTS];
                const int next=state*k+w.s[t];
                state=(next==key?value:op[next]);
                if(state<0) break;
            }
        }
        return true;
    }

    int select(unsigned &alternatives) {
        for(;;) {
            const Stamp epoch=Stamp(++stats[SCANS])<<1;
            std::fill_n(head.begin(),cells,-1);
            std::fill_n(priority.begin(),cells,0);
            for(int i=0;i<int(rows.size());++i) {
                const Word &w=rows[i];
                int state=0;
                for(int t=0;;++t) {
                    const int slot=w.tail[t]*n+state;
                    if(required[slot]==(epoch|Stamp(1-w.label))) {
                        ++stats[CONFLICTS];
                        return -2;
                    }
                    required[slot]=epoch|Stamp(w.label);
                    if(t==w.len) break;
                    ++stats[EVENTS];
                    const int key=state*k+w.s[t];
                    if(op[key]>=0) {
                        state=op[key];
                        continue;
                    }
                    link[i]=head[key];
                    position[i]=t+1;
                    head[key]=i;
                    priority[key]+=1+128/(w.len-t);
                    break;
                }
            }
            int bits=0;
            claimed=0;
            for(int x=0;x<n;++x) {
                decoder[x]=-1;
                if((required[x]>>1)==Stamp(stats[SCANS])) {
                    decoder[x]=int(required[x]&1);
                    bits|=1<<decoder[x];
                    ++claimed;
                }
            }
            uniform=-1;
            if(claimed==n && bits!=3) {
                if(bits!=labels) return -2;
                uniform=decoder[0];
                ++stats[CONSTANT];
                return -1;
            }
            int best=-1, size=n+1;
            const int width=std::min(used+1,n);
            for(int x=0;x<cells;++x) if(head[x]>=0) {
                unsigned domain=0;
                stats[SYMMETRY]+=n-width;
                for(int r=0;r<width;++r)
                    if(possible(x,r)) domain|=1u<<r;
                if(domain==0) return -2;
                const int count=__builtin_popcount(domain);
                if(count<size || (count==size && priority[x]>priority[best])) {
                    size=count;
                    best=x;
                    alternatives=domain;
                    if(size==1) break;
                }
            }
            if(best<0 || size>1) return best;
            ++stats[FIXED];
            put(best,__builtin_ctz(alternatives));
        }
    }

    // Project all requested continuations at this partial table in a single
    // pass. Store only unfinished words. All blocked on the same transition
    // will use the same branch. Distinct blocked cells are separate marginal
    // computations, without taking their Cartesian product.
    bool project(int depth,int first,int initial) {
        if(depth && !start(QUERY)) return false;
        ++stats[BATCHES];
        Frame &frame=buffers[depth];
        std::fill_n(frame.head.begin(),cells,-1);
        int groups=0;
        const int block=cells+1;
        const I multiplicity=permutations[used];
        int at=first;
        while(at>=0) {
            const int slot=at;
            int index=slot, t=0;
            if(depth) {
                const Item &item=buffers[depth-1].pending[slot];
                t=item.position;
                index=item.index;
                at=item.next;
            } else {
                --at;
            }
            ++stats[PROJECTED];
            const Word &w=queries[index];
            I *hist=out+block*(1+index*2);
            int state=initial;
            for(;t<w.len;++t) {
                ++stats[EVENTS];
                const int key=state*k+w.s[t];
                if(op[key]>=0) {
                    state=op[key];
                    continue;
                }
                if(t+1==w.len) {
                    hist[free()-1]+=multiplicity*terminal[0];
                    hist[block+free()-1]+=multiplicity*terminal[1];
                    ++stats[SCORES];
                } else {
                    if(frame.head[key]<0) frame.keys[groups++]=key;
                    else ++stats[SHARED];
                    frame.pending[slot]=Item{frame.head[key],index,t+1};
                    frame.head[key]=slot;
                }
                break;
            }
            if(t==w.len) {
                const int bit=decoder[state];
                if(bit<0) {
                    hist[free()]+=multiplicity*(scale/2);
                    hist[block+free()]+=multiplicity*(scale/2);
                } else {
                    hist[bit*block+free()]+=multiplicity*scale;
                }
                ++stats[SCORES];
            }
        }
        const int before=assigned, width=std::min(used+1,n);
        for(int b=0;b<groups;++b) {
            const int key=frame.keys[b];
            ++stats[EXTEND];
            stats[SYMMETRY]+=n-width;
            for(int r=0;r<width;++r) {
                put(key,r);
                const bool ok=project(depth+1,frame.head[key],r);
                restore(before);
                if(!ok) return false;
            }
        }
        return true;
    }

    bool accept() {
        if(!stats[LEAVES]) {
            for(int j=0;j<cells;++j) witness[j]=Byte(std::max(0,op[j]));
            for(int j=0;j<n;++j) witness[cells+j]=Byte(std::max(0,decoder[j]));
        }
        ++stats[LEAVES];
        scale=1<<(n-claimed);
        const I total=I(permutations[used])*scale;
        out[free()]+=total;
        if(queries.empty()) return true;
        if(rows.empty()) {
            // A uniform decoder independent of the path has a fair bit.
            shared[0][free()]+=total/2;
            shared[1][free()]+=total/2;
            return true;
        }
        if(uniform>=0 || (claimed==used && assigned==used*k && labels!=3)) {
            // All states, or all reachable states of a closed component,
            // read the same known bit. This contribution applies to every query.
            shared[decoder[0]][free()]+=total;
            ++stats[UNIVERSAL];
            return true;
        }
        terminal[0]=terminal[1]=(n-claimed)*(scale/2);
        for(int i=0;i<n;++i) if(decoder[i]>=0) terminal[decoder[i]]+=scale;
        return project(0,int(queries.size())-1,0);
    }

    void collect() {
        const int block=cells+1;
        for(int q=0;q<int(queries.size());++q) {
            I *hist=out+block*(1+2*q);
            for(int j=0;j<block;++j) {
                hist[j]+=shared[0][j];
                hist[block+j]+=shared[1][j];
            }
        }
    }

    bool search() {
        if(!start(OBS)) return false;
        unsigned choices=0;
        const int key=select(choices);
        if(key==-2) {++stats[INFEASIBLE]; return true;}
        if(key==-1) return accept();
        ++stats[SPLITS];
        const int before=assigned;
        for(;choices;choices&=choices-1) {
            put(key,__builtin_ctz(choices));
            const bool ok=search();
            restore(before);
            if(!ok) return false;
        }
        return true;
    }
};
}

extern "C" int latent_count_batch(int states,int alphabet,int nr,int nq,const Byte *input,
                            int bytes,I limit,I *counts,Byte *witness,I *work) {
    if(states<2 || states>N || alphabet<1 || states*I(alphabet)>MAXCELLS ||
       nr<0 || nr>1024 || nq<0 || nq>8192 || bytes<0 ||
       limit<0 || limit>100000000 || !counts || !witness || !work ||
       (nr+nq>0 && !input)) return -1;
    try {
        Solver engine(states,alphabet,limit,counts,work,witness);
        int pos=0;
        work[NAMES]=1;
        for(int i=0;i<nr+nq;++i) {
            if(pos>=bytes) return -1;
            const int len=input[pos++];
            if(len<1 || len>32 || bytes-pos<len+1 || input[pos+len]>1) return -1;
            for(int j=0;j<len;++j) if(input[pos+j]>=alphabet) return -1;
            Word word{input+pos,len,input[pos+len]};
            (i<nr?engine.rows:engine.queries).push_back(word);
            pos+=len+1;
        }
        if(pos!=bytes) return -1;
        engine.prepare();
        if(!engine.search()) return 0;
        engine.collect();
        return 1;
    } catch(...) {return -1;}
}
