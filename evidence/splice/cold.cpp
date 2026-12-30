// Demand-driven enumeration. The CPython wrapper expands the free-cell powers.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {
using Byte = std::uint8_t;
using Mask = std::uint32_t;
using I = long long;
constexpr int maxcells=256;
enum Stat {
    VISITS, OBS, QUERY, PROPAGATE, STEPS, TRIALS, LOOKAHEAD, SUFFIX, FORCED,
    SPLIT, FORECAST_SPLIT, DEAD, CONFLICT, LEAVES, SCORED, PEAK, COUNTERS
};

struct Word {
    const Byte *s;
    int length, target;
};

struct Search {
    const int states, alphabet, cells;
    const bool memory;
    const Mask full;
    const I limit;
    I *counts, *stats;
    Byte *witness;
    std::vector<Word> rows, tests;
    std::array<int,maxcells> op, trail, priority, head;
    std::array<Mask,maxcells> allowed;
    std::vector<int> link, mark;
    int fixed=0;

    Search(int n,int k,bool m,I b,I *out,I *cost,Byte *first):
        states(n),alphabet(k),cells(m?n*k:k),memory(m),
        full(n==32 ? ~Mask(0) : (Mask(1)<<n)-1),limit(b),counts(out),
        stats(cost),witness(first) {
        op.fill(-1);
    }

    int address(int s,Byte event) const { return (memory?s*alphabet:0)+event; }
    int free() const { return cells-fixed; }

    bool begin(Stat kind) {
        if(stats[VISITS]>=limit) return false;
        ++stats[VISITS];
        ++stats[kind];
        return true;
    }
    void put(int key,int value) {
        trail[fixed++]=key;
        op[key]=value;
        stats[PEAK]=std::max(stats[PEAK],I(fixed));
    }
    void undo(int depth) {
        while(fixed>depth) op[trail[--fixed]]=-1;
    }

    // Try one value at the first missing call. Check repeated uses of the
    // same call as well, stopping before a second unassigned cell.
    bool possible(const Word &w,int from,int key,int candidate) {
        ++stats[TRIALS];
        int state=candidate;
        for(int t=from;t<w.length;++t) {
            ++stats[LOOKAHEAD];
            const int next=address(state,w.s[t]);
            state=(next==key ? candidate : op[next]);
            if(state<0) return true;
        }
        return state==w.target;
    }

    // Scan each label only to its frontier. Every deduction is necessary
    // under the current partial assignment. Re-scan after a forced value.
    int select() {
        for(;;) {
            ++stats[PROPAGATE];
            const int old=fixed;
            std::fill_n(head.begin(),cells,-1);
            std::fill_n(allowed.begin(),cells,full);
            std::fill_n(priority.begin(),cells,0);
            for(int i=0;i<int(rows.size());++i) {
                const Word &w=rows[i];
                int state=0, j=0;
                for(;j<w.length;++j) {
                    ++stats[STEPS];
                    const int key=address(state,w.s[j]);
                    const int forced=op[key];
                    if(forced>=0) {state=forced; continue;}
                    const int remaining=w.length-j-1;
                    Mask domain=allowed[key];
                    if(!remaining) {
                        domain &= Mask(1)<<w.target;
                    } else {
                        // Identical frontier and tail require identical output.
                        for(int k=head[key];k>=0;k=link[k]) {
                            if(rows[k].target==w.target || rows[k].length-mark[k]!=remaining)
                                continue;
                            ++stats[SUFFIX];
                            if(std::memcmp(rows[k].s+mark[k],w.s+j+1,remaining)==0) {
                                ++stats[CONFLICT];
                                return -2;
                            }
                        }
                        for(Mask v=domain;v;v&=v-1) {
                            const int r=__builtin_ctz(v);
                            if(!possible(w,j+1,key,r)) domain &= ~(Mask(1)<<r);
                        }
                    }
                    if(!domain) return -2;
                    allowed[key]=domain;
                    if(!(domain&(domain-1))) {
                        ++stats[FORCED];
                        state=__builtin_ctz(domain);
                        put(key,state);
                        continue;
                    }
                    priority[key]+=1+128/remaining;
                    link[i]=head[key];
                    mark[i]=j+1;
                    head[key]=i;
                    break;
                }
                if(j==w.length && state!=w.target) return -2;
            }
            if(fixed!=old) continue;
            int key=-1, size=states+1;
            for(int x=0;x<cells;++x) if(head[x]>=0) {
                const int card=__builtin_popcount(allowed[x]);
                if(card<size || (card==size && priority[x]>priority[key])) {
                    key=x;
                    size=card;
                }
            }
            return key;
        }
    }

    // Extend a successful cylinder separately for a single forecast.
    bool forecast(const Word &w,int start,int state,I *hist) {
        if(!begin(QUERY)) return false;
        for(int t=start;t<w.length;++t) {
            ++stats[STEPS];
            const int key=address(state,w.s[t]);
            if(op[key]>=0) {state=op[key]; continue;}
            if(t+1==w.length) {
                for(int r=0;r<states;++r) ++hist[r*(cells+1)+free()-1];
                stats[SCORED]+=states;
                return true;
            }
            ++stats[FORECAST_SPLIT];
            const int restore=fixed;
            for(int r=0;r<states;++r) {
                put(key,r);
                const bool ok=forecast(w,t+1,r,hist);
                undo(restore);
                if(!ok) return false;
            }
            return true;
        }
        ++hist[state*(cells+1)+free()];
        ++stats[SCORED];
        return true;
    }

    bool count() {
        if(!stats[LEAVES])
            for(int j=0;j<cells;++j) witness[j]=Byte(std::max(0,op[j]));
        ++stats[LEAVES];
        ++counts[free()];
        I *hist=counts+cells+1;
        for(const Word &w:tests) {
            if(!forecast(w,0,0,hist)) return false;
            hist+=states*(cells+1);
        }
        return true;
    }

    bool search() {
        if(!begin(OBS)) return false;
        const int key=select();
        if(key==-2) {++stats[DEAD]; return true;}
        if(key==-1) return count();
        ++stats[SPLIT];
        const int restore=fixed;
        // Save the branch mask before recursing into the shared workspace.
        for(Mask choices=allowed[key];choices;choices&=choices-1) {
            put(key,__builtin_ctz(choices));
            const bool ok=search();
            undo(restore);
            if(!ok) return false;
        }
        return true;
    }
};
}

// Each word is packed [length-1, event..., target], with a dummy target for tests.
// Coefficients are initialized to zero by the caller.
extern "C" int cold_count(int states,int alphabet,int memory,int nr,int nq,
                          const Byte *input,int bytes,I limit,I *counts,Byte *witness,I *work) {
    if(states<1 || states>32 || alphabet<1 || alphabet>256 ||
       (memory!=0 && memory!=1) || (memory?states:1)*alphabet>maxcells ||
       nr<0 || nr>1024 || nq<0 || nq>8192 || bytes<0 ||
       limit<0 || limit>100000000 || !counts || !witness || !work ||
       ((nr+nq)>0 && !input)) return -1;
    try {
        Search s(states,alphabet,memory,limit,counts,work,witness);
        int pos=0;
        for(int i=0;i<nr+nq;++i) {
            if(pos>=bytes) return -1;
            int size=1+input[pos++];
            if(bytes-pos<size+1 || input[pos+size]>=states) return -1;
            for(int j=0;j<size;++j) if(input[pos+j]>=alphabet) return -1;
            const Word w{input+pos,size,input[pos+size]};
            (i<nr?s.rows:s.tests).push_back(w);
            pos+=size+1;
        }
        if(pos!=bytes) return -1;
        s.mark.resize(nr);
        s.link.resize(nr);
        return s.search()?1:0;
    } catch(...) {return -1;}
}
