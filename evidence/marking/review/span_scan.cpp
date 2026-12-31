// Enumerate all ordered pairs of four-flag spans. No mechanism or draw metadata.
#include <algorithm>
#include <cstdint>
#include <vector>
#include <limits>

namespace {
using Word = uint64_t;
constexpr Word interior = 0xfefefefefefefefeULL;

inline Word reach(Word start, Word cancel) {
    // Output at t is a start at t-1, or output at t-1 and no t-1 cancellation.
    // Double the number of concatenated steps at each round. No carry across orders.
    Word x = (start<<1) & interior;
    Word pass = ((~cancel)<<1) & interior;
    x |= pass & (x<<1);
    pass &= pass<<1;
    x |= pass & (x<<2);
    pass &= pass<<2;
    return x | (pass & (x<<4));
}

struct Bits { Word w[4]{}; };
struct Span {
    Bits start, cancel, live;
    unsigned used;
    unsigned digits;
    bool pre, covers;
};

constexpr unsigned bit(unsigned i) { return 1u<<i; }

void put(Bits &column,int i) { column.w[i>>6] |= Word(1)<<(i&63); }
}

extern "C" Word marking_reach(Word start, Word cancel) {return reach(start,cancel);}

extern "C" int marking_scan(const uint16_t *words,const uint8_t *natural,
                    int n, Word *out, int capacity, Word *work) {
    if (n!=16 && n!=32) return 1;
    const int rows=n/8;
    Bits flags[12], target;
    for (int i=0;i<8*n;++i) {
        if (natural[i]>1 || words[i]>=4096) return 2;
        if (natural[i]) put(target,i);
        for (int j=0;j<12;++j) if(words[i]&bit(j)) put(flags[j],i);
    }
    std::fill(work,work+10,Word(0));
    work[2]=work[3]=std::numeric_limits<Word>::max();
    std::vector<Span> starts, finals;
    starts.reserve(11880);
    finals.reserve(11880);
    for (unsigned a=0;a<12;++a) for (unsigned b=0;b<12;++b) if(b!=a)
    for (unsigned c=0;c<12;++c) if(c!=a && c!=b)
    for (unsigned d=0;d<12;++d) if(d!=a && d!=b && d!=c) {
        Span z={};
        z.used=bit(a)|bit(b)|bit(c)|bit(d);
        z.digits=(a<<12)|(b<<8)|(c<<4)|d;
        z.pre=z.covers=true;
        for (int r=0;r<rows;++r) {
            z.start.w[r]=flags[a].w[r] & ~flags[b].w[r];
            z.cancel.w[r]=flags[c].w[r] & ~flags[d].w[r];
            z.live.w[r]=reach(z.start.w[r],z.cancel.w[r]);
            z.covers &= !(target.w[r]&~z.live.w[r]);
            z.pre &= !(target.w[r]&~reach(z.live.w[r],0));
        }
        if(z.covers || z.pre) starts.push_back(z);
        if(z.covers) finals.push_back(z);
    }
    work[4]=starts.size();
    work[5]=finals.size();
    for (const Span &f : starts) for (const Span &s : finals) {
        if (f.used & s.used) continue;
        ++work[6];
        bool serial=f.pre;
        Bits path, parallel;
        for (int r=0;r<rows;++r) {
            if (serial) {
                path.w[r]=reach(f.live.w[r]&s.start.w[r],s.cancel.w[r]);
                serial &= !(target.w[r]&~path.w[r]);
            }
            if (f.covers) parallel.w[r]=f.live.w[r]&s.live.w[r];
        }
        if (!serial && !f.covers) continue;
        const Word header=(Word(f.digits)<<20)|(Word(s.digits)<<4);
        unsigned free=4095u ^ (s.used|f.used);
        while (free) {
            const unsigned j=__builtin_ctz(free);
            free&=free-1;
            bool ok[]={serial,f.covers};
            work[7]+=serial;
            work[8]+=f.covers;
            for (int r=0;r<rows && (ok[0] || ok[1]);++r) {
                if(ok[0]) ok[0]=(path.w[r]&flags[j].w[r])==target.w[r];
                if(ok[1]) ok[1]=(parallel.w[r]&flags[j].w[r])==target.w[r];
            }
            for (unsigned k=0;k<2;++k) if (ok[k]) {
                Word code=(Word(k)<<36)|header|j;
                work[2+k]=std::min(work[2+k],code);
                const Word offset=work[0]+work[1];
                if (offset<Word(capacity)) out[offset]=code;
                ++work[k];
            }
        }
    }
    work[9]=Word(starts.size())*finals.size();
    return 0;
}

namespace {
inline uint32_t bridge(uint32_t a,uint32_t b) {
    uint32_t v=a<<1;
    uint32_t permit=(~b)<<1;
    for(int step=1;step<=16;step*=2) {
        v |= (v<<step)&permit;
        permit &= permit<<step;
    }
    return v;
}

inline void add(uint32_t bits,uint32_t *h) {
    while(bits) {
        ++h[__builtin_ctz(bits)];
        bits&=bits-1;
    }
}

int64_t risk(const uint32_t *pattern,const uint32_t *h,int count,int64_t initial) {
    for(int j=0;j<128;++j) {
        uint32_t bits=pattern[j];
        while(bits) {
            initial+=count-2*int(h[24*j+__builtin_ctz(bits)]);
            bits&=bits-1;
        }
    }
    return initial;
}
}

extern "C" int marking_apply(const Word *candidates, int num, const uint16_t *words,
                              int n,int width,uint32_t *predictions) {
    if(n<1 || n>128 || (width!=8 && width!=24)) return 1;
    uint32_t col[12][128]{};
    for(int j=0;j<n;++j)
        for(int t=0;t<width;++t)
            for(int k=0;k<12;++k)
                col[k][j]|=((words[j*width+t]>>k)&1u)<<t;
    for(int i=0;i<num;++i) {
        unsigned g[9],used=0;
        Word key=candidates[i];
        for(int k=8;k>=0;--k) {
            g[k]=key&15;
            if(g[k]>=12 || used&bit(g[k])) return 2;
            used|=bit(g[k]);
            key>>=4;
        }
        if(key>1) return 3;
        for(int j=0;j<n;++j) {
            uint32_t a=col[g[0]][j]&~col[g[1]][j];
            uint32_t b=col[g[2]][j]&~col[g[3]][j];
            uint32_t c=col[g[4]][j]&~col[g[5]][j];
            uint32_t d=col[g[6]][j]&~col[g[7]][j];
            uint32_t first=bridge(a,b);
            uint32_t active=key?(first&bridge(c,d)):bridge(first&c,d);
            predictions[i*n+j]=active&col[g[8]][j];
        }
    }
    return 0;
}

// Sum posterior errors in each branch, preserving full ordered multiplicities.
// Rows are addressed by a stable permutation from branch index to lexical id.
extern "C" int marking_branches(const uint32_t *v,int count,const uint32_t *order,
        const uint32_t *sizes,int groups,uint32_t *totals,Word *result) {
    int offset=0;
    std::fill(totals,totals+3072,0u);
    std::fill(result,result+7,Word(0));
    for(int t=0;t<groups;++t) {
        const int n=sizes[t];
        if(n<=0 || n>count-offset) return 1;
        uint32_t votes[3072]{};
        for(int i=offset;i<offset+n;++i) {
            if(order[i]>=unsigned(count)) return 2;
            auto *row=v+128*order[i];
            for(int j=0;j<128;++j) add(row[j],votes+24*j);
        }
        int64_t base=0;
        for(int j=0;j<3072;++j) {
            result[0]+=std::min(int(votes[j]),n-int(votes[j]));
            totals[j]+=votes[j];
            base+=votes[j];
        }
        int64_t best=risk(v+128*order[offset],votes,n,base);
        result[1]+=best;
        for(int i=offset+1;i<offset+n;++i)
            best=std::min(best,risk(v+128*order[i],votes,n,base));
        result[2]+=best;
        offset+=n;
    }
    if(offset!=count) return 3;
    int64_t base=0;
    for(int j=0;j<3072;++j) {
        result[3]+=std::min(int(totals[j]),count-int(totals[j]));
        base+=totals[j];
    }
    int64_t best=risk(v,totals,count,base);
    result[4]=best;
    for(int i=1;i<count;++i) {
        int64_t error=risk(v+128*i,totals,count,base);
        if(error<best) {
            best=error;
            result[6]=i;
        }
    }
    result[5]=best;
    return 0;
}

// An arbitrary per-hypothesis choice of sign cannot beat the fixed vote if
// 2*(maximum candidate row loss + vote loss) <= count*3072. Otherwise bound
// the loss improvement by summing all positive shortfalls (see the note).
extern "C" void marking_sign_check(const uint32_t *v, int count, const uint32_t *totals,
                                   Word *cert) {
    int64_t base = 0, vote = 0, high = 0, shortfall = 0;
    for (int j=0;j<3072;++j) {
        base += totals[j];
        vote += std::min(int(totals[j]),count-int(totals[j]));
    }
    for (int i=0;i<count;++i) {
        int64_t loss = risk(v+128*i,totals,count,base);
        high = std::max(high,loss);
        shortfall += std::max<int64_t>(0,2*(vote+loss)-int64_t(count)*3072);
    }
    cert[0] = high;
    cert[1] = shortfall;
    cert[2] = std::max<int64_t>(0,vote-shortfall/count);
}
