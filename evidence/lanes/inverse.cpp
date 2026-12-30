// Exact local comparator witnesses, joined over overlapping second-stage edges.
// A 4-bit lane code stores its partner in three low bits and high output in bit 3.
#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace {
using U8 = uint8_t;
using U32 = uint32_t;
using U64 = uint64_t;
using Choices = __uint128_t;  // 105 unordered final matchings
using Word = std::array<U8,8>;
using Row = std::array<Word,3>;
using Column = std::array<U8,64>;
using Graph = std::array<U32,5>;  // Four stages and delayed lanes

U32 edge(int i, int j) {
    return (U32(j) << (4*i)) | (U32(i+8) << (4*j));
}
int get(U32 s, int i) { return (s >> (4*i)) & 15; }
int first(U32 x) { return __builtin_ctz(x); }
int first_choice(Choices v) {
    return U64(v) ? __builtin_ctzll(U64(v)) : 64+__builtin_ctzll(U64(v>>64));
}
struct Local {
    U32 mask, second;
    U8 u, v;
};
struct Catalog {
    std::vector<U32> matchings, stages;
    std::vector<Local> patterns[8][8];
    void list(int unused, U32 matching) {
        if(!unused) {
            matchings.push_back(matching);
            for(int bits=0; bits<16; ++bits) {
                U32 style = matching;
                for(int i=0,k=0; i<8; ++i) {
                    int j=get(matching,i)&7;
                    if(j>i && (bits>>k++ & 1)) style |= 8u << (4*i);
                    if(j<i && !(get(style,j)&8)) style |= 8u << (4*i);
                }
                stages.push_back(style);
            }
            return;
        }
        int i=first(unused);
        int rest=unused^(1<<i);
        for(int slots=rest; slots; slots&=slots-1) {
            int j=first(slots);
            U32 pair=(U32(j)<<(4*i)) | (U32(i)<<(4*j));
            list(rest^(1<<j), matching|pair);
        }
    }
    Catalog() {
        list(255,0);
        for(int i=0; i<8; ++i) for(int j=i+1; j<8; ++j) {
            for(int u=0; u<16; ++u) for(int v=0; v<16; ++v) {
                int a=u&7, b=v&7;
                if(a==i || b==j || a==b) continue;
                if((a==j || b==i) && !(a==j && b==i && ((u^v)&8))) continue;
                U32 mask=(15u<<(4*i))|(15u<<(4*j))|(15u<<(4*a))|(15u<<(4*b));
                U32 stage=(u&8?edge(a,i):edge(i,a)) | (v&8?edge(b,j):edge(j,b));
                patterns[i][j].push_back({mask,stage,U8(u),U8(v)});
            }
        }
    }
};

struct Cost {
    U64 first_stages=0, final_matchings=0, local_patterns=0, local_rows=0;
    U64 witnesses=0, joins=0, accepts=0, triples=0, final_tests=0;
    U64 pair_checks=0, pair_rows=0, completions=0, direct=0, delayed=0;
};

struct Witness {
    Choices last;
    U32 mask, second, third;
    U8 both;
};

struct Search {
    const Catalog &cat;
    const int n;
    const U64 join_limit, triple_limit, support_limit;
    U32 *out;
    std::vector<Row> rows;
    Cost c;
    const char* stop = "";
    U8 possible[8][32][8]{};
    U8 modes[8][8]{};
    Choices reach[8][256]{};
    Choices all=0;
    Column second[8][16]{};
    std::vector<Witness> bag[8];
    int order[8]{};
    U32 initial=0;

    Search(const Catalog &lib, int nr, const U8* p, U32 *raw,
           U64 joins, U64 triples, U64 supports):
      cat(lib), n(nr), join_limit(joins), triple_limit(triples),
      support_limit(supports), out(raw), rows(n) {
        for(auto &r: rows) for(auto &a: r) for(U8 &v: a) v=*p++;
    }

    void prepare() {
        for(const auto &r: rows) {
            Word a=r[1], b=r[2];
            std::sort(a.begin(),a.end());
            std::sort(b.begin(),b.end());
            if(a!=b) return;
        }
        // Bits 0,1 are direct orientations. Bits 2,3 are delayed.
        for(int i=0; i<8; ++i) for(int j=i+1; j<8; ++j) {
            int ok=15;
            for(const auto &r: rows) {
                int wrong=r[2][i]>r[2][j] ? 1 : (r[2][j]>r[2][i] ? 2 : 0);
                ok &= ~wrong;
                if(r[0]==r[1]) ok &= ~(wrong<<2);
            }
            modes[i][j]=U8(ok);
        }
        U8 adjacency[8]{};
        for(size_t k=0; k<cat.matchings.size(); ++k) {
            U32 m=cat.matchings[k];
            int forced=0, unsupported=0;
            for(int i=0; i<8; ++i) {
                int j=get(m,i)&7;
                if(i<j) {
                    forced+=!(modes[i][j]&3);
                    unsupported+=!modes[i][j];
                }
            }
            if(unsupported || forced>2) continue;
            ++c.final_matchings;
            Choices bit=Choices(1)<<k;
            all|=bit;
            for(int i=0; i<8; ++i) {
                int j=get(m,i)&7;
                adjacency[i]|=1<<j;
                for(int mask=0; mask<256; ++mask)
                    if(mask>>j&1) reach[i][mask]|=bit;
            }
        }
        for(int i=0; i<8; ++i) for(int k=0; k<n; ++k) {
            auto &out=rows[k][2];
            for(int j=0;j<8;++j) possible[i][k][out[j]]|=1<<j;
            possible[i][k][out[i]]=255;
            for(int v=0;v<8;++v) possible[i][k][v]&=adjacency[i];
        }
    }

    void columns() {
        for(int k=0; k<2*n; ++k) {
            Word x=rows[k%n][k<n];
            for(int i=0; i<8; ++i) {
                int j=get(initial,i);
                if(j<8 && x[i]>x[j]) std::swap(x[i],x[j]);
            }
            for(int i=0;i<8;++i) for(int j=0;j<8;++j) {
                second[i][j][k]=std::min(x[i],x[j]);
                second[i][j+8][k]=std::max(x[i],x[j]);
            }
        }
    }

    void collect() {
        for(auto &v: bag) v.clear();
        for(int i=0; i<8; ++i) for(int j=i+1; j<8; ++j) {
            for(const Local &p: cat.patterns[i][j]) {
                ++c.local_patterns;
                const auto &x=second[i][p.u], &y=second[j][p.v];
                int a=255,b=255,d=255,e=255;
                int k=0;
                for(; k<n; ++k) {
                    int lo=std::min(x[k],y[k]), hi=std::max(x[k],y[k]);
                    a &= possible[i][k][lo];
                    b &= possible[j][k][hi];
                    d &= possible[i][k][hi];
                    e &= possible[j][k][lo];
                    if((!a || !b) && (!d || !e)) break;
                }
                c.local_rows+=k+(k<n);
                if(k<n) continue;
                for(int flip=0; flip<2; ++flip) {
                    Choices ok=reach[i][flip?d:a]&reach[j][flip?e:b];
                    if(!ok) continue;
                    Witness t{ok,p.mask,p.second,flip?edge(j,i):edge(i,j),U8((1<<i)|(1<<j))};
                    bag[i].push_back(t);
                    bag[j].push_back(t);
                    ++c.witnesses;
                }
            }
        }
        std::iota(order,order+8,0);
        std::stable_sort(order,order+8,[&](int a,int b){return bag[a].size()<bag[b].size();});
    }

    void keep(U32 s2,U32 s3,U32 s4,U32 delayed) {
        Graph g={initial,s2,s3,s4,delayed};
        for(U32 packed: g) *out++=packed;
        ++(delayed?c.delayed:c.direct);
        if(++c.completions>=support_limit) stop="support";
    }

    void finish(U32 s2,U32 s3,int i,int flags[8],U32 matching,U32 stage,U32 delay,int used) {
        while(i<8 && !flags[i]) ++i;
        if(i==8) {
            if(used==0 || used==2) keep(s2,s3,stage,delay);
            return;
        }
        int j=get(matching,i)&7;
        for(int z=flags[i]; z && !*stop; z&=z-1) {
            int mode=first(z);
            if(used==2 && mode>=2) continue;
            U32 orient=mode&1?edge(j,i):edge(i,j);
            U32 late=mode>=2?((1<<i)|(1<<j)):0;
            finish(s2,s3,i+1,flags,matching,stage|orient,delay|late,used+(mode>=2));
        }
    }

    void inspect(U32 s2,U32 s3,Choices last) {
        ++c.triples;
        Column after[8];
        for(int i=0; i<8; ++i) {
            int j=get(s3,i);
            if(j>=8) continue;
            const auto &x=second[i][get(s2,i)], &y=second[j][get(s2,j)];
            for(int k=0; k<2*n; ++k) {
                after[i][k]=std::min(x[k],y[k]);
                after[j][k]=std::max(x[k],y[k]);
            }
        }
        for(;last && !*stop;last&=last-1) {
            ++c.final_tests;
            U32 m=cat.matchings[first_choice(last)];
            int flags[8]{};
            bool valid=true;
            for(int i=0; i<8 && valid; ++i) {
                int j=get(m,i)&7;
                if(i>=j) continue;
                int allowed=modes[i][j];
                ++c.pair_checks;
                for(int k=0; k<n && allowed; ++k) {
                    ++c.pair_rows;
                    int a=after[i][k], b=after[j][k];
                    int left=rows[k][2][i], right=rows[k][2][j];
                    // Endpoint membership alone cannot certify multiplicity with ties.
                    if(!((a==left && b==right)||(a==right && b==left))) {allowed=0; break;}
                    if(a==b) continue;
                    int u=after[i][n+k], v=after[j][n+k];
                    if((u>v)!=(a!=left)) allowed &= ~4;
                    if((u<v)!=(a!=left)) allowed &= ~8;
                }
                flags[i]=allowed;
                valid=allowed!=0;
            }
            if(valid) finish(s2,s3,0,flags,m,0,0,0);
        }
        if(c.triples>=triple_limit && !*stop) stop="triples";
    }

    void join(int rest,U32 used,U32 s2,U32 s3,Choices last) {
        if(!rest) {inspect(s2,s3,last); return;}
        int idx=0;
        while(!(rest>>order[idx]&1)) ++idx;
        for(const auto &w: bag[order[idx]]) {
            if(c.joins==join_limit) {stop="joins"; return;}
            ++c.joins;
            if((rest&w.both)!=w.both || !(last&w.last)) continue;
            if((s2^w.second)&used&w.mask) continue;
            ++c.accepts;
            join(rest^w.both,used|w.mask,s2|w.second,s3|w.third,last&w.last);
            if(*stop) return;
        }
    }

    void run() {
        prepare();
        if(!all) return;
        for(U32 stage: cat.stages) {
            initial=stage;
            ++c.first_stages;
            columns();
            collect();
            if(!bag[order[0]].empty()) join(255,0,0,0,all);
            if(*stop) break;
        }
    }
};


}

extern "C" const char* lanes_inverse(int n, const uint8_t* rows, uint32_t* output,
                                    uint64_t joins, uint64_t triples, uint64_t supports) {
    static const Catalog cat;
    thread_local std::string result;
    if(!rows || !output || n<1 || n>32 || !joins || !triples || !supports) return nullptr;
    for(int k=0;k<n*24;++k) if(rows[k]>7) return nullptr;
    try {
        Search task(cat,n,rows,output,joins,triples,supports);
        task.run();
        const auto &c=task.c;
        std::ostringstream s;
        s<<"{";
        #define FIELD(x) s<<"\""#x"\":"<<c.x<<","
        FIELD(first_stages); FIELD(final_matchings); FIELD(local_patterns); FIELD(local_rows);
        FIELD(witnesses); FIELD(joins); FIELD(accepts); FIELD(triples); FIELD(final_tests);
        FIELD(pair_checks); FIELD(pair_rows); FIELD(completions); FIELD(direct); FIELD(delayed);
        #undef FIELD
        s<<"\"stop\":\""<<task.stop<<"\"}";
        result=s.str();
        return result.c_str();
    } catch(...) { return nullptr; }
}
