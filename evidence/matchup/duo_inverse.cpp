// Six signed interactions give two triples. Each observed winner becomes
// an integer lower bound on the first triple given the second.
#include <algorithm>
#include <array>
#if defined(__AVX512F__) && defined(__AVX512VPOPCNTDQ__)
#include <immintrin.h>
#endif
#include <cstdint>
#include <iomanip>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using U64=uint64_t;
using Triple=std::array<unsigned char,3>;
using Graph=std::array<unsigned char,6>;
constexpr int PAIRS=28, VARIANTS=6, EDGES=PAIRS*VARIANTS;
constexpr int LEFT=26208, WORDS=(LEFT+63)/64, HEIGHT=31, M=32;
constexpr int RIGHT=LEFT*8;
using Bits=std::array<U64,((WORDS+7)/8)*8>;
using Terms=std::array<int,EDGES>;

struct Count {
    U64 left_terms=0, masks=0, bounds=0, rejects=0, tested_words=0, mask_ands=0;
    U64 disjoint_ands=0, recounts=0, popcounts=0, selectors=0, design_preds=0;
    U64 direct=0, delayed=0, ties=0;
};

struct Pair { int i,j; };
std::array<Pair,PAIRS> pairlist() {
    std::array<Pair,PAIRS> p{};
    int k=0;
    for(int i=0;i<8;i++) for(int j=i+1;j<8;j++) p[k++]={i,j};
    return p;
}
const auto PAIR=pairlist();

void features(const int *a,const int *b,int n,int sign,int &base,Terms &out) {
    base=0;
    int count[PAIRS][3]{};
    for(int t=0;t<n;t++) {
        base+=__builtin_popcount(unsigned(a[t]))-__builtin_popcount(unsigned(b[t]));
        for(int k=0;k<PAIRS;k++) {
            const auto [i,j]=PAIR[k];
            auto delta=[&](int s,int x,int y) {
                return (((a[s]>>x)&(a[t]>>y))&1)-(((b[s]>>x)&(b[t]>>y))&1);
            };
            count[k][0]+=delta(t,i,j);
            if(t) {
                count[k][1]+=delta(t-1,i,j);
                count[k][2]+=delta(t-1,j,i);
            }
        }
    }
    base*=sign;
    for(int k=0;k<PAIRS;k++) for(int j=0;j<3;j++) {
        int v=count[k][j]*sign;
        out[k*6+2*j]=-v;
        out[k*6+2*j+1]=v;
    }
}

struct Condition {
    int base;
    Terms gains;
    alignas(64) std::array<Bits,HEIGHT> allowed{};
    std::array<int,HEIGHT> size{};
};
struct Restriction {
    int size;
    const U64 *bits;
    bool operator<(const Restriction &b) const {return size<b.size;}
};

struct Inverse {
    int n;
    std::vector<Condition> row;
    std::vector<Triple> left,late;
    alignas(64) std::array<Bits,PAIRS> free{};
    std::array<int,PAIRS> before{};
    Count c;
    std::mt19937_64 rng{72264591};

    explicit Inverse(int count): n(count),row(count) {}

    void triples() {
        left.reserve(LEFT);
        late.reserve(RIGHT);
        for(int k=0;k<PAIRS;k++) {
            before[k]=int(left.size());
            for(int j=1;j<k;j++) for(int i=0;i<j;i++) {
                for(int d=0;d<2;d++) {
                    int a=d?2:0, b=d?6:2;
                    for(int u=a;u<b;u++) for(int v=a;v<b;v++) for(int w=a;w<b;w++)
                        (d?late:left).push_back({static_cast<unsigned char>(6*i+u),
                            static_cast<unsigned char>(6*j+v),static_cast<unsigned char>(6*k+w)});
                }
            }
        }
        if(left.size()!=LEFT || late.size()!=RIGHT) throw std::logic_error("triples");
        for(auto &f:free) f.fill(~U64(0));
        for(int j=0;j<LEFT;j++)
            for(int k:left[j]) free[k/6][j/64]&=~(U64(1)<<(j%64));
    }

    void index(const int *input) {
        triples();
        for(auto &r:row) {
            int sign=input[10]?1:-1;
            features(input,input+5,5,sign,r.base,r.gains);
            // A tie is a win. A loss needs a strict negative raw difference.
            if(sign<0) --r.base;
            input+=11;
            for(int j=0;j<LEFT;j++) {
                auto t=left[j];
                int y=r.gains[t[0]]+r.gains[t[1]]+r.gains[t[2]]+15;
                r.allowed[y][j/64]|=U64(1)<<(j%64);
                ++r.size[y];
            }
            c.left_terms+=LEFT;
            for(int j=HEIGHT-2;j>=0;j--) {
                for(int q=0;q<WORDS;q++) r.allowed[j][q]|=r.allowed[j+1][q];
                r.size[j]+=r.size[j+1];
                c.masks+=WORDS;
            }
        }
    }

    int eligible(const Triple &r,bool delayed,Bits *result) {
        // Direct triples concatenate in increasing pair order. For delayed
        // candidates the two triples must use disjoint unordered pairs.
        int x=r[0]/6, y=r[1]/6, z=r[2]/6;
        const int length=delayed?LEFT:before[x];
        if(!length) return 0;
        Restriction filters[M];
        int used=0;
        for(const auto &v:row) {
            ++c.bounds;
            int bound=15-v.base-v.gains[r[0]]-v.gains[r[1]]-v.gains[r[2]];
            if(bound<=0) continue;
            if(bound>=HEIGHT || !v.size[bound]) {++c.rejects; return 0;}
            if(v.size[bound]<LEFT) {
                filters[used]={v.size[bound]*(M+1)+used,v.allowed[bound].data()};
                ++used;
            }
        }
        std::sort(filters,filters+used);
        int count=0, words=(length+63)/64;
        c.tested_words+=words;
        int k=0;
#if defined(__AVX512F__) && defined(__AVX512VPOPCNTDQ__)
        __m512i total=_mm512_setzero_si512();
        for(;k+8<=length/64;k+=8) {
            __m512i active=_mm512_set1_epi64(-1);
            int j=0;
            while(j<used && _mm512_test_epi64_mask(active,active)) {
                active=_mm512_and_si512(active,_mm512_loadu_si512(filters[j++].bits+k));
            }
            c.mask_ands+=8*j;
            if(delayed && _mm512_test_epi64_mask(active,active)) {
                active=_mm512_and_si512(active,_mm512_loadu_si512(free[x].data()+k));
                active=_mm512_and_si512(active,_mm512_loadu_si512(free[y].data()+k));
                active=_mm512_and_si512(active,_mm512_loadu_si512(free[z].data()+k));
                c.disjoint_ands+=24;
            }
            total=_mm512_add_epi64(total,_mm512_popcnt_epi64(active));
            if(result) _mm512_storeu_si512(result->data()+k,active);
        }
        std::array<U64,8> lanes;
        _mm512_storeu_si512(lanes.data(),total);
        for(U64 x:lanes) count+=int(x);
#else
        // Same groups and work counters without vector instructions.
        for(;k+8<=length/64;k+=8) {
            std::array<U64,8> active;
            active.fill(~U64(0));
            U64 any=1;
            int j=0;
            while(j<used && any) {
                any=0;
                for(int s=0;s<8;s++) any|=(active[s]&=filters[j].bits[k+s]);
                ++j;
            }
            c.mask_ands+=8*j;
            if(delayed && any) {
                for(int s=0;s<8;s++)
                    active[s]&=free[x][k+s]&free[y][k+s]&free[z][k+s];
                c.disjoint_ands+=24;
            }
            for(int s=0;s<8;s++) {
                count+=__builtin_popcountll(active[s]);
                if(result) (*result)[k+s]=active[s];
            }
        }
#endif
        for(;k<words;k++) {
            U64 bits=~U64(0);
            int j=0;
            for(;bits && j<used;j++) bits&=filters[j].bits[k];
            c.mask_ands+=j;
            if(delayed && bits) {
                bits&=free[x][k]&free[y][k]&free[z][k];
                c.disjoint_ands+=3;
            }
            if(k==words-1 && length%64) bits&=(U64(1)<<(length%64))-1;
            count+=__builtin_popcountll(bits);
            if(result) (*result)[k]=bits;
        }
        c.popcounts+=words;
        return count;
    }

    std::vector<Graph> sample(bool delayed,int cap,bool replace) {
        const auto &right=delayed?late:left;
        std::vector<U64> cumulative;
        cumulative.reserve(right.size());
        U64 total=0;
        for(const auto &r:right) {
            total+=eligible(r,delayed,nullptr);
            cumulative.push_back(total);
        }
        (delayed?c.delayed:c.direct)=total;
        std::vector<U64> selected;
        auto random_rank=[&](U64 m) {
            U64 t;
            do {t=rng();} while(t<(-m)%m);
            return t%m;
        };
        if(replace && total) {
            for(int i=0;i<cap;i++) selected.push_back(random_rank(total));
            std::sort(selected.begin(),selected.end());
        } else {
            // Floyd's selection without replacement.
            std::set<U64> ranks;
            for(U64 j=total-std::min(total,U64(cap));j<total;j++)
                if(!ranks.insert(random_rank(j+1)).second) ranks.insert(j);
            selected.assign(ranks.begin(),ranks.end());
        }
        std::vector<Graph> bank;
        bank.reserve(selected.size());
        Bits work{};
        size_t last=right.size(),word=0;
        U64 prior=0;
        for(U64 rank:selected) {
            size_t j=std::upper_bound(cumulative.begin(),cumulative.end(),rank)-cumulative.begin();
            auto r=right[j];
            if(j!=last) {
                last=j;
                prior=j?cumulative[j-1]:0;
                ++c.recounts;
                if(eligible(r,delayed,&work)!=int(cumulative[j]-prior))
                    throw std::logic_error("reconstruction");
                word=0;
            }
            while(word<WORDS && prior+__builtin_popcountll(work[word])<=rank) {
                prior+=__builtin_popcountll(work[word++]);
                ++c.selectors;
            }
            if(word==WORDS) throw std::logic_error("index");
            U64 bits=work[word];
            for(U64 z=prior;z<rank;z++) bits&=bits-1;
            auto l=left[word*64+__builtin_ctzll(bits)];
            Graph g{};
            std::merge(l.begin(),l.end(),r.begin(),r.end(),g.begin());
            bank.push_back(g);
        }
        return bank;
    }


    std::string run(const int *rows,int cap,int design,int *out) {
        index(rows);
        auto graphs=sample(false,cap,design==0);
        auto more=sample(true,cap,design==0);
        size_t a=graphs.size(), b=more.size();
        graphs.insert(graphs.end(),more.begin(),more.end());
        // Uniform edge sets and signs, equal family mass, 20 masks and
        // eight orientations per delayed graph. Scale sample weights by ab.
        U64 w0=c.direct*160*std::max<size_t>(1,b);
        U64 w1=c.delayed*std::max<size_t>(1,a);
        U64 mass=w0*a+w1*b;
        std::vector<__uint128_t> agreement(a+b);
        std::vector<unsigned char> prediction(a+b);
        __uint128_t envelope=0;
        std::mt19937_64 plan(1729061);
        if(mass && graphs.size()>1) {
            for(int j=0;j<design;j++) {
                int schedule[20],base;
                for(int &step:schedule) step=int(plan()&255);
                Terms gains;
                features(schedule,schedule+10,10,1,base,gains);
                U64 positive=0;
                for(size_t i=0;i<graphs.size();i++) {
                    int score=base;
                    for(int code:graphs[i]) score+=gains[code];
                    prediction[i]=score>=0;
                    if(score>=0) positive+=(i<a?w0:w1);
                }
                for(size_t i=0;i<graphs.size();i++)
                    agreement[i]+=prediction[i]?positive:mass-positive;
                envelope+=std::max(positive,mass-positive);
                c.design_preds+=graphs.size();
            }
        }
        size_t pick=0;
        for(size_t i=0;i<graphs.size();i++) {
            if(agreement[i]>agreement[pick] ||
               (agreement[i]==agreement[pick] && graphs[i]<graphs[pick])) pick=i;
        }
        for(size_t i=0;i<graphs.size();i++) {
            if(agreement[i]==agreement[pick]) ++c.ties;
            for(int code:graphs[i]) *out++=code;
        }
        std::ostringstream report;
        report<<std::setprecision(16)<<"{";
        #define FIELD(z) report<<"\"" #z "\":"<<c.z<<","
        FIELD(direct); FIELD(delayed); FIELD(left_terms); FIELD(masks);
        FIELD(bounds); FIELD(rejects); FIELD(tested_words); FIELD(mask_ands);
        FIELD(disjoint_ands); FIELD(popcounts); FIELD(recounts); FIELD(selectors);
        FIELD(ties); FIELD(design_preds);
        #undef FIELD
        double denom=double(mass)*design;
        report<<"\"sample_direct\":"<<a<<",\"sample_delayed\":"<<b
              <<",\"recommended\":"<<pick
              <<",\"agreement\":"<<(design && graphs.size()>1?double(agreement[pick])/denom:double(bool(mass)))
              <<",\"vote_agreement\":"<<(design && graphs.size()>1?double(envelope)/denom:double(bool(mass)))<<"}";
        return report.str();
    }
};
}

extern "C" const char *duo_inverse(int n,const int *rows,int cap,int design,U64 seed,int *out) {
    thread_local std::string report;
    if(n<1 || n>M || cap<1 || cap>16384 || design<0 || design>8192)
        return nullptr;
    try {
        Inverse solver(n);
        solver.rng.seed(seed);
        report=solver.run(rows,cap,design,out);
        return report.c_str();
    } catch(...) {return nullptr;}
}
