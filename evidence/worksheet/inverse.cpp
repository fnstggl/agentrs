// Two-stage tree join, followed by exact counting on four terminal-test domains.
// g++ -std=c++17 -O3 -fPIC -shared inverse.cpp -o inverse.so
#include <algorithm>
#include <array>
#include <cstdint>
#include <set>
#include <vector>

namespace {
using U = std::uint64_t;
using I = std::int64_t;
using B = std::uint8_t;
constexpr U bit(unsigned k) { return U{1} << k; }
inline int pop(U x) { return __builtin_popcountll(x); }
inline int take(U &x) { int j=__builtin_ctzll(x); x&=x-1; return j; }
struct Rows { U m[4]; };
Rows part(const Rows &x, const Rows &test, bool pass) {
    Rows z;
    for(int i=0;i<4;++i) z.m[i]=x.m[i] & (pass ? test.m[i] : ~test.m[i]);
    return z;
}
int size(const Rows &x) {
    return pop(x.m[0])+pop(x.m[1])+pop(x.m[2])+pop(x.m[3]);
}
inline bool overlap(const Rows &x, const Rows &y) {
    return (x.m[0]&y.m[0])|(x.m[1]&y.m[1])|(x.m[2]&y.m[2])|(x.m[3]&y.m[3]);
}

// Möbius inversion over equalities among the four chosen test indices.
inline int triples(U a,U b,U c) {
    int x=pop(a), y=pop(b), z=pop(c);
    return x*y*z-pop(a&b)*z-pop(a&c)*y-pop(b&c)*x+2*pop(a&b&c);
}
inline int count(U a,U b,U c,U d) {
    int w=pop(a), x=pop(b), y=pop(c), z=pop(d);
    int ab=pop(a&b), ac=pop(a&c), ad=pop(a&d), bc=pop(b&c), bd=pop(b&d), cd=pop(c&d);
    int p=w*x*y*z-ab*y*z-ac*x*z-ad*x*y-bc*w*z-bd*w*y-cd*w*x;
    return p+ab*cd+ac*bd+ad*bc
           +2*(pop(a&b&c)*z+pop(a&b&d)*y+pop(a&c&d)*x+pop(b&c&d)*w)
           -6*pop(a&b&c&d);
}
struct Stump { U valid; B l,r,mask; };
struct Half { U a,b; B split; B leaves[4]; };
struct Block { U end,tests[4]; B tree[3],leaves[8]; };
using Bucket=std::array<std::vector<Half>,256>;
enum { ROWS, TRIALS, STUMPS, HALVES, JOINS, GROUPS, COUNT, STOP, RETAINED, UNRANK, FREE };
struct Law {
    Rows agree[56]{}, wrong[8]{}, all{};
    std::vector<Block> blocks;
    U total=0;
    I *stats;
    int law,limit;
    Law(int law, int limit, I *stats):stats(stats),law(law),limit(limit) {}
    void input(int n,const B *x,const B *y) {
        B past[8]={};
        for(int i=0;i<n;++i,x+=8) {
            if(i%8==0) std::fill(past,past+8,0);
            U m=bit(i%64);
            int k=i/64, t=0;
            bool trivial=true;
            for(int a=0;a<8;++a) {
                if(x[a]!=y[i]) { wrong[a].m[k]|=m; trivial=false; }
                for(int b=0;b<8;++b) if(a!=b) {
                    if(x[a]<(law?past[b]:x[b])) agree[t].m[k]|=m;
                    ++t;
                }
            }
            if(!trivial) all.m[k]|=m;
            for(int a=0;a<8;++a) if(x[a]) past[a]=x[a];
        }
        stats[ROWS]=size(all);
    }
    int stumps(const Rows &s, U tests, Stump *out) {
        // For each ordered pair of different leaf columns, collect the
        // individual tests routing every row to a source of the right value.
        U mask[8][8]={};
        stats[TRIALS]+=pop(tests);
        while(tests) {
            int t=take(tests);
            Rows a=part(s,agree[t],true), b=part(s,agree[t],false);
            unsigned left=0,right=0;
            for(int j=0;j<8;++j) {
                left|=unsigned(!overlap(a,wrong[j]))<<j;
                right|=unsigned(!overlap(b,wrong[j]))<<j;
            }
            while(left&&right) {
                int i=__builtin_ctz(left);
                left&=left-1;
                U rest=right&~bit(i);
                while(rest) mask[i][take(rest)]|=bit(t);
            }
        }
        int n=0;
        for(int i=0;i<8;++i) for(int j=0;j<8;++j) if(mask[i][j])
            out[n++]={mask[i][j],B(i),B(j),B(bit(i)|bit(j))};
        stats[STUMPS]+=n;
        return n;
    }
    void halves(int root,const Rows &s,Bucket &store) {
        for(int j=0;j<56;++j) if(j!=root) {
            U tests=(bit(56)-1)&~(bit(root)|bit(j));
            Rows yes=part(s,agree[j],true), no=part(s,agree[j],false);
            Stump a[56],b[56];
            int na,nb;
            if(size(yes)>=size(no)) {
                if(!(na=stumps(yes,tests,a))) continue;
                nb=stumps(no,tests,b);
            } else {
                if(!(nb=stumps(no,tests,b))) continue;
                na=stumps(yes,tests,a);
            }
            for(int u=0;u<na;++u) for(int v=0;v<nb;++v) {
                auto &p=a[u]; auto &q=b[v];
                if(!(p.mask&q.mask) && pop(p.valid|q.valid)>=2) {
                    store[p.mask|q.mask].push_back({p.valid,q.valid,B(j),{p.l,p.r,q.l,q.r}});
                    ++stats[HALVES];
                }
            }
        }
    }
    void search() {
        if(!stats[ROWS]) {
            total=40320;
            for(int i=0;i<7;++i) total*=56-i;
            stats[FREE]=1;
            return;
        }
        Bucket left,right;
        for(int root=0;root<56;++root) {
            for(auto &v:left) v.clear();
            for(auto &v:right) v.clear();
            halves(root,part(all,agree[root],true),left);
            halves(root,part(all,agree[root],false),right);
            for(int m=1;m<255;++m) for(auto &p:left[m]) for(auto &q:right[255^m]) {
                if(stats[JOINS]==limit) { stats[STOP]=1; return; }
                ++stats[JOINS];
                if(p.split==q.split) continue;
                U a=p.a&~bit(q.split), b=p.b&~bit(q.split);
                U c=q.a&~bit(p.split), d=q.b&~bit(p.split);
                if(!a||!b||!c||!d) continue;
                int n=count(a,b,c,d);
                if(!n) continue;
                total+=n;
                blocks.push_back({total,{a,b,c,d},{B(root),p.split,q.split},
                    {p.leaves[0],p.leaves[1],p.leaves[2],p.leaves[3],
                     q.leaves[0],q.leaves[1],q.leaves[2],q.leaves[3]}});
            }
        }
    }
    bool unrank(U k,B *out) {
        if(k>=total) return false;
        ++stats[RETAINED];
        *out++=law;
        if(stats[FREE]) {
            U avail=bit(56)-1;
            for(int i=0;i<15;++i) {
                if(i==7) avail=255;
                int n=pop(avail),at=k%n;
                k/=n;
                U options=avail;
                while(at--) take(options);
                int p=take(options);
                avail^=bit(p); *out++=p;
            }
            return k==0;
        }
        auto t=std::lower_bound(blocks.begin(),blocks.end(),k+1,
                                 [](const Block &b,U key){ return b.end<key; });
        if(t==blocks.end()) return false;
        if(t!=blocks.begin()) k-=(t-1)->end;
        std::copy(t->tree,t->tree+3,out);
        std::copy(t->leaves,t->leaves+8,out+7);
        U used=0;
        for(int j=0;j<4;++j) {
            U options=t->tests[j]&~used;
            bool ok=false;
            while(options) {
                ++stats[UNRANK];
                int v=take(options);
                U avail=~(used|bit(v));
                U c=t->tests[2]&avail,d=t->tests[3]&avail;
                U n=j==0?triples(t->tests[1]&avail,c,d):
                    j==1?pop(c)*pop(d)-pop(c&d):j==2?pop(d):1;
                if(k<n) {
                    out[j+3]=v;
                    used|=bit(v);
                    ok=true;
                    break;
                }
                k-=n;
            }
            if(!ok) return false;
        }
        return k==0;
    }
};
// Fixed pseudorandom stream. Rejection removes modulo bias.
U randbelow(U &state,U n) {
    for(;;) {
        U v=(state+=0x9e3779b97f4a7c15ULL);
        v=(v^(v>>30))*0xbf58476d1ce4e5b9ULL;
        v=(v^(v>>27))*0x94d049bb133111ebULL;
        v^=v>>31;
        if(v>=-n%n) return v%n;
    }
}
}

extern "C" int worksheet_join(int n,const B *x,const B *y,int limit,int budget,B *out,I *stats) {
    if(n<8||n%8||n>256||limit<1||limit>65536||budget<1||budget>500000) return -1;
    try {
        std::fill(stats,stats+22,0);
        Law work[]={{0,budget,stats},{1,budget,stats+11}};
        for(auto &s:work) {
            s.input(n,x,y);
            s.search();
            s.stats[GROUPS]=s.blocks.size();
            s.stats[COUNT]=s.total;
        }
        U total=work[0].total+work[1].total;
        U keep=std::min<U>(total,limit);
        U seed=2758387;
        // Floyd sampling of pooled ranks without replacement.
        std::set<U> sample;
        for(U j=total-keep;j<total;++j) {
            U k=randbelow(seed,j+1);
            if(!sample.insert(k).second) sample.insert(j);
        }
        std::vector<U> rank(sample.begin(),sample.end());
        for(U j=keep;j>1;--j) std::swap(rank[j-1],rank[randbelow(seed,j)]);
        for(U k:rank) {
            int h=k>=work[0].total;
            if(!work[h].unrank(k-(h?work[0].total:0),out)) return -2;
            out+=16;
        }
        return int(keep);
    } catch(...) { return -3; }
}
