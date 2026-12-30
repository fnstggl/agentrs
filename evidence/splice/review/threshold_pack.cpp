// Exact conditional scores using joint reply patterns only.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
constexpr int L = 16, G = 64, End = 1 << L;
using Row = std::array<int,G>;
using Mask = std::uint64_t;
struct World {
    int later, count;
    Row signed_goal{};
};
void require(bool x) {
    if (!x) throw std::runtime_error("invalid finite support");
}
void improve(Row &dest, const Row &candidate) {
    for(int g=0;g<G;++g) dest[g]=std::max(dest[g],candidate[g]);
}
int total(const Row &v) {
    int n=0;
    for (int h:v) n+=h;
    return n;
}
void case_scores(int ones, int lines) {
    require(ones >= 0 && ones <= L && lines>0);
    std::vector<World> worlds;
    std::vector<int> where(End,-1);
    Row zero{},fallback{};
    int weight=0;
    while (lines--) {
        int later,n; Mask goal;
        require(bool(std::cin>>later>>goal>>n) && n>0 && later>=0 && later<End);
        if (where[later]<0) {
            where[later]=int(worlds.size());
            worlds.push_back(World{later,0,{}});
        }
        World &v=worlds[where[later]];
        v.count+=n;
        weight+=n;
        bool global=(ones+__builtin_popcount(later)>L);
        for (int g=0;g<G;++g) {
            bool y=((goal>>g)&1);
            zero[g]+=n*(!y);
            fallback[g]+=n*(y==global);
            v.signed_goal[g]+=(y ? n : -n);
        }
    }
    require(weight<=157464);
    Row live{};
    for (const auto &w:worlds) for(int g=0;g<G;++g)
        live[g]+=(w.count+std::abs(w.signed_goal[g]))/2;
    int vote=total(live);
    Row any=zero, base=fallback;
    for (int g=0;g<G;++g) {
        any[g]=std::max(any[g],weight-zero[g]);
        if (ones<L) base[g]=std::max(base[g],zero[g]);
        if (ones>0) base[g]=std::max(base[g],weight-zero[g]);
    }
    const int center=total(any);
    std::vector<Row> best(End);
    best[0]=base;
    // Visit every tail by its FIRST INCLUDED number of positive replies.
    // For a nonempty subset with m positions and signed early count c,
    // 2*j + c - m > 0 iff j >= floor((m-c)/2)+1.
    auto enumerate = [&](int s, auto score) {
        int m=__builtin_popcount(s);
        Row bin[L+1]{};
        for (const auto &v:worlds) {
            int j=__builtin_popcount(s & v.later);
            for (int g=0;g<G;++g) bin[j][g]+=v.signed_goal[g];
        }
        Row hit=zero;
        for (int t=m+1;t>=0;--t) {
            if(t<=m) for (int g=0;g<G;++g) hit[g]+=bin[t][g];
            bool feasible=(m-2*t+1 <= ones && m-2*t+2 >= ones-L);
            score(hit,feasible);
        }
    };
    for (int s=1;s<End;++s) {
        enumerate(s,[&](const Row &hit, bool feasible) {
            improve(any,hit);
            if (feasible) improve(best[s],hit);
        });
    }
    // Subset maximum transform. best[s] includes base and all feasible
    // classifiers supported on submasks of s.
    for(int bit=1; bit<End; bit*=2) for(int s=0; s<End; ++s)
        if (s&bit) improve(best[s],best[s^bit]);
    Row floor=base;
    for (int s=0;s<End/2;++s) {
        const Row &a=best[s], &b=best[End-1-s];
        for (int g=0;g<G;++g) floor[g]=std::max(floor[g],std::min(a[g],b[g]));
    }
    // If two classifiers exceed a goal's floor, their masks intersect.
    // Score the best common threshold at every nonempty mask, then partition.
    std::vector<int> gain(End), pack(End);
    for (int s=1;s<End;++s) {
        if (best[s]!=base) enumerate(s,[&](const Row &hit,bool feasible) {
            if (feasible) {
                int plus=0;
                for (int g=0;g<G;++g) plus+=std::max(0,hit[g]-floor[g]);
                gain[s]=std::max(gain[s],plus);
            }
        });
        int pivot=s & -s;
        int rest=s-pivot;
        int top=gain[s];
        for (int a=rest; a; a=(a-1)&rest)
            top=std::max(top,pack[a]+gain[s^a]);
        pack[s]=top;
    }
    int disjoint=total(floor)+pack.back();
    require(disjoint<=total(best.back()) && total(best.back())<=total(any) && total(any)<=vote);
    int strict=0;
    for(int g=0;g<G;++g) strict+=(any[g]<live[g]);
    std::cout<<weight<<' '<<worlds.size()<<' '<<center<<' '<<disjoint<<' '
             <<total(best.back())<<' '<<total(any)<<' '<<vote<<' '<<strict<<'\n';
}
}

int main(){
    int ones,lines;
    while(std::cin>>ones>>lines) case_scores(ones,lines);
}
