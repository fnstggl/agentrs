// Independent opening inverse. Seven repeated permutations, no program caps.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>

using Wave = std::array<uint8_t,8>;
using Block = std::array<Wave,7>;
using Stage = Wave;   // Oriented pairs in order of increasing smaller endpoint.
struct Suffix { uint16_t c,d; };

static bool sorted_at(const Wave& y,const Stage& s) {
    for(int i=0;i<8;i+=2) if(y[s[i]]>=y[s[i+1]]) return false;
    return true;
}
static Wave project(Wave w,const Stage& s) {
    for(int k=0;k<8;k+=2) {
        int i=s[k],j=s[k+1];
        uint8_t u=w[i],v=w[j];
        w[i]=std::min(u,v); w[j]=std::max(u,v);
    }
    return w;
}
static Wave predecessor(Wave w,const Stage& s,int mask) {
    for(int j=0;j<4;++j) if(mask>>j&1) std::swap(w[s[2*j]],w[s[2*j+1]]);
    return w;
}
static int rank8(const Wave& w) {
    int rank=0,remaining=255;
    for(int i=0;i<8;++i) {
        int b=1<<w[i];
        rank=rank*(8-i)+__builtin_popcount(remaining&(b-1));
        remaining^=b;
    }
    return rank;
}
static uint32_t code(const Stage& s) {
    uint32_t v=0;
    for(int k=0;k<8;k+=2) {
        int a=s[k],b=s[k+1];
        v|=uint32_t(b)<<(4*a);
        v|=uint32_t(a+8)<<(4*b);
    }
    return v;
}
int main() {
    Wave order{0,1,2,3,4,5,6,7};
    std::vector<Stage> all;
    do {
        bool use=true;
        for(int j=2;j<8;j+=2) use&=std::min(order[j-2],order[j-1])<std::min(order[j],order[j+1]);
        if(use) all.push_back(order);
    } while(std::next_permutation(order.begin(),order.end()));
    assert(all.size()==1680);
    Block x{},y{};
    for(int r=0;r<7;++r) for(Wave* wave:{&x[r],&y[r]}) {
        for(auto &v:*wave) {
            int z;
            if(!(std::cin>>z) || z<0 || z>=8) return 1;
            v=z;
        }
        Wave a=*wave;
        std::sort(a.begin(),a.end());
        if(a!=order) return 1;
    }
    // For each of three independent rows, invert two complete matchings.
    // Any permutation sorting to a given output swaps an arbitrary subset
    // of its four disjoint pairs before the comparator.
    std::vector<std::vector<Suffix>> index[3];
    for(auto &v:index) v.resize(40320);
    for(int d=0;d<1680;++d) {
        bool viable=true;
        for(const auto &q:y) if(!sorted_at(q,all[d])) viable=false;
        if(!viable) continue;
        for(int r=0;r<3;++r) for(int md=0;md<16;++md) {
            Wave three=predecessor(y[r],all[d],md);
            for(int c=0;c<1680;++c) if(sorted_at(three,all[c])) {
                for(int mc=0;mc<16;++mc) {
                    Wave two=predecessor(three,all[c],mc);
                    index[r][rank8(two)].push_back({uint16_t(c),uint16_t(d)});
                }
            }
        }
    }
    // Exhaust every ordered pair of stages. Choose the shortest reverse
    // list and check all other rows by straight evaluation of both stages.
    for(const auto &a:all) {
        Block one;
        for(int r=0;r<7;++r) one[r]=project(x[r],a);
        for(const auto &b:all) {
            Block two;
            int pick=-1;
            const std::vector<Suffix>* options=nullptr;
            for(int r=0;r<3;++r) {
                two[r]=project(one[r],b);
                auto &v=index[r][rank8(two[r])];
                if(!options || v.size()<options->size()) {pick=r; options=&v;}
                if(!options->size()) break;
            }
            if(!options->size()) continue;
            for(int r=3;r<7;++r) two[r]=project(one[r],b);
            for(auto e:*options) {
                bool accept=true;
                for(int r=0;r<7;++r) if(r!=pick &&
                      project(project(two[r],all[e.c]),all[e.d])!=y[r]) {accept=false; break;}
                if(accept) std::cout<<code(a)<<' '<<code(b)<<' '<<code(all[e.c])<<' '<<code(all[e.d])<<'\n';
            }
        }
    }
}
