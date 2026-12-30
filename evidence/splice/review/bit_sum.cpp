// Tiny aggregate posterior oracle. Receives observations and unlabelled words,
// no condition or source parameters. No candidate program leaves this process.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

using Count=std::uint64_t;
using Table=std::array<unsigned char,12>;
using Word=std::vector<unsigned char>;
constexpr int A=3;
void check(bool x) { if(!x) throw std::runtime_error("fixture"); }
Count powi(int base,int n) {
    Count r=1;
    while(n-- > 0) r*=base;
    return r;
}

Count labels(int s,int r) {
    // Distinct names for r-1 additional states. All unreachable rows are free.
    Count w=powi(s,3*(s-r));
    for(int j=1;j<r;++j) w*=s-j;
    return w;
}

std::vector<Table> catalog(int r) {
    // Read row-major transition digits. Require first discoveries to be
    // numbered 1,2,... and every row reached before it is scanned.
    std::vector<Table> result;
    for(Count id=0; id<powi(r,A*r); ++id) {
        Table t{};
        int reached=1, i=0;
        Count n=id;
        while(i<A*reached) {
            int v=n%r;
            if(v>reached) break;
            reached+=v==reached;
            t[i++]=v;
            n/=r;
        }
        if(i==A*r) result.push_back(t);
    }
    return result;
}

int endpoint(const Table &t,const Word &q) {
    int v=0;
    for(int x:q) v=t[A*v+x];
    return v;
}

struct Bin {
    Count mass=0;
    std::array<Count,64> yes{};
};

int main() {
    std::array<std::vector<Table>,5> tables;
    for(int r=1;r<=4;++r) tables[r]=catalog(r);
    for(int s:{3,4}) {
        Count n=0;
        for(int r=1;r<=s;++r) n+=tables[r].size()*labels(s,r);
        check(n==powi(s,A*s));
    }
    int paid=0,cases=0;
    check(bool(std::cin>>paid) && (paid==16 || paid==32));
    check(bool(std::cin>>cases) && cases>=1 && cases<=128);
    for(int trial=0;trial<cases;++trial) {
        std::array<Word,96> words;
        std::array<int,32> obs{};
        for(int i=0;i<paid+64;++i) {
            int len;
            check(bool(std::cin>>len) && len>=1 && len<=14);
            while(len-- > 0) {
                int x;
                check(bool(std::cin>>x) && x>=0 && x<3);
                words[i].push_back(x);
            }
            if(i<paid) check(bool(std::cin>>obs[i]) && (obs[i]==0 || obs[i]==1));
        }
        Bin result[2];
        Count constant[2]{};
        for(int r=1;r<=4;++r) for(auto &t:tables[r]) {
            int known=0,ones=0;
            for(int i=0;i<paid;++i) {
                int flag=1<<endpoint(t,words[i]);
                if((known&flag) && bool(ones&flag)!=obs[i]) break;
                known|=flag;
                if(obs[i]) ones|=flag;
                if(i+1<paid) continue;
                for(int s=std::max(3,r);s<=4;++s) {
                    auto weight=labels(s,r)*powi(2,s-__builtin_popcount(known));
                    auto &cell=result[s-3];
                    cell.mass+=weight;
                    if(known==(1<<r)-1 && (!ones || known==ones)) {
                        if(ones) constant[s-3]+=weight;
                        continue;
                    }
                    for(int j=0;j<64;++j) {
                        int f=1<<endpoint(t,words[paid+j]);
                        if(!(known&f)) cell.yes[j]+=weight/2;
                        else if(ones&f) cell.yes[j]+=weight;
                    }
                }
            }
        }
        for(int j=0;j<2;++j) {
            auto &b=result[j];
            std::cout<<b.mass;
            for(auto x:b.yes) {
                Count a=x+constant[j];
                check(a<=b.mass);
                std::cout<<' '<<a;
            }
            std::cout<<'\n';
        }
    }
}
