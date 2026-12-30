// One candidate at a time. Gray steps toggle whole sets of words.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using Mask = std::uint64_t;
int count(Mask x) { return __builtin_popcountll(x); }
int atom(int x) { return __builtin_ctz(unsigned(x)); }
int bit(int code, int pos) { return (code >> pos) & 1; }
int next_value() {
    int n;
    if (!(std::cin >> n)) throw std::runtime_error("truncated input");
    return n;
}
int read(int low, int high) {
    int n=next_value();
    if(n<low || n>high) throw std::runtime_error("input range");
    return n;
}
struct Column {
    Mask train=0, target=0;
    void flip(int i) {
        if (i<32) train ^= Mask(1)<<i;
        else target ^= Mask(1)<<(i-32);
    }
    void update(Column x) {train^=x.train; target^=x.target;}
};
struct Bin {
    Mask pos=0, neg=0;
    int yes=0,no=0;
    Bin restricted(Mask group, Mask yes_bits) const {
        Mask p=group&yes_bits, q=group&~yes_bits;
        return {p,q,count(p),count(q)};
    }
    void predict(Mask which,bool fallback,bool &low,bool &high) const {
        int a=count(which&pos), b=count(which&neg);
        high=(a+b ? a>b : fallback);
        low=(a+b<yes+no ? yes-a>no-b : fallback);
    }
};
struct Best {
    int high=-1,first=0,mass=0;
    void add(int score, int code) {
        if(score>high) {high=score;first=code;mass=1;}
        else if(score==high) {first=std::min(first,code);++mass;}
    }
};
using Graph=std::array<int,12>;

// Test reachable destinations only. State zero is a destination only
// after at least one transition has returned to it.
bool preserves(const Graph& g, int code, int bad) {
    int queue=1, visited=0;
    while(queue) {
        int v=atom(queue);
        queue &= queue-1;
        visited |= 1<<v;
        for(int j=0;j<3;++j) {
            int i=3*(v/2)+j;
            int w=2*g[i]+bit(code,2*i+v%2);
            if(bit(bad,w)) return false;
            if(!bit(visited,w)) queue |= 1<<w;
        }
    }
    return true;
}

void evaluate() {
    int s=read(1,4), m=3*s, n=1<<m;
    Graph g{};
    for(int i=0;i<m;++i) g[i]=read(0,s-1);
    std::array<std::vector<int>,96> edges;
    Column labels;
    std::array<Column,4> end{};
    for(int i=0;i<96;++i) {
        int len=read(1,16),z=0;
        for(int j=0;j<len;++j) {
            int k=3*z+read(0,2);
            edges[i].push_back(k);
            z=g[k];
        }
        if(read(0,1)) labels.flip(i);
        end[z].flip(i);
    }
    const bool f16=count(labels.train&65535)>8, f32=count(labels.train)>16;
    std::array<Bin,4> paid16{}, paid32{}, judge{};
    int parent=0;
    for(int z=0;z<s;++z) {
        paid16[z]=Bin{}.restricted(end[z].train&65535,labels.train);
        paid32[z]=Bin{}.restricted(end[z].train,labels.train);
        judge[z]=Bin{}.restricted(end[z].target,labels.target);
        auto a=paid16[z];
        if(a.yes+a.no ? a.yes>a.no : f16) parent|=3<<(2*z);
    }
    std::array<Best,5> best{};
    int legal=0,attempts=0;
    std::array<int,5> edge_best{};
    for(int carry=0;carry<n;++carry) {
        // Per edge b' = c XOR (carry AND b). Unroll backwards through
        // the first zero carry, retaining repeated occurrences modulo two.
        std::array<Column,12> coeff{};
        for(int i=0;i<96;++i) {
            const auto& w=edges[i];
            for(auto it=w.rbegin();it!=w.rend();++it) {
                coeff[*it].flip(i);
                if(!bit(carry,*it)) break;
            }
        }
        int code=0;
        for(int j=0;j<m;++j) code |= bit(carry,j)<<(2*j+1);
        Column acc;
        for(int k=0;k<n;++k) {
            if(k) {
                int j=atom(k);
                acc.update(coeff[j]);
                code ^= 3<<(2*j);
            }
            ++attempts;
            int early=0,late=0,free=0,emission=0;
            for(int z=0;z<s;++z) {
                bool a,b,c,d;
                paid16[z].predict(acc.train,f16,a,b);
                paid32[z].predict(acc.train,f32,c,d);
                emission |= (int(a)+2*int(b))<<(2*z);
                auto row=judge[z];
                int hp=count(acc.target&row.pos), hn=count(acc.target&row.neg);
                int lp=row.yes-hp, ln=row.no-hn;
                early+=(a?lp:ln)+(b?hp:hn);
                late+=(c?lp:ln)+(d?hp:hn);
                free+=std::max(hp,hn)+std::max(lp,ln);
            }
            best[0].add(early,code);
            best[1].add(late,code);
            best[2].add(early+late,code);
            if(emission==parent || preserves(g,code,emission^parent)) {
                ++legal;
                best[3].add(late,code);
            }
            best[4].add(free,code);
        }
        if(carry==0) for(int j=0;j<5;++j) edge_best[j]=best[j].high;
    }
    std::cout<<attempts<<' '<<legal;
    for(auto b:best) std::cout<<' '<<b.high<<' '<<b.first<<' '<<b.mass;
    for(int v:edge_best) std::cout<<' '<<v;
    std::cout<<'\n';
}
}
int main() {
    int n=read(1,4096);
    for(int i=0;i<n;++i) evaluate();
    std::string extra;
    if(std::cin>>extra) return 2;
}
