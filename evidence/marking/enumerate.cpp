// Exact ordered assignments indexed by output column. Independent of goal inputs.
#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
#include <vector>
using U = uint64_t;
using Bits = std::array<U,4>;
constexpr U step_mask=0xfefefefefefefefeULL;

// Expand any prior start through zero or more nonblocking lines. Bytes are orders.
static inline U before(U start, U block){
    U gate=(~block)&step_mask;
    start |= gate&(start<<1);
    gate &= gate<<1;
    start |= gate&(start<<2);
    gate &= gate<<2;
    start |= gate&(start<<4);
    return (start<<1)&step_mask;
}
struct Piece { unsigned id,used; Bits onset,stop,prior; };

extern "C" int marking_scan(int orders,const uint16_t* input,const uint8_t* bits,
                            U* counts,U* first,U* result,int cap){
    if(orders<1 || orders>32 || cap<1) return -1;
    const int len=(orders+7)/8;
    Bits y{},field[12]{};
    for(int t=0;t<8*orders;++t){
        if(input[t]>=4096 || bits[t]>1) return -2;
        U pos=U(1)<<(t%64);
        if(bits[t]) y[t/64]|=pos;
        for(int j=0;j<12;++j) if((input[t]>>j)&1) field[j][t/64]|=pos;
    }
    std::vector<Piece> parts;
    for(unsigned id=0;id<0xbbbbu+1;++id){
        unsigned a=id>>12,b=(id>>8)&15,c=(id>>4)&15,d=id&15;
        if(b>=12 || c>=12 || d>=12) continue;
        unsigned used=(1u<<a)|(1u<<b)|(1u<<c)|(1u<<d);
        if(__builtin_popcount(used)!=4) continue;
        Piece p{id,used,{},{},{}};
        for(int t=0;t<len;++t){
            p.onset[t]=field[a][t]&~field[b][t];
            p.stop[t]=field[c][t]&~field[d][t];
            p.prior[t]=before(p.onset[t],p.stop[t]);
        }
        parts.push_back(p);
    }
    int n=0;
    *first=~U(0);
    std::mt19937_64 rng(751813);
    auto accept=[&](int law,unsigned a,unsigned b,int j){
        U code=(U(law)<<36)|(U(a)<<20)|(U(b)<<4)|U(j);
        counts[12*law+j]++;
        *first=std::min(*first,code);
        ++n;
        int pos=n<=cap?n-1:std::uniform_int_distribution<int>(0,n-1)(rng);
        if(pos<cap)result[pos]=code;
    };
    for(int j=0;j<12;++j){
        bool ok=true;
        for(int t=0;t<len;++t) if(y[t]&~field[j][t]) ok=false;
        if(!ok)continue;
        // Every mark has a live C-D span, even if C also required another condition.
        std::vector<const Piece*> tails;
        for(auto& b:parts){
            if(b.used&(1<<j)) continue;
            bool any=false;
            for(int t=0;t<len;++t) any|=(y[t]&~b.prior[t])!=0;
            if(!any) tails.push_back(&b);
        }
        for(auto& a:parts){
            if(a.used&(1<<j))continue;
            bool overlap=true;
            for(int t=0;t<len;++t) if(y[t]&~a.prior[t]) overlap=false;
            for(auto q:tails){
                const auto& b=*q;
                if(a.used&b.used)continue;
                bool match=true;
                for(int t=0;t<len;++t)
                    if((before(b.onset[t]&a.prior[t],b.stop[t])&field[j][t])!=y[t]){
                        match=false;break;
                    }
                if(match)accept(0,a.id,b.id,j);
                if(!overlap)continue;
                match=true;
                for(int t=0;t<len;++t)
                    if((a.prior[t]&b.prior[t]&field[j][t])!=y[t]){match=false;break;}
                if(match)accept(1,a.id,b.id,j);
            }
        }
    }
    std::sort(result,result+std::min(cap,n));
    return n;
}
