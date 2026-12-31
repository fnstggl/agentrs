// Prefix pruning over at most four non-basis displacements, no learned state.
#include <array>
#include <cstdint>
#include <algorithm>
using U=std::uint64_t;
using W=std::uint32_t;
using B=std::uint8_t;
using Script=std::array<B,32>;
using Code=std::array<B,6>;
namespace {
struct Table {
    B pos[49][49];
    Table(){
        for(int a=0;a<49;++a)for(int b=0;b<49;++b)
            pos[a][b]=7*((a/7+b/7)%7)+(a%7+b%7)%7;
    }
};
const Table tile;
constexpr U allowed=((U(1)<<49)-1)^1^2^128;
inline W simulate(const Script &w,const Code &c,bool toggle){
    U marks=1;
    W out=0;
    int pos=0;
    for(int j=0;j<32;++j){
        pos=tile.pos[pos][c[w[j]]];
        out|=W((marks>>pos)&1)<<j;
        if(toggle)marks^=U(1)<<pos;else marks|=U(1)<<pos;
    }
    return out;
}
struct Pass{
    bool toggle;
    int width,cap,n=0;
    W reply;
    Script w{};
    Code c{1,7};
    B *out;
    U *counts;
    void visit(U mask,int pos,int t,U remaining){
        ++counts[0];
        while(t<32){
            int k=w[t];
            if(c[k]==0){
                for(U pool=remaining;pool;pool&=pool-1){
                    ++counts[1];
                    int d=__builtin_ctzll(pool);
                    c[k]=d;
                    visit(mask,pos,t,remaining^(U(1)<<d));
                }
                c[k]=0;
                return;
            }
            ++counts[2];
            pos=tile.pos[pos][c[k]];
            if(((mask>>pos)^(reply>>t))&1){++counts[3];return;}
            if(toggle)mask^=U(1)<<pos;else mask|=U(1)<<pos;
            ++t;
        }
        if(n<cap)std::copy(c.begin()+2,c.begin()+width+2,out+n*width);
        ++n;
    }
};
}
extern "C" int filter(const B *word,int width,W reply,int toggle,B *out,int cap,U *counts){
    if(width<1||width>4||cap<1)return -1;
    Pass x;
    x.toggle=toggle;x.width=width;x.reply=reply;x.out=out;x.cap=cap;x.counts=counts;
    std::copy(word,word+32,x.w.begin());
    for(B q:x.w)if(q>=2+width)return -1;
    for(B q=2;q<2+width;++q)
        if(std::find(x.w.begin(),x.w.end(),q)==x.w.end())return -1;
    x.visit(1,0,0,allowed);
    return x.n;
}
