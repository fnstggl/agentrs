// Independent proof by expanding one output cone, assigning all its parents.
// Enumerate only Relay and Lag. Unknown if the deterministic work cap fires.
#include <algorithm>
#include <array>
#include <bitset>
#include <cstdint>
using Set=std::bitset<220>;
using Word=uint32_t;
using Row=std::array<int,3>;
struct State {
    std::array<int,12> source,age;
    int remaining=4095;
};
struct Cone {
    Set allowed[12],one[220],agree[12][232],first[12];
    int rarity[12]{},length=0;
    long long steps=0;
    bool lag,limited=false;
    Row row[220];
    int *out;
    Cone(const Word *x,const Word *y,bool lag,int *out):lag(lag),out(out){
        Word z[232];
        int t=0;
        for(int i=0;i<12;i++){
            z[220+i]=x[i];
            for(int j=i+1;j<12;j++)for(int k=j+1;k<12;k++){
                row[t]={i,j,k};
                one[t].set(t);
                z[t]=(x[i]&x[j])|(x[k]&(x[i]^x[j]));
                for(int u=0;u<12;u++)if(u!=i&&u!=j&&u!=k)allowed[u].set(t);
                t++;
            }
        }
        for(int i=0;i<12;i++){
            for(int u=0;u<232;u++)for(int v=0;v<220;v++)
                if(!( (z[u]^y[i]) & (z[v]^y[i]) ))agree[i][u].set(v);
            for(int u=lag?220:0;u<(lag?232:220);u++){
                if(lag&&u==220+i)continue;
                auto a=agree[i][u];
                for(auto v=a._Find_first();v<220;v=a._Find_next(v)){
                    int count=(agree[i][v]&a).count();
                    if(count&&!lag)first[i].set(u);
                    rarity[i]+=count;
                }
            }
        }
    }
    Set domain(const State &s,int slot){
        int t=s.source[slot];
        return t==-1 ? allowed[slot] : one[t];
    }
    void visit(State s) {
        if(++steps>4000000){limited=true;return;}
        if(!s.remaining) {
            for(int i=0;i<12;i++){
                auto a=row[s.source[i]];
                int j=s.age[i];
                *out++=a[j];
                *out++=std::min(a[(j+1)%3],a[(j+2)%3]);
                *out++=std::max(a[(j+1)%3],a[(j+2)%3]);
            }
            if(++length==2048)limited=true;
            return;
        }
        int k=-1,priority=-1;
        for(int i=0;i<12;i++)if(s.remaining>>i&1){
            int r=0;
            if(s.source[i]!=-1){
                r=1;
                for(int h:row[s.source[i]])r+=s.source[h]!=-1;
            }
            if(r>priority||(r==priority&&rarity[i]<rarity[k])){priority=r;k=i;}
        }
        s.remaining^=1<<k;
        Set choices=domain(s,k);
        for(auto t=choices._Find_first();t<220;t=choices._Find_next(t)){
            s.source[k]=t;
            for(int j=0;j<=(lag?2:0);j++){
                s.age[k]=j;
                int a=row[t][j],b=row[t][(j+1)%3],c=row[t][(j+2)%3];
                if(!lag&&s.source[a]<0&&s.source[b]>=0)std::swap(a,b);
                if(!lag&&s.source[a]<0&&s.source[c]>=0)std::swap(a,c);
                if(s.source[b]<0&&s.source[c]>=0)std::swap(b,c);
                Set ca=lag?Set():domain(s,a)&first[k],cb=domain(s,b),cc=domain(s,c);
                for(auto u=lag?size_t(220+a):ca._Find_first();u<(lag?232:220);
                    u=lag?232:ca._Find_next(u)){
                    auto vs=cb&agree[k][u],cs=cc&agree[k][u];
                    if(!cs.any())continue;
                    for(auto v=vs._Find_first();v<220;v=vs._Find_next(v)){
                        auto ws=cs&agree[k][v];
                        for(auto w=ws._Find_first();w<220;w=ws._Find_next(w)){
                            State next=s;
                            if(!lag)next.source[a]=u;
                            next.source[b]=v;
                            next.source[c]=w;
                            visit(next);
                            if(limited)return;
                        }
                    }
                }
            }
        }
    }
};
extern "C" int expand(const Word* x,const Word* y,int mode,int *out,long long *steps){
    Cone c(x,y,mode==3,out);
    State root{};
    root.source.fill(-1);
    c.visit(root);
    *steps=c.steps;
    return c.limited?-1:c.length;
}
