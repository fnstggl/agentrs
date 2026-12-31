// Packing a finite family of four-point signed constraints.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>

#include <cstdio>
#include <vector>
using U=uint32_t;
using V=uint64_t;
constexpr int bits=24;
constexpr U potential=1u<<bits;

using Group=std::array<int,4>;
U rng=407031;
static U draw(U n) {
    rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;
    return (V(rng)*n)>>32;
}
static U edge(int a,int b){return 24*std::min(a,b)+std::max(a,b);}
// A separate scalar check on every accepted rectangle. No packed shifts.
static int value(U x){
    U v=(x>>18)&7;
    for(int k=0;k<18;k+=6){
        U self=0,right=0;
        for(int i=0;i<3;i++){
            if(x>>(k+2*i)&1) self|=1<<i;
            if(x>>(k+2*i+1)&1) right|=1<<i;
        }
        U active=right&v;
        v=(v&self)|((active<<1)&7)|(active>>2);
    }
    return (v&(x>>21))!=0;
}

struct Proof {
    V f[potential/64]{};
    uint16_t capacity[potential]{};
    int loads[24*24*2]{};
    V used=0, rectangles=0, load=0;
    Proof(){
        U next[8][64]{};
        for(int v=0;v<8;v++)for(int m=0;m<64;m++)
            for(int i=0;i<6;i++)if((v>>(i/2))&(m>>i)&1)
                next[v][m]|=1<<((i/2+(i&1))%3);
        V mass=0;
        for(U x=0;x<potential;x++) {
            // Eighteen interior contacts and three incoming/outgoing pairs.
            U a=(x>>18)&7,b=x>>21;
            U v=a;
            for(int k=0;k<18;k+=6)v=next[v][(x>>k)&63];
            if(v&b)f[x>>6]|=V(1)<<(x%64);
            int w=1;
            for(U t=x>>18;t;t&=t-1)w*=3;
            capacity[x]=w;
            mass+=w;
        }
        assert(mass==(V(1)<<30));
    }
    static V flip(V x,U k){
        constexpr V m[]={0x5555555555555555ULL,0x3333333333333333ULL,
                         0x0f0f0f0f0f0f0f0fULL,0x00ff00ff00ff00ffULL,0x0000ffff0000ffffULL,
                         0x00000000ffffffffULL};
        while(k){
            int j=__builtin_ctz(k);
            int b=1<<j;
            x=((x&m[j])<<b)|((x>>b)&m[j]);
            k&=k-1;
        }
        return x;
    }
    // Trade four corners x, x^a, x^b, x^a^b. Positive coefficients
    // are indexed by odd numbers and negative coefficients by even.
    // Saturate each oriented crossing separately.
    template<bool extra=false> void pair(Group g,int ceiling,int e=0){
        auto [i,j,k,l]=g;
        U a=(1u<<i)|(1u<<j),b=(1u<<k)|(1u<<l);
        U anchor=(1u<<i)|(1u<<k);
        if(extra)a|=1u<<e;
        std::array<U,extra?6:4> r={edge(i,k)*2,edge(i,l)*2+1,edge(j,k)*2+1,edge(j,l)*2};
        if(extra)r[4]=edge(e,k)*2+1,r[5]=edge(e,l)*2;
        int allow[2]={ceiling*3,ceiling*3};
        for(int h=0;h<=1;h++)for(U s:r)
        {
            int n=(s/2/24>=18)+(s/2%24>=18);
            int top=n==0?ceiling:n==1?ceiling*3/2:ceiling*9/4;
            allow[h]=std::min(allow[h],top-loads[s^h]);
        }
        if(allow[0]<=0&&allow[1]<=0)return;
        V sel=0;
        for(U s=0;s<64;s++)if(((s^anchor)&(a|b)&63)==0)sel|=V(1)<<s;
        U keep=(potential-1)^(a|b);
        U upper=keep>>6,lo=0;
        int before[]={allow[0],allow[1]};
        do {
            U q=lo|(anchor>>6);
            V z=f[q];
            V live=sel&(z^flip(f[q^(a>>6)],a&63))&(z^flip(f[q^(b>>6)],b&63));
            if(live)live&=~(z^flip(f[q^((a|b)>>6)],(a|b)&63));
            while(live){
                U x=(q<<6)|__builtin_ctzll(live);
                int h=int((z>>(x&63))&1);
                int grant=allow[h];
                live&=live-1;
                if(grant<1)continue;
                for(U y:{x,x^a,x^b,x^a^b}) grant=std::min(grant,int(capacity[y]));
                if(grant<1)continue;
                assert(!(a&b)&&a&&b&&value(x)==h&&value(x^a^b)==h&&
                       value(x^a)!=h&&value(x^b)!=h);
                for(U e:r){
                    U i=e/2/24,j=e/2%24;
                    assert((a>>i&1)!=(a>>j&1)&&(b>>i&1)!=(b>>j&1));
                    assert(((e^h)&1)==((x>>i^x>>j^h)&1));
                }
                for(U y:{x,x^a,x^b,x^a^b})capacity[y]-=grant;
                allow[h]-=grant;load+=grant*r.size();used+=grant;rectangles++;
                if(!allow[0]&&!allow[1])break;
            }
            lo=(lo-upper)&upper;
        } while(lo&&(allow[0]||allow[1]));
        for(U s:r)for(int h=0;h<2;h++)loads[s^h]+=before[h]-allow[h];
    }
    void summary(){
        std::vector<int> weight;
        V total=0,removed=0;
        for(int i=0;i<24;i++)for(int j=i+1;j<24;j++){
            int t=2*edge(i,j);
            int n=(i>=18)+(j>=18);
            int x=std::max(loads[t],loads[t+1]);
            int z=n==0?x:n==1?(2*x+2)/3:(4*x+8)/9;
            for(int j=0;j<(1<<n);j++)weight.push_back(z);
            total+=loads[t]+loads[t+1];
        }
        assert(total==load);
        std::sort(weight.rbegin(),weight.rend());
        for(int t=0;t<24;t++)removed+=weight[t];
        V residual=0;
        for(U k:capacity)residual+=k;
        assert((residual+4*used)==(V(1)<<30)&&used>removed);
        printf("{\"rectangles\":%lu,\"packed\":%lu,\"pair_charges\":%lu,"
               "\"lost\":%lu,\"minimum_errors\":%lu,\"denominator\":1073741824,"
               "\"through\":%.12f,\"staged\":%.12f}\n",
               rectangles,used,total,removed,used-removed,(used-removed)/double(1<<30),
               15.*(used-removed)/double(V(16)<<30));
    }
};
static Proof proof;
int main(){
    constexpr int cap=1200000;
    std::vector<Group> sets;
    for(int i=0;i<24;i++)for(int j=i+1;j<24;j++)for(int k=i+1;k<24;k++)if(k!=j)
        for(int l=k+1;l<24;l++)if(l!=j)sets.push_back(Group{i,j,k,l});
    for(U j=0;j<sets.size();j++)std::swap(sets[j],sets[j+draw(sets.size()-j)]);
    assert(sets.size()==31878);
    for(auto g:sets)proof.pair(g,cap);
    for(int t=0;t<100000;t++){
        Group z=sets[draw(sets.size())];
        if(draw(2))std::swap(z[0],z[1]);
        U e=draw(24);
        if(std::find(z.begin(),z.end(),int(e))==z.end())proof.pair<true>(z,cap,e);
    }
    proof.summary();
}
