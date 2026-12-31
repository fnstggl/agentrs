// Count complete 32-key uniform agreements against two value transpositions.
// Four limbs permit every sum through 64^32 inclusive. No floating point.
#include <array>
#include <cstdint>
#include <iostream>
#include <vector>
#include <stdexcept>
using namespace std;
using N=array<uint64_t,4>;
static inline void add(N& x, const N& y){
    uint64_t carry=0;
    for(int j=0;j<4;j++){
        __uint128_t z=__uint128_t(x[j])+y[j]+carry;
        x[j]=uint64_t(z); carry=uint64_t(z>>64);
    }
}
int majority(int x,int y,int z){return (x&y)|(x&z)|(y&z);}
int packed(int a,int b,int c,int p){return a|(b<<6)|(c<<12)|(p<<18);}
bool joins[64][64];
struct Vertex{int r,s,t,p;};
static vector<int> where(1<<24,-1);

N paths(bool vote,int a,int b,int c,int length){
    int f[64],g[64];
    for(int i=0;i<64;i++){f[i]=g[i]=i;}
    swap(f[0],f[a]); swap(g[b],g[c]);
    vector<Vertex> verts;
    vector<vector<int>> next;
    auto code=[&](int r,int s,int t,int p){
        int &index=where[packed(r,s,t,p)];
        if(index<0){index=int(verts.size()); verts.push_back({r,s,t,p});}
        return index;
    };
    for(int i=0;i<64;i++)code(i,f[i],g[i],i);
    for(size_t i=0;i<verts.size();i++){
        auto [r,s,t,p]=verts[i];
        next.emplace_back();
        auto& row=next.back(); row.reserve(64);
        for(int x=0;x<64;x++){
            bool join=joins[r][x];
            if(join!=joins[s][f[x]]||join!=joins[t][g[x]])continue;
            if(!join)row.push_back(x);
            else if(!vote)row.push_back(int(i));
            else row.push_back(code(majority(r,p,x),majority(s,f[p],f[x]),
                                    majority(t,g[p],g[x]),x));
        }
    }
    vector<N> before(verts.size(),N{1,0,0,0}),after(verts.size());
    for(int j=1;j<length;j++){
        for(size_t i=0;i<verts.size();i++){
            N sum{};
            for(int dest:next[i])add(sum,before[dest]);
            after[i]=sum;
        }
        before.swap(after);
    }
    N ans{};
    for(int i=0;i<64;i++)add(ans,before[i]);
    for(auto [r,s,t,p]:verts)where[packed(r,s,t,p)]=-1;
    return ans;
}
int main(){
    for(int i=0;i<64;i++)for(int j=0;j<64;j++)
        joins[i][j]=__builtin_popcount(i^j)<=2;
    int a,b,c,n;
    while(cin>>a>>b>>c>>n){
        if(a<1||a>63||b<0||b>63||c<0||c>63||n<1||n>32)return 2;
        for(bool vote:{false,true}){
            auto v=paths(vote,a,b,c,n);
            for(auto term:v)cout<<term<<' ';
        }
        cout<<'\n';
    }
}
