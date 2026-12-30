// Directed order search for a set of undirected co-occurrence obligations.
// Count every expansion. Budget exhaustion never means impossibility.
#include <algorithm>
#include <random>
#include <vector>
#include <cstdint>
#include <utility>
using U=uint64_t;
constexpr int N=10;
using namespace std;
struct Solver {
    mt19937 rng;
    U hi,answer,edge[N][N]={};
    vector<U> forb;
    vector<vector<U>> wants;
    int left,spent=0;
    explicit Solver(int seed,int budget):rng(seed),left(budget){}
    bool bill(){if(spent>=left)return false; ++spent;return true;}
    bool ok(U g){
        if(g&~hi)return false;
        for(auto f:forb)if(!(f&~g))return false;
        return true;
    }
    bool order(U g,int rest){
        if(!bill())return false;
        if(!rest){answer=g;return true;}
        int list[N],n=0;
        for(int v=0;v<N;v++)if(rest&(1<<v))list[n++]=v;
        shuffle(list,list+n,rng);
        for(int a=0;a<n;a++){
            int v=list[a];
            U h=g;
            for(int u=0;u<N;u++)if(!(rest&(1<<u))&&(g&edge[u][v])){
                for(int b=0;b<n;b++){
                    int w=list[b];
                    if(g&edge[v][w])h|=edge[u][w];
                }
            }
            // Added edges point from earlier vertices into the tail.
            // Predecessors of a predecessor were already linked to v.
            if(ok(h)&&order(h,rest^(1<<v)))return true;
            if(spent>=left)break;
        }
        return false;
    }
    bool cover(U g,int i){
        if(!bill())return false;
        while(i<int(wants.size())){
            auto &q=wants[i];
            if(any_of(q.begin(),q.end(),[&](U m){return !(m&~g);})){i++;continue;}
            for(auto m:q){
                if(ok(g|m)&&cover(g|m,i+1))return true;
                if(spent>=left)break;
            }
            return false;
        }
        return order(g,1023);
    }
};
extern "C" int solve(U lo,U hi,U* bad,int nb,U* choices,int* sizes,int ns,int seed,int budget,U* out){
    Solver s(seed,budget);
    s.hi=hi;
    int e=0;
    for(int i=0;i<N;i++)for(int j=i+1;j<N;j++)s.edge[i][j]=s.edge[j][i]=U(1)<<(e++);
    for(int i=0;i<nb;i++)if(!(bad[i]&~hi))s.forb.push_back(bad[i]);
    for(int i=0;i<ns;i++){
        vector<U> a(choices,choices+sizes[i]);
        choices+=sizes[i];
        shuffle(a.begin(),a.end(),s.rng);
        s.wants.push_back(move(a));
    }
    bool hit=s.ok(lo)&&s.cover(lo,0);
    out[0]=s.spent;
    if(hit){out[1]=s.answer;return 1;}
    return s.spent>=budget?-1:0;
}
