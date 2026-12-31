// Each bit denotes one of eight reference positions, never an input word.
// Standard bit-parallel LCS and approximate substring updates.
#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <numeric>
namespace {
using namespace std;
using Ref=array<int,8>;
struct Pairs {
    int id[10][10],left[45],right[45];
    Pairs(){
        int p=0;
        for(int i=0;i<10;++i)for(int j=i+1;j<10;++j){
            id[i][j]=id[j][i]=p;
            left[p]=i;
            right[p++]=j;
        }
    }
} const pairmap;

struct Result {
    int sq=0,bad=0,excess=0;
    int cost(int alt) const{return sq+(alt?12*excess:0);}
};
struct Tape {
    int n;
    const int *x,*y;
    template<bool edit> Result eval(const Ref &p) const{
        unsigned match[10]{};
        for(int i=0;i<8;i++){
            match[pairmap.left[p[i]]]|=1U<<i;
            match[pairmap.right[p[i]]]|=1U<<i;
        }
        Result r[2]{};
        for(int off=0;off<12*n;off+=12){
            unsigned old=0,up=~0U,dn=0;
            int score=0;
            for(int j=off;j<off+12;++j){
                unsigned m=match[x[j]];
                if(edit){
                    const unsigned z=m|dn;
                    const unsigned eq=(((m&up)+up)^up)|m;
                    const unsigned hit=up&eq,miss=dn|~(up|eq);
                    score+=int(hit>>7&1)-int(miss>>7&1);
                    // Free start in the input, no low-bit carry.
                    up=(hit<<1)|~(z|(miss<<1));
                    dn=(miss<<1)&z;
                }else{
                    const unsigned w=old|m;
                    old=w&~(w-((old<<1)|1));
                    score=__builtin_popcount(old);
                }
                for(int k=0;k<2;k++){
                    int e=abs(y[j]-(k?-score:score));
                    r[k].sq+=e*e;
                    r[k].bad+=e>1;
                    r[k].excess+=max(0,e-1);
                }
            }
        }
        return r[r[0].sq>r[1].sq];
    }
};

struct Search {
    mt19937 gen;
    int pick(int n){return int(gen()%n);}
    Ref fresh(){
        Ref p;
        for(int &v:p)v=pick(45);
        return p;
    }
    void change(Ref &p,int kind){
        int i=pick(8),j=(i+1+pick(7))%8;
        if(kind==0){
            swap(p[i],p[j]);
        }else if(kind==1){
            int old=p[i];
            if(j>i)for(int k=i;k<j;k++)p[k]=p[k+1];
            else for(int k=i;k>j;k--)p[k]=p[k-1];
            p[j]=old;
        }else if(kind==2){
            p[i]=pick(45);
        }else{
            int a=pairmap.left[p[i]],b=pairmap.right[p[i]];
            if(pick(2))swap(a,b);
            if(kind<6){
                int u=pairmap.left[p[j]],v=pairmap.right[p[j]];
                if(pick(2))swap(u,v);
                if(a==v || u==b)return;
                p[i]=pairmap.id[a][v];
                p[j]=pairmap.id[u][b];
            }else{
                int u=pick(9);
                p[i]=pairmap.id[a][u+(u>=a)];
            }
        }
    }
};
}
extern "C" void optimize(int n,const int *x,const int *y,int seed,int kind,
                         int starts,int trials,int *out){
    Tape tape{n,x,y};
    for(int c=0;c<2;c++){
        Search r{mt19937(seed+(kind<0?0:91*c))};
        for(int start=0;start<starts;start++){
            Ref p=r.fresh(),best=p;
            int score=100000000,least=score,accepted=0,flat=0;
            Result win;
            for(int j=0;j<trials;j++){
                Ref q=p;
                if(j){
                    if(kind<=0)q=r.fresh();
                    else r.change(q,r.pick(10));
                    flat+=q==p;
                }
                Result z=c?tape.eval<true>(q):tape.eval<false>(q);
                int d=z.cost(kind==2);
                if(d<least){
                    win=z;
                    best=q;
                    least=d;
                }
                if(kind<=0)continue;
                double temp=(kind==1?20.:85.)*sqrt(n/16.)*exp(-4.5*j/trials);
                if(d<=score||(r.gen()+.5)/4294967296.<exp((score-d)/temp)){
                    p=q;
                    score=d;
                    accepted++;
                }
            }
            *out++=c;
            for(int i:best)*out++=i;
            *out++=win.sq;
            *out++=win.bad;
            *out++=win.excess;
            *out++=accepted;
            *out++=flat;
        }
    }
}
