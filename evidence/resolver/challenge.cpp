// Exhaustive flag enumeration for proposed orders and exact two-vote exchanges.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>
using namespace std;
namespace {
constexpr int M=241, D=2048;
using Order=array<int,10>;
using Votes=array<int,6>;
int pick(mt19937& g,int size){return int((uint64_t(g())*size)>>32);}
struct Pattern{int mask,prev,high,added,prior;};

const vector<Pattern>& flags(){
    static const auto terms=[](){
        vector<Pattern> z={{0,0,0,0,0}};
        for(int k=1;k<=8;k++){
            int end=z.size();
            for(int j=0;j<end;j++){
                int top=1<<(2*k-2);
                int extra=z[j].mask;
                for(int b=1;b<=3;b++){
                    int mask=extra+b*top;
                    int edits=__builtin_popcount((mask^(mask>>1))&0x5555);
                    if(k+edits<=8)z.push_back({mask,j,2*k-2,b,extra});
                }
            }
        }
        return z;
    }();
    return terms;
}

struct Proposal {
    double gain;
    int pattern;
    Order order;
};
Proposal rank_order(const Order& p,const double* mean,const double* matrix){
    int idx[10],col[M];
    for(int i=0;i<10;i++)idx[p[i]]=i;
    int ptr=1;
    col[0]=0;
    for(int i=0;i<10;i++)for(int j=i+1;j<10;j++)for(int k=j+1;k<10;k++){
        int first=2*min({idx[i],idx[j],idx[k]});
        col[ptr]=first;col[ptr+120]=first+1;ptr++;
    }
    double raw[16][16]={},q[16]={};
    for(int i=0;i<M;i++){
        int a=col[i];
        q[a]+=mean[i];
        const double* m=matrix+i*M;
        raw[a][a]+=m[i];
        for(int j=0;j<i;j++)raw[a][col[j]]+=2*m[j];
    }
    // Extend each prefix by the first flag, last flag or both.
    struct Extension{double change,prior,plus[16];};
    Extension option[16][4]={};
    for(int k=0;k<16;k+=2)for(int b=1;b<=3;b++){
        auto& v=option[k][b];
        for(int u=0;u<2;u++)if(b>>u&1){
            int a=k+u;
            v.change+=raw[a][a];
            v.prior+=q[a];
            for(int t=0;t<k;t++)v.plus[t]+=raw[a][t]+raw[t][a];
        }
        if(b==3)v.change+=raw[k][k+1]+raw[k+1][k];
    }
    double value[2600],prob[2600];
    value[0]=prob[0]=0;
    Proposal result={-1,0,p};
    auto& groups=flags();
    for(int i=1;i<int(groups.size());i++){
        const auto z=groups[i];
        auto& a=option[z.high][z.added];
        double v=value[z.prev]+a.change;
        for(int t=z.prior;t;t&=t-1)v+=a.plus[__builtin_ctz(t)];
        value[i]=v;
        double mass=prob[i]=prob[z.prev]+a.prior;
        if(mass>1e-13 && mass<1-1e-13){
            double gain=v/(mass*(1-mass));
            if(gain>result.gain){result.gain=gain;result.pattern=z.mask;}
        }
    }
    return result;
}
inline double cost(const double *K,const double* h,const Votes& choice){
    double v=0;
    for(int x:choice){
        v-=12*h[x];
        for(int y:choice)v+=K[D*x+y];
    }
    return v;
}
}

extern "C" int resolver_buy(const double* mean,const double* matrix,int seed,
                             const int *reuse,int* order,double *gain,int64_t* work){
    if(flags().size()>2600)return -1;
    mt19937 r(seed);
    Order p;
    copy(reuse,reuse+10,p.begin());
    auto winner=rank_order(p,mean,matrix);
    vector<Proposal> top={winner};
    int attempts=1,moves=0;
    auto offer=[&](const Order& v){
        Proposal q=rank_order(v,mean,matrix);
        attempts++;
        if(q.gain>winner.gain){winner=q;moves++;}
        if(top.size()<8 || q.gain>top.back().gain){
            auto loc=lower_bound(top.begin(),top.end(),q,[](Proposal a,Proposal b){return a.gain>b.gain;});
            top.insert(loc,q);
            if(top.size()>8)top.pop_back();
        }
    };
    for(int i=0;i<180;i++){
        for(int j=9;j>=1;j--)swap(p[j],p[pick(r,j+1)]);
        offer(p);
    }
    for(int z=0;z<180;z++){
        p=top[pick(r,top.size())].order;
        int m=1+pick(r,4);
        for(int t=0;t<m;t++)swap(p[pick(r,8)],p[pick(r,10)]);
        offer(p);
    }
    for(int stage=0;stage<3;stage++){
        p=winner.order;
        double prior=winner.gain;
        for(int i=0;i<8;i++)for(int j=i+1;j<10;j++){
            swap(p[i],p[j]);offer(p);swap(p[i],p[j]);
        }
        if(winner.gain<prior+1e-14)break;
    }
    copy(winner.order.begin(),winner.order.end(),order);
    *gain=max(0.,winner.gain);
    work[0]=attempts;work[1]=attempts*(flags().size()-1);work[2]=moves;
    work[3]=flags().size()-1;
    return winner.pattern;
}

extern "C" void resolver_fit(const double *K,const double *h,const int *seeds,int n,
                             int *answer,int64_t *work){
    Votes current{},best{};
    int64_t singles=0,pairs=0,replacements=0,rounds=0,unpruned=0;
    // A common permutation of format identities leaves the goal kernel
    // invariant. For each pair of cardinalities and method types compute
    // the least cross term using one representative and every other mask.
    int category[D],representative[22]={};
    for(int i=0;i<D;i++){
        category[i]=11*(i/1024)+__builtin_popcount(i%1024);
        representative[category[i]]=i;
    }
    double cross[22][22];
    for(int i=0;i<22;i++){
        fill_n(cross[i],22,1e20);
        for(int j=0;j<D;j++){
            auto& entry=cross[i][category[j]];
            entry=min(entry,2*K[D*representative[i]+j]);
        }
    }
    int stable=0;
    double minimum=1e50;
    for(int z=0;z<n;z++){
        copy(seeds+6*z,seeds+6*z+6,current.begin());
        for(int it=0;it<5;it++){
            bool changed=false;
            for(int k=0;k<6;k++){
                double smallest=1e40;
                int index=current[k];
                for(int u=0;u<D;u++){
                    double v=K[u*D+u]-12*h[u];
                    for(int t=0;t<6;t++)if(t!=k)v+=2*K[current[t]*D+u];
                    if(v<smallest){smallest=v;index=u;}
                }
                singles+=D;
                if(current[k]!=index){current[k]=index;changed=true;}
            }
            if(!changed)break;
        }
        bool done=false;
        for(int it=0;it<6;it++){
            bool changed=false;
            rounds++;
            for(int i=1;i<6;i++)for(int j=0;j<i;j++){
                double line[D];
                for(int u=0;u<D;u++)line[u]=K[u*D+u]-12*h[u];
                for(int t=0;t<6;t++)if(i!=t&&j!=t){
                    const double* row=K+current[t]*D;
                    for(int u=0;u<D;u++)line[u]+=2*row[u];
                }
                auto x=current[i],y=current[j];
                double initial=line[x]+line[y]+2*K[D*x+y];
                double value=initial;
                double low[22],bound[22];
                fill_n(low,22,1e20);
                for(int u=0;u<D;u++)low[category[u]]=min(low[category[u]],line[u]);
                for(int a=0;a<22;a++){
                    bound[a]=1e20;
                    for(int b=0;b<22;b++)bound[a]=min(bound[a],low[b]+cross[a][b]);
                }
                int active[D],count=0;
                for(int u=0;u<D;u++)
                    if(line[u]+bound[category[u]]<=initial+1e-10)active[count++]=u;
                unpruned+=int64_t(count)*(count+1)/2;
                for(int a=0;a<count;a++){
                    int u=active[a];
                    const double* row=K+u*D;
                    for(int b=0;b<=a;b++){
                        int v=active[b];
                        double q=line[u]+line[v]+2*row[v];
                        if(q<value){value=q;x=u;y=v;}
                    }
                }
                pairs+=D*(D+1)/2;
                if(value<initial-1.e-12){
                    current[i]=x;current[j]=y;changed=true;replacements++;
                }
            }
            if(!changed){done=true;break;}
        }
        double rating=cost(K,h,current);
        if(rating<minimum){minimum=rating;best=current;stable=done;}
    }
    sort(best.begin(),best.end());
    copy(best.begin(),best.end(),answer);
    work[0]=singles;work[1]=pairs;work[2]=replacements;work[3]=rounds;work[4]=unpruned;work[5]=stable;
}
