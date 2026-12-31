// Partial balanced assignments scored by marginalizing each local factor.
// This file depends only on the public six-block display protocol.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <set>
#include <vector>
#ifdef __BMI2__
#include <immintrin.h>
#endif

namespace {
using namespace std;
using U=uint64_t;
using IV=array<int,4>;
constexpr int S=28,T=6,A=4,M=7;
constexpr int unit=4096;
const double logodds=log(19.);
int take(U bits,U mask){
#ifdef __BMI2__
    return int(_pext_u64(bits,mask));
#else
    int v=0,k=0;
    while(mask){
        U low=mask&-mask;
        v|=int((low&bits)!=0)<<k++;
        mask^=low;
    }
    return v;
#endif
}
template<class Read>
int display(const int*q,int law,Read color){
    int used=0,head=0,last=0,pattern=0;
    for(int j=0;j<T;j++){
        int t=color(j),h=1+(q[j]&7);
        bool mismatch=law==1?t==1:t!=(law==2?last:head);
        int next=used+h+(used&&mismatch?4:0);
        bool flag=next>12;
        if(!used||flag)head=t;
        used=flag?h:next;
        last=t;
        pattern|=int(flag)<<j;
    }
    return pattern;
}
struct Factor{
    int k=0;
    int name[T]{};
    vector<int> loss;
    Factor(const int*x,const int*y,int mode,int sign,double (&affinity)[S][S],U*bill){
        int index[T]{},target=0;
        for(int i=0;i<T;i++){
            int v=x[i]/8,j=0;
            while(j<k&&name[j]!=v)j++;
            if(j==k)name[k++]=v;
            index[i]=j;
            target|=(y[i]^sign)<<i;
        }
        int total=1<<(2*k);
        loss.resize(total);
        double together[T][T]{},mass=0;
        for(int a=0;a<total;a++){
            auto col=[&](int j){return (a>>(2*j))&3;};
            int p=display(x,mode,[&](int j){return col(index[j]);});
            int e=__builtin_popcount(target^p);
            loss[a]=e;
            double w=exp(-e*logodds);
            mass+=w;
            for(int j=0;j<k;j++)for(int h=0;h<j;h++)if(col(h)==col(j))
                together[h][j]+=w;
        }
        bill[0]+=total;
        for(int j=0;j<k;j++)for(int h=0;h<j;h++){
            int a=name[h],b=name[j];
            double p=together[h][j]/mass;
            double v=.015+min(4.,abs(log(3.*p/(1.-p))));
            affinity[a][b]+=v;
            affinity[b][a]+=v;
        }
    }
};
struct Delta{
    U mask;
    struct Entry{IV add,lower;};
    vector<Entry> table;
};
struct Index{
    array<int,S> variable{};
    vector<Delta> changes[S];
    int initial=0,hard=0;
    Index(const vector<Factor>&f,const double (&edge)[S][S],mt19937_64&rng,int run,U*bill){
        array<int,S> rank;
        rank.fill(-1);
        double jitter=run?((run%3==1)?.36:.71):0.;
        const double balance=run%3==0?.37:run%3==1?.75:.13;
        for(int r=0;r<S;r++){
            double best=-1;
            int pick=0;
            for(int i=0;i<S;i++)if(rank[i]<0){
                double q=.001;
                for(int j=0;j<S;j++)q+=edge[i][j]*(rank[j]<0?balance:1.);
                q*=1.+jitter*double(rng()>>11)*0x1p-53;
                if(q>best){best=q;pick=i;}
            }
            rank[pick]=r;
            variable[r]=pick;
        }
        for(auto&a:f){
            int order[T];
            for(int j=0;j<a.k;j++)order[j]=j;
            for(int j=0;j<a.k;j++)for(int h=0;h<j;h++)
                if(rank[a.name[order[h]]]>rank[a.name[order[j]]])swap(order[h],order[j]);
            int n=int(a.loss.size());
            vector<double> mass(n);
            vector<int> lower(n),cost(n);
            U mask=0;
            for(int j=0;j<a.k;j++)mask|=3ULL<<(2*rank[a.name[j]]);
            for(int z=0;z<n;z++){
                int q=0;
                for(int k=0;k<a.k;k++)q|=((z>>(2*k))&3)<<(2*order[k]);
                int e=a.loss[q];
                mass[z]=exp(-logodds*e);
                cost[z]=int(lround(unit*logodds))*e;
                lower[z]=e;
            }
            for(int j=a.k-1;j>=0;j--){
                int r=rank[a.name[order[j]]];
                mask^=3ULL<<(2*r);
                n/=4;
                auto&d=changes[r].emplace_back();
                d.mask=mask;
                d.table.resize(n);
                for(int i=0;i<n;i++){
                    double p=0;
                    int errors=T+1;
                    for(int c=0;c<A;c++){
                        p+=mass[i+c*n];
                        errors=min(errors,lower[i+c*n]);
                    }
                    p*=.25;
                    int value=int(lround(-unit*log(p)));
                    auto&e=d.table[i];
                    for(int c=0;c<A;c++){
                        e.add[c]=cost[i+c*n]-value;
                        e.lower[c]=lower[i+c*n]-errors;
                    }
                    cost[i]=value;mass[i]=p;lower[i]=errors;
                }
                bill[1]+=n;
            }
            hard+=lower[0];
            initial+=cost[0];
        }
    }
};
struct Node{
    U bits=0;
    int cost=0,lower=0;
    unsigned counts=0;
    unsigned used=0;
};
struct Pick{
    int score;
    uint32_t tie;
    Node row;
    bool operator<(const Pick&other)const{
        if(score!=other.score)return score<other.score;
        if(tie!=other.tie)return tie<other.tie;
        return row.bits<other.row.bits;
    }
};
struct Position{
    using Rows=array<array<int,M>,A>;
    set<Rows> seen;
    int n,law;
    int *output;
    U* bill;
    Position(int orders,int mode,int*dst,U*stats):n(orders),law(mode),output(dst),bill(stats){}
    void run(const Index&idx,int width,int limit,int attempt,mt19937_64&rng){
        vector<Node> beam(1);
        vector<Pick> next;
        next.reserve(width*4);
        beam[0].cost=idx.initial;
        beam[0].lower=idx.hard;
        const double p=attempt%3==0?.65:attempt%3==1?1.:.3;
        int prior[M+1]{};
        for(int u=1;u<=M;u++)prior[u]=prior[u-1]-int(lround(unit*p*log(M+1.-u)));
        int diversity=attempt%3==2?3100:attempt%3==1?800:0;
        int omitted=6*n+1;
        for(int i=0;i<S;i++){
            next.clear();
            bill[2]+=beam.size();
            bill[3]+=beam.size()*idx.changes[i].size();
            for(auto&v:beam){
                IV value{v.cost,v.cost,v.cost,v.cost},lb{v.lower,v.lower,v.lower,v.lower};
                for(auto&factor:idx.changes[i]){
                    const auto&prices=factor.table[take(v.bits,factor.mask)];
                    for(int k=0;k<A;k++){
                        value[k]+=prices.add[k];
                        lb[k]+=prices.lower[k];
                    }
                }
                for(unsigned c=0;c<min(4u,v.used+1);c++){
                    bill[4]++;
                    if(((v.counts>>(4*c))&15)==M){bill[5]++;continue;}
                    Node q{v.bits|(U(c)<<(2*i)),value[c],lb[c],v.counts+(1u<<(4*c)),max(v.used,c+1)};
                    int score=q.cost;
                    uint32_t tie=uint32_t(rng());
                    if(i!=S-1){
                        for(unsigned j=0;j<4;j++)score+=prior[(q.counts>>(4*j))&15];
                        if(q.used<3)score+=int(unit*p*(q.used==1?1.79176:.69315));
                        score+=int((U(diversity)*tie)>>32);
                    }
                    next.push_back({score,tie,q});
                }
            }
            int cap=(i==S-1?limit:width);
            if(int(next.size())>cap){
                nth_element(next.begin(),next.begin()+cap,next.end());
                for(size_t j=cap;j<next.size();j++)omitted=min(omitted,next[j].row.lower);
                bill[6]+=next.size()-cap;
                next.resize(cap);
            }
            beam.clear();
            for(auto&proposal:next)beam.push_back(proposal.row);
        }
        bill[7]=max(bill[7],U(omitted));
        bill[8]+=beam.size();
        for(auto&v:beam){
            Rows color{};
            int sizes[A]{};
            for(int j=0;j<S;j++){
                int c=(v.bits>>(2*j))&3;
                color[c][sizes[c]++]=idx.variable[j];
            }
            for(auto&row:color)sort(row.begin(),row.end());
            sort(color.begin(),color.end());
            if(!seen.insert(color).second)continue;
            *output++=v.lower;
            for(const auto&row:color)for(int s:row)*output++=s;
        }
    }
};
}
extern "C" int infer(int n,const int*x,const int*y,int sign,int law,int runs,
                      int width,int limit,int seed,int*out,U*bill){
    double costs[S][S]{};
    vector<Factor> factors;
    factors.reserve(n);
    mt19937_64 gen(seed);
    for(int i=0;i<n;i++)factors.emplace_back(x+i*T,y+i*T,law,sign,costs,bill);
    Position search(n,law,out,bill);
    for(int run=0;run<runs;run++){
        Index idx(factors,costs,gen,run,bill);
        search.run(idx,width,limit,run,gen);
    }
    return int(search.seen.size());
}

// A packed program is (law, marker, color for each style). Internal only.
namespace {
int signature(const int*program,const int*x){
    int m=program[0],b=program[1];
    return display(x,m,[&](int j){
        int i=x[j]/8;
        return m==0?0:m==1?int(i==b):program[2+i];
    });
}
}
extern "C" void visible(int models,int count,int length,const int*p,const int*x,uint8_t*y){
    for(int j=0;j<models;j++,p+=30){
        for(int i=0;i<count;i++){
            int u=0,last=0,head=0;
            for(int t=0;t<length;t++){
                int v=x[i*length+t],h=(v&7)+1,g=p[2+(v>>3)],m=p[0];
                bool gap=m==1?(v>>3)==p[1]:m>1&&g!=(m==2?last:head);
                int trial=u+h+(gap&&u?4:0);
                bool flag=trial>12;
                if(!u||flag)head=g;
                u=flag?h:trial;
                last=g;
                *y++=uint8_t(flag);
            }
        }
    }
}
extern "C" void questions(int n,int q,const int*models,const double*mass,const int*x,double*out){
    while(q--){
        double a[64]{};
        for(int i=0;i<n;i++){
            int s=signature(models+i*30,x);
            a[s]+=mass[2*i];a[63-s]+=mass[2*i+1];
        }
        for(int stride=1;stride<64;stride*=2)
            for(int base=0;base<64;base+=2*stride)
                for(int k=0;k<stride;k++){
                    const int j=base+k;
                    double s=.95*a[j]+.05*a[j+stride],t=.05*a[j]+.95*a[j+stride];
                    a[j]=s;a[j+stride]=t;
                }
        double info=T*(.95*log2(.95)+.05*log2(.05));
        for(double p:a)if(p>0)info-=p*log2(p);
        *out++=info;
        x+=6;
    }
}
