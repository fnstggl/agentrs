// Deterministic full-row heat bath. One bit per paid experiment.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

using Word=uint32_t;
using Panel=std::array<Word,12>;
struct Row {
    int a,b,c;
    Word first;
};
using Body=std::array<Row,12>;

static inline Word maj(Word a, Word b, Word c) {
    return (a&b)|((a|b)&c);
}
static inline int bits(Word x) {return __builtin_popcount(x);}

static inline Word forecast(int law, Row v, const Panel& x, const Panel& h) {
    return law==1 ? v.first : maj(law==3 ? x[v.a] : h[v.a],h[v.b],h[v.c]);
}

static int value(int law,const Body& w,const Panel& x,const Panel& h,const Panel& y) {
    int e=0;
    for (int j=0;j<12;++j) e+=bits(forecast(law,w[j],x,h)^y[j]);
    return e;
}

// Replacing row i changes the prediction at i and current inputs
// downstream, exactly on bits where each pair of other parents differs.
struct Child {
    Word exposed, wanted;
};
static int costs(int i,int law,const Body& w,const Panel& x,const Panel& h,
                 const Panel& y,const std::vector<Row>& bank,int *err) {
    Child links[12];
    int nlinks=0,offset=0;
    for(int j=0;j<12;++j) if(i!=j) {
        auto v=w[j];
        Word cut=0;
        if(law!=1) {
            if(law==2 && i==v.a) cut=h[v.b]^h[v.c];
            if(i==v.b || i==v.c)
                cut=(law==3 ? x[v.a] : h[v.a])^h[i==v.b ? v.c : v.b];
        }
        if(cut) links[nlinks++]={cut,y[j]};
        offset+=bits((forecast(law,v,x,h)^y[j])&~cut);
    }
    int best=385;
    for(size_t k=0;k<bank.size();++k) {
        auto v=bank[k];
        int e=offset+bits(forecast(law,v,x,h)^y[i]);
        for(int t=0;t<nlinks;++t)
            e+=bits((v.first^links[t].wanted)&links[t].exposed);
        err[k]=e;
        best=std::min(best,e);
    }
    return best;
}

extern "C" int sweep(int law,int reps,int passes,uint32_t seed,
                     const uint32_t *xx,const uint32_t *yy,int *result) {
    std::mt19937 rng(seed);
    Panel x,y,h;
    std::copy_n(xx,12,x.begin());
    std::copy_n(yy,12,y.begin());
    std::vector<Row> bank[12];
    int order[12];
    for(int i=0;i<12;++i) {
        order[i]=i;
        for(int a=0;a<12;++a) if(a!=i)
        for(int b=(law==3?0:a+1);b<12;++b) if(b!=i && b!=a)
        for(int c=b+1;c<12;++c) if(c!=i && c!=a)
            bank[i].push_back({a,b,c,maj(x[a],x[b],x[c])});
    }
    double weights[256][385];
    if(passes<1 || passes>256) return -1;
    for(int p=0;p<passes;++p) {
        double temp=2.0*std::pow(.06,double(p)/passes);
        for(int j=0;j<=384;++j)
            weights[p][j]=p==passes-1?double(j==0):std::exp(-j/temp);
    }
    for(int rep=0;rep<reps;++rep) {
        Body v,best;
        for(int i=0;i<12;++i) {
            v[i]=bank[i][rng()%bank[i].size()];
            h[i]=v[i].first;
        }
        best=v;
        int low=value(law,v,x,h,y),step=0;
        for(int p=0;p<passes;++p) {
            std::shuffle(order,order+12,rng);
            for(int j=0;j<12;++j) {
                int i=order[j], err[495];
                int minimum=costs(i,law,v,x,h,y,bank[i],err);
                double cdf[495],sum=0;
                int size=int(bank[i].size());
                for(int k=0;k<size;++k) {
                    sum+=weights[p][err[k]-minimum];
                    cdf[k]=sum;
                }
                double pick=(rng()+0.5)*(1./4294967296.)*sum;
                int k=std::upper_bound(cdf,cdf+size,pick)-cdf;
                if(k>=size) return -2;
                v[i]=bank[i][k];
                h[i]=v[i].first;
                if(err[k]<=low) {
                    low=err[k];
                    best=v;
                    step=12*p+j+1;
                }
            }
        }
        *result++=low;
        *result++=step;
        for(auto q:best) {
            *result++=q.a;
            *result++=q.b;
            *result++=q.c;
        }
    }
    return int(bank[0].size())*reps*passes*12;
}
