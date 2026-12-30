// Conditional permutation particles. Public reports and decoded statuses only.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using Byte = std::uint8_t;
using Mask = std::uint64_t;
using Perm = std::array<Byte,9>;
using RNG = std::mt19937_64;
using Scalar = long double;
constexpr int R=46, N=9, FACT=362880, LEVELS[3][4]={{4,4,4,4},{4,6,4,2},{1,3,5,7}};
constexpr double BASE=0.000262144; // (2/5)^9
constexpr Perm identity = {0,1,2,3,4,5,6,7,8};
enum Field { EVIDENCE, START, ESS, LOW, RESAMPLE, SWEEPS, GIBBS, SINGLE, DOUBLE_MASK,
             EDGES, WEIGHTS, RATIOS, INITIAL_DRAWS, DIRECT_STATES, FIELDS };
using Bill=std::array<double,FIELDS>;

double unit(RNG& r) { return ((r() >> 12) + 0.5) * 0x1p-52; }
int pick(RNG& r, int n) { return int(unit(r)*n); }
template<class V> void shuffle_items(RNG& rng, V& v) {
    for(int j=int(v.size()); j>1; --j) std::swap(v[j-1], v[pick(rng,j)]);
}

struct Draw {
    Perm p=identity, q=identity;
    double weight=1;
};
struct Write {
    Byte *raw;
    double *logw;
    int count=0;
    void add(int law, const Draw& d, double logmass) {
        auto z=raw+19*count;
        z[0]=law;
        std::copy(d.p.begin(),d.p.end(),z+1);
        std::copy(d.q.begin(),d.q.end(),z+10);
        logw[count++]=logmass;
    }
};

struct Context {
    double multiplier[R][N][N][N]{};
    Mask hit[N][N][N][4]{};
    double powers[4][R+1]{};
    double marginal=0;
    Mask fixed=0;
    std::vector<int> unknown;
    Context(int law, const Byte* x, const std::int8_t* y) {
        for(int v=0; v<4; ++v) {
            powers[v][0]=1;
            for(int i=1; i<=R; ++i)
                powers[v][i]=powers[v][i-1]*(1+24./LEVELS[law][v]);
        }
        for(int i=0; i<R; ++i) {
            if(y[i]==1) fixed |= Mask(1)<<i;
            if(y[i]<0) unknown.push_back(i);
            const Byte* row=x+i*36;
            for(int j=0; j<N; ++j) {
                int v=row[27+j];
                marginal+=std::log(LEVELS[law][v]/16.);
                for(int a=0; a<N; ++a) for(int b=0; b<N; ++b) {
                    int u=law==1 ? std::abs(row[9+a]-row[18+b]) : std::max(row[9+a],row[b]);
                    multiplier[i][j][a][b]=(u==v) ? powers[v][1] : 1.;
                    if(u==v) hit[j][a][b][v] |= Mask(1)<<i;
                }
            }
        }
    }
    double potential(Mask z, int j,int a,int b) const {
        double w=1;
        for(int v=0; v<4; ++v)
            w*=powers[v][__builtin_popcountll(hit[j][a][b][v] & z)];
        return w;
    }
    double ratio(const Draw& d,int i) const {
        double lr=BASE;
        for(int j=0;j<N;++j) lr*=multiplier[i][j][d.p[j]][d.q[j]];
        return lr;
    }
};

// A pair of masks for the unused sets of inputs. Rows assigned in reverse order.
template<int K> struct Coupled {
    static constexpr int S=1<<K;
    double edge[K][K][K];
    std::array<std::vector<int>,K+1> layer;
    std::vector<Scalar> sum;
    Coupled() : sum(S*S) {
        for(int i=1;i<S;++i) layer[__builtin_popcount(i)].push_back(i);
        sum[0]=1;
    }
    Scalar setup(const Context& c,Mask z,const Draw& d,const Perm& order,Bill& bill) {
        for(int j=0;j<K;++j) for(int a=0;a<K;++a) for(int b=0;b<K;++b)
            edge[j][a][b]=c.potential(z,order[j],d.p[order[a]],d.q[order[b]]);
        bill[DOUBLE_MASK]++;
        bill[WEIGHTS]+=K*K*K;
        for(int k=1; k<=K; ++k) {
            bill[EDGES]+=k*k*layer[k].size()*layer[k].size();
            for(int x:layer[k]) for(int y:layer[k]) {
                Scalar s=0;
                for(int u=x;u;u&=u-1) {
                    int a=__builtin_ctz(u);
                    int off=(x^(1<<a))*S;
                    for(int v=y;v;v&=v-1) {
                        int b=__builtin_ctz(v);
                        s+=edge[k-1][a][b]*sum[off+(y^(1<<b))];
                    }
                }
                sum[x*S+y]=s;
            }
        }
        if(!std::isfinite(sum.back())) throw std::overflow_error("assignment partition");
        return sum.back();
    }
    void draw(RNG& rng,Draw& d,const Perm& order) const {
        Draw old=d;
        int x=S-1,y=S-1;
        for(int j=K-1;j>=0;--j) {
            Scalar u=unit(rng)*sum[x*S+y];
            int a=0,b=0;
            for(int i=x;i;i&=i-1) {
                a=__builtin_ctz(i);
                int off=(x^(1<<a))*S;
                for(int h=y;h;h&=h-1) {
                    b=__builtin_ctz(h);
                    u-=edge[j][a][b]*sum[off+(y^(1<<b))];
                    if(u<=0) break;
                }
                if(u<=0) break;
            }
            d.p[order[j]]=old.p[order[a]];
            d.q[order[j]]=old.q[order[b]];
            x^=1<<a;
            y^=1<<b;
        }
    }
};

void single(RNG& rng,const Context& c,Mask z,Draw& d,int mode,Bill& bill) {
    constexpr int S=1<<N;
    double w[N][N];
    for(int j=0;j<N;++j) for(int a=0;a<N;++a)
        w[j][a]=c.potential(z,j,mode==1 ? d.p[j] : d.p[a],mode==0 ? d.q[j] : d.q[a]);
    Scalar mass[S];
    mass[0]=1;
    for(int mask=1;mask<S;++mask) {
        int j=__builtin_popcount(mask)-1;
        Scalar s=0;
        for(int u=mask;u;u&=u-1)
            s+=w[j][__builtin_ctz(u)]*mass[mask^(u&-u)];
        mass[mask]=s;
    }
    int mask=S-1;
    Draw old=d;
    for(int j=N-1;j>=0;--j) {
        Scalar r=unit(rng)*mass[mask];
        int a=0;
        for(int i=mask;i;i&=i-1) {
            a=__builtin_ctz(i);
            r-=w[j][a]*mass[mask^(1<<a)];
            if(r<=0) break;
        }
        if(mode!=1) d.p[j]=old.p[a];
        if(mode!=0) d.q[j]=old.q[a];
        mask^=1<<a;
    }
    bill[SINGLE]++;
    bill[WEIGHTS]+=N*N;
    bill[EDGES]+=N*S/2;
}

void refresh(RNG& rng,const Context& c,std::vector<Draw>& pop,const std::vector<int>& incorporated,
             Coupled<5>& block,Bill& bill) {
    bill[SWEEPS]++;
    for(Draw& d:pop) {
        Mask z=c.fixed;
        for(int i:incorporated) {
            double lr=c.ratio(d,i);
            if(unit(rng)<lr/(1+lr)) z|=Mask(1)<<i;
        }
        bill[GIBBS]++;
        bill[RATIOS]+=incorporated.size();
        int mode=pick(rng,2);
        single(rng,c,z,d,mode,bill);
        single(rng,c,z,d,1-mode,bill);
        single(rng,c,z,d,2,bill);
        Perm order=identity;
        shuffle_items(rng,order);
        block.setup(c,z,d,order,bill);
        block.draw(rng,d,order);
    }
}

void resample(RNG& rng,std::vector<Draw>& pop) {
    auto old=pop;
    int n=int(pop.size()),j=0;
    double r=unit(rng), cdf=old[0].weight;
    for(int i=0;i<n;++i) {
        while(j+1<n && (r+i)/n>cdf) cdf+=old[++j].weight;
        pop[i]=old[j];
        pop[i].weight=1./n;
    }
}

void particles(int law,const Context& c,int n,Mask seed,Write& sink,Bill *bills) {
    Coupled<9> initial;
    Coupled<5> block;
    Scalar total=initial.setup(c,c.fixed,Draw{},identity,bills[0]);
    double start=c.marginal+std::log(BASE)*__builtin_popcountll(c.fixed)
        +double(std::log(total))-2*std::log(double(FACT));
    for(int rep=0;rep<2;++rep) {
        RNG rng(seed + 10*law+rep);
        Bill& bill=bills[rep];
        bill[START]=start;
        bill[ESS]=bill[LOW]=n;
        bill[INITIAL_DRAWS]=n;
        double logz=start;
        std::vector<Draw> pop(n);
        for(auto& d:pop) {
            initial.draw(rng,d,identity);
            d.weight=1./n;
        }
        auto order=c.unknown;
        shuffle_items(rng,order);
        std::vector<int> incorporated;
        int idle=0;
        for(int i:order) {
            incorporated.push_back(i);
            double scale=0;
            for(Draw& d:pop) {
                d.weight*=.5*(1+c.ratio(d,i));
                scale+=d.weight;
            }
            bill[RATIOS]+=n;
            logz+=std::log(scale);
            double square=0;
            for(auto& d:pop) {
                d.weight/=scale;
                square+=d.weight*d.weight;
            }
            double ess=1./square;
            bill[ESS]=ess;
            bill[LOW]=std::min(bill[LOW],ess);
            if(ess < .6*n) {
                resample(rng,pop);
                bill[RESAMPLE]++;
                bill[ESS]=n;
            }
            ++idle;
            if(ess < .6*n || idle>=4 || i==order.back()) {
                refresh(rng,c,pop,incorporated,block,bill);
                idle=0;
            }
        }
        bill[EVIDENCE]=logz;
        for(auto& d:pop) sink.add(law,d,logz+std::log(d.weight/10.));
    }
}

void direct(const Byte* x,const std::int8_t* y,int n,Mask seed,Write& sink,Bill *bills) {
    // Every direct permutation contributes to the evidence. Systematic draws compress it.
    Byte match[N][N][R]{};
    double gain[R][10];
    for(int i=0;i<R;++i) {
        for(int j=0;j<N;++j) for(int a=0;a<N;++a)
            match[j][a][i]=(x[i*36+9+a]==x[i*36+27+j]);
        double lr=BASE;
        for(int k=0;k<=N;++k,lr*=7)
            gain[i][k]=(y[i]==0 ? 0 : (y[i]==1 ? std::log(lr) : std::log((1+lr)*.5)));
    }
    std::vector<double> mass(FACT);
    double total=0;
    Draw d;
    int k=0;
    do {
        Byte counts[R]{};
        for(int j=0;j<N;++j) {
            auto v=match[j][d.p[j]];
            for(int i=0;i<R;++i) counts[i]+=v[i];
        }
        double logw=0;
        for(int i=0;i<R;++i) logw+=gain[i][counts[i]];
        total+=mass[k++]=std::exp(logw);
    } while(std::next_permutation(d.p.begin(),d.p.end()));
    double b=R*N*std::log(.25);
    bills[0][EVIDENCE]=b+std::log(mass[0]);
    bills[1][EVIDENCE]=b+std::log(total/FACT);
    bills[1][DIRECT_STATES]=FACT;
    bills[1][RATIOS]=R*FACT;
    bills[1][INITIAL_DRAWS]=n;
    sink.add(0,Draw{},bills[0][EVIDENCE]+std::log(.4));
    RNG rng(seed);
    int h=0;
    double r=unit(rng), cdf=mass[0];
    for(int i=0;i<n;++i) {
        while(h+1<FACT && (r+i)*total/n>cdf) {
            cdf+=mass[++h];
            std::next_permutation(d.p.begin(),d.p.end());
        }
        sink.add(0,d,bills[1][EVIDENCE]-std::log(5.*n));
    }
}
}

extern "C" int reconcile_draw(const Byte* x,const std::int8_t* y,int n,Mask seed,
                              Byte* raw,double* logw,double* stats) {
    try {
        if(n<1 || n>1024 || !x || !y || !raw || !logw || !stats) return -1;
        for(int i=0;i<36*R;++i) if(x[i]>3) return -1;
        for(int i=0;i<R;++i) if(y[i]<-1 || y[i]>1) return -1;
        Write sink{raw,logw};
        std::array<Bill,6> bills{};
        direct(x,y,2*n,seed,sink,bills.data());
        for(int k=1;k<=2;++k)
            particles(k,Context(k,x,y),n,seed,sink,bills.data()+2*k);
        for(int j=0;j<6;++j) std::copy(bills[j].begin(),bills[j].end(),stats+j*FIELDS);
        return sink.count;
    } catch(...) {
        return -2;
    }
}
