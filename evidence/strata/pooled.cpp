// Joint annealing over walk geometry and temporal aggregation. CPU, single thread.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <vector>

namespace pooled {
using U = std::uint32_t;
using Byte = std::uint8_t;
using Words = std::array<U,32>;
using Path = std::array<Byte,16>;
using Program = std::array<Byte,33>;
using Key = std::array<unsigned short,17>;
struct Rng {
    std::uint64_t seed;
    U bits() {
        auto z = (seed += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return U((z ^ (z >> 31)) >> 32);
    }
    U below(U n) {
        // Multiply-high draw with the incomplete residue range removed.
        std::uint64_t z=std::uint64_t(bits())*n;
        if(U(z)<n) {
            U threshold=U(-n)%n;
            while(U(z)<threshold) z=std::uint64_t(bits())*n;
        }
        return U(z>>32);
    }
    double uniform() { return (bits()+0.5) / 4294967296.; }
};
inline int clamp(int h) { return std::max(0, std::min(h,11)); }
inline int cover(int h) { return ((7 << h) >> 1) & 4095; }
inline int count(U hits,int mode) {
    return __builtin_popcount(mode ? hits & ~(hits << 1) : hits);
}
struct Sample {
    Path band[2];
    Words hits;
    int energy[2], mode;
    int loss() const { return energy[mode]; }
};
struct Atom {
    Program p;
    double mass;
};
enum Counter {
    POPULATIONS, SIZE, STAGES, PARTICLES, PROPOSALS, CHANGED, ACCEPTED, CROSSED, CROSSED_OK,
    SCORED, CELLS, EXCHANGE, RESAMPLED, UNIQUE, EXACT, MINIMUM, REACH, LIMITS,
    RETAIN, PREDICTIONS, COUNTERS
};
struct Solver {
    int n;
    bool isolated=true;
    long long* stats;
    Rng rng;
    int y[32];
    Words bit[16][12][12]{};
    int bridge[17][12][12]{};
    static constexpr int CAP=256;

    Solver(const Byte* rows, int length, long long* counters):
        n(length), stats(counters), rng{0x871223fe079d743dULL} {
        std::fill(stats,stats+COUNTERS,0LL);
        for(int r=0;r<n;++r) {
            y[r]=rows[33*r+32];
            for(int t=0;t<32;++t) {
                int token=rows[33*r+t];
                if(token==192) continue;
                if(t && rows[33*r+t-1]!=192) isolated=false;
                int x=token/12, h=token%12;
                for(int a=0;a<12;++a) for(int b=0;b<12;++b)
                    if(std::abs(h-a)<=1 || std::abs(h-b)<=1) bit[x][a][b][r] |= U(1)<<t;
            }
        }
        // Number of clipped proposal strings to reach endpoint b in j steps.
        for(int a=0;a<12;++a) bridge[0][a][a]=1;
        for(int j=1;j<=16;++j) for(int a=0;a<12;++a) for(int b=0;b<12;++b)
            for(int d=-1;d<=1;++d) bridge[j][a][b]+=bridge[j-1][clamp(a+d)][b];
    }
    void evaluate(Sample& p) {
        int e0=0,e1=0;
        for(int i=0;i<n;++i) {
            int a=count(p.hits[i],0)-y[i],b=count(p.hits[i],1)-y[i];
            e0+=a*a;
            e1+=b*b;
        }
        p.energy[0]=e0;
        p.energy[1]=e1;
        ++stats[SCORED];
    }
    void initialize(Sample& p) {
        for(auto& path:p.band) {
            path[0]=rng.below(12);
            for(int x=1;x<16;++x) path[x]=clamp(int(path[x-1])+int(rng.below(3))-1);
        }
        p.mode=rng.below(2);
        p.hits.fill(0);
        for(int x=0;x<16;++x) {
            auto& b=bit[x][p.band[0][x]][p.band[1][x]];
            for(int r=0;r<n;++r) p.hits[r]|=b[r];
        }
        evaluate(p);
    }
    // Reversibility at the clipped boundary makes a prefix a reversed
    // unconditional walk. Interior blocks use the exact discrete bridge.
    void redraw(Path& p,int l,int u) {
        if(l==0) {
            if(u==16) p[--u]=rng.below(12);
            for(int x=u-1;x>=0;--x) p[x]=clamp(int(p[x+1])+int(rng.below(3))-1);
        } else if(u==16) {
            for(int x=l;x<16;++x) p[x]=clamp(int(p[x-1])+int(rng.below(3))-1);
        } else {
            int b=p[u], a=p[l-1];
            for(int x=l;x<u;++x) {
                int* const den=bridge[u-x+1][a];
                int z=int(rng.below(den[b]));
                int p0=bridge[u-x][clamp(a-1)][b];
                int p1=bridge[u-x][a][b];
                a=clamp(a+(z>=p0)+(z>=p0+p1)-1);
                p[x]=a;
            }
        }
    }
    void delta(Sample& child, const Sample& p,int l,int u) {
        for(int x=l;x<u;++x) {
            int a=p.band[0][x], b=p.band[1][x];
            int c=child.band[0][x], d=child.band[1][x];
            if(a==c && b==d) continue;
            auto& f=bit[x][a][b];
            auto& g=bit[x][c][d];
            for(int r=0;r<n;++r) child.hits[r]^=f[r]^g[r];
            ++stats[CELLS];
        }
        evaluate(child);
    }
    void choose_mode(Sample& p,double beta) {
        int alt=p.energy[1]-p.energy[0];
        p.mode=(rng.uniform()<1./(1.+std::exp(std::clamp(beta*alt,-40.,40.))));
    }
    bool take(int de,double beta) {
        return de<=0 || rng.uniform()<std::exp(-beta*de);
    }
    void update(Sample& p,double beta) {
        static constexpr int lengths[16]={1,1,1,2,2,3,3,4,4,5,6,7,8,10,12,16};
        int size=lengths[rng.below(16)], l=rng.below(17-size), u=l+size, a=rng.below(2);
        Sample child=p;
        redraw(child.band[a],l,u);
        ++stats[PROPOSALS];
        if(p.band[a]==child.band[a]) return;
        ++stats[CHANGED];
        delta(child,p,l,u);
        if(take(child.loss()-p.loss(),beta)) {
            ++stats[ACCEPTED];
            p=child;
        }
    }
    void swap_tail(Sample& p) {
        int x=rng.below(15);
        if(p.band[0][x]!=p.band[1][x]) return;
        for(int i=x+1;i<16;++i) std::swap(p.band[0][i],p.band[1][i]);
        ++stats[EXCHANGE];
    }
    void cross(Sample& p,Sample& q,double beta) {
        int a=rng.below(2), b=rng.below(2), l=0,u=16;
        if(rng.below(8)) {
            int x=rng.below(15);
            if(p.band[a][x]!=q.band[b][x]) return;
            if(rng.below(2)) l=x+1;
            else u=x;
        }
        if(l==u) return;
        Sample h=p,k=q;
        for(int x=l;x<u;++x) std::swap(h.band[a][x],k.band[b][x]);
        if(h.band[a]==p.band[a]) return;
        ++stats[CROSSED];
        delta(h,p,l,u);
        delta(k,q,l,u);
        if(take(h.loss()+k.loss()-p.loss()-q.loss(),beta)) {
            ++stats[CROSSED_OK];
            p=h;
            q=k;
        }
    }
    struct Island {
        std::vector<Sample> pop;
        double logz=0., temperature=0.;
        int minloss=0;
    };
    Island population(int size,int sweeps,int maxstage) {
        Island island;
        auto& pop=island.pop;
        pop.resize(size);
        std::vector<Sample> temp(size);
        std::vector<double> w(size);
        for(auto& p:pop) initialize(p);
        double beta=0.;
        for(int stage=0;stage<maxstage;++stage) {
            int best=32768;
            for(auto& p:pop) best=std::min(best,p.loss());
            std::map<int,int> histogram;
            for(auto& p:pop) ++histogram[p.loss()-best];
            if(histogram[0]*2>=size && best==0) {
                ++stats[REACH];
                break;
            }
            if(beta>=5. || stage+1==maxstage) {
                ++stats[LIMITS];
                break;
            }
            // Choose next inverse temperature by relative ESS.
            double lo=0.,hi=5.-beta;
            for(int i=0;i<20;++i) {
                double b=(lo+hi)/2.,sum=0.,sum2=0.;
                for(auto [e,n]:histogram) {
                    double g=std::exp(-b*e);
                    sum+=n*g;
                    sum2+=n*g*g;
                }
                (sum*sum>=0.6*size*sum2 ? lo : hi)=b;
            }
            double step=std::min(5.-beta,hi);
            double sum=0.;
            for(int i=0;i<size;++i) {
                sum+=std::exp(-step*(pop[i].loss()-best));
                w[i]=sum;
            }
            island.logz+=std::log(sum/size)-step*best;
            beta+=step;
            ++stats[STAGES];
            int j=0;
            double shift=rng.uniform();
            for(int i=0;i<size;++i) {
                double target=(i+shift)*sum/size;
                while(j+1<size && w[j]<target) ++j;
                temp[i]=pop[j];
            }
            stats[RESAMPLED]+=size;
            pop.swap(temp);
            for(int turn=0;turn<sweeps;++turn) {
                for(auto& p:pop) {
                    update(p,beta);
                    if(turn%4==0) {
                        choose_mode(p,beta);
                        swap_tail(p);
                    }
                }
                if(turn%4==3) for(int i=0;i<size/2;++i) {
                    int a=rng.below(size),b=rng.below(size);
                    if(a!=b) cross(pop[a],pop[b],beta);
                }
            }
        }
        int m=32768;
        for(auto& p:pop) m=std::min({m,p.energy[0],p.energy[1]});
        island.minloss=m;
        // Integrate over both modes at the retained error level.
        for(auto& p:pop) {
            if(p.energy[0]==m && p.energy[1]==m) continue;
            p.mode=(p.energy[1]<p.energy[0]);
        }
        island.temperature=beta;
        island.logz+=beta*m;
        return island;
    }
    Program program(const Sample& s,int mode) {
        Program p{};
        for(int x=0;x<16;++x) {
            p[x]=std::min(s.band[0][x],s.band[1][x]);
            p[16+x]=std::max(s.band[0][x],s.band[1][x]);
        }
        p[32]=Byte(mode);
        return p;
    }
    std::vector<Atom> pool(bool fast) {
        const int m=fast?2:8, size=fast?512:1536, sweeps=fast?10:18;
        stats[POPULATIONS]=m;
        stats[SIZE]=size;
        stats[PARTICLES]=m*size;
        std::vector<Island> islands;
        int best=32768;
        for(int i=0;i<m;++i) {
            islands.push_back(population(size,sweeps,32));
            best=std::min(best,islands.back().minloss);
        }
        stats[MINIMUM]=best;
        double maxlog=-std::numeric_limits<double>::infinity();
        for(const auto& island:islands) if(island.minloss==best)
            maxlog=std::max(maxlog,island.logz);
        std::map<Key,Atom> unique;
        double total=0.;
        for(auto& island:islands) if(island.minloss==best) {
            double factor=std::exp(island.logz-maxlog);
            for(auto& s:island.pop) {
                if(s.loss()!=best) continue;
                if(best==0) ++stats[EXACT];
                for(int mode=0;mode<2;++mode) if(s.energy[mode]==best) {
                    auto p=program(s,mode);
                    Key key{};
                    for(int x=0;x<16;++x) key[x]=cover(p[x])|cover(p[x+16]);
                    key[16]=mode;
                    double gap=std::abs(s.energy[0]-s.energy[1]);
                    double weight=factor/(1+std::exp(-island.temperature*gap));
                    auto& atom=unique[key];
                    atom.p=p;
                    atom.mass+=weight;
                    total+=weight;
                }
            }
        }
        std::vector<Atom> ans;
        stats[UNIQUE]=unique.size();
        const int cap=fast?96:CAP;
        if(int(unique.size())<=cap) {
            for(auto& it:unique) ans.push_back({it.second.p,it.second.mass/total});
        } else {
            // Systematic compression of the empirical predictive distribution.
            // Preserve exact equal mode mass on separated-pulse transcripts.
            double shift=rng.uniform(), sum=0.;
            int index=0;
            int stride=isolated?2:1;
            int draws=cap/stride;
            for(auto& [key,atom]:unique) {
                if(isolated && atom.p[32]!=0) continue;
                sum+=stride*atom.mass;
                int a=index;
                while(index<draws && (index+shift)*total/draws < sum) ++index;
                if(index>a) {
                    double w=double(index-a)/cap;
                    ans.push_back({atom.p,w});
                    if(isolated) {
                        auto twin=atom.p;
                        twin[32]=1;
                        ans.push_back({twin,w});
                    }
                }
            }
        }
        stats[RETAIN]=ans.size();
        return ans;
    }
};
// Uniform-site exact agreement on an independent 48-pulse word. Four
// states remember the two most recent hit bits. The other coordinate
// records their cumulative output difference.
double agreement(int n10,int n01,int n11,int m1,int m2) {
    if(!m1 && !m2) {
        // Equal counts require k first-only and k second-only pulses.
        double same=1.-(n10+n01)/192., both=n10*n01/(192.*192.);
        double mass=0., term=1.;
        for(int k=0;k<=24;++k) {
            mass+=term*std::pow(same,48-2*k);
            term*=both*(48-2*k)*(47-2*k)/((k+1)*(k+1));
        }
        return mass;
    }
    if(!n10 && !n01 && m1==m2) return 1.;
    double probs[4]={(192-n10-n01-n11)/192.,n10/192.,n01/192.,n11/192.};
    double f[2][4][101]{};
    f[0][0][50]=1.;
    int active=0;
    for(int t=1;t<=48;++t) {
        for(int v=0;v<4;++v) {
            int a=(v&1),b=(v>>1);
            int da=m1?0:a,db=m2?0:b;
            auto r0=f[active][0]+50-a+b;
            auto r1=f[active][1]+50-da+b;
            auto r2=f[active][2]+50-a+db;
            auto r3=f[active][3]+50-da+db;
            auto out=f[1-active][v]+50;
            for(int d=-t;d<=t;++d) out[d]=probs[v]*(r0[d]+r1[d]+r2[d]+r3[d]);
        }
        active=1-active;
    }
    double result=0.;
    for(int i=0;i<4;++i) result+=f[active][i][50];
    return result;
}
} // namespace pooled

extern "C" int pooled_fit(const std::uint8_t* rows,int n,int fast,std::uint8_t* out,
                          double* weights,long long* counters) {
    if(!rows || !out || !weights || !counters || n<1 || n>32) return -1;
    for(int r=0;r<n;++r) {
        for(int i=0;i<32;++i) if(rows[33*r+i]>192) return -1;
        if(rows[33*r+32]>32) return -1;
    }
    pooled::Solver engine(rows,n,counters);
    auto bank=engine.pool(fast!=0);
    for(std::size_t i=0;i<bank.size();++i) {
        std::copy(bank[i].p.begin(),bank[i].p.end(),out+33*i);
        weights[i]=bank[i].mass;
    }
    return int(bank.size());
}


extern "C" int pooled_medoid(const std::uint8_t* data,const double* weights,int n,
                             double* score,long long* signatures) {
    if(!data || !weights || !score || !signatures || n<1 || n>256) return -1;
    std::vector<std::array<unsigned short,16>> masks(n);
    std::vector<int> area(n);
    for(int i=0;i<n;++i) {
        score[i]=weights[i];
        for(int x=0;x<16;++x) {
            auto a=data[33*i+x],b=data[33*i+x+16];
            if(a>11 || b>11 || data[33*i+32]>1) return -1;
            masks[i][x]=pooled::cover(a)|pooled::cover(b);
            area[i]+=__builtin_popcount(masks[i][x]);
        }
    }
    std::map<int,double> memo;
    for(int i=0;i<n;++i) for(int j=0;j<i;++j) {
        int both=0;
        for(int x=0;x<16;++x) both+=__builtin_popcount(masks[i][x]&masks[j][x]);
        int a=area[i]-both,b=area[j]-both;
        int m=data[33*i+32],k=data[33*j+32];
        if(m>k || (m==k && a>b)) {
            std::swap(a,b);
            std::swap(m,k);
        }
        int key=a+(b<<8)+((m||k?both:0)<<16)+(m<<24)+(k<<25);
        auto it=memo.find(key);
        if(it==memo.end()) it=memo.emplace(key,pooled::agreement(a,b,both,m,k)).first;
        score[i]+=weights[j]*it->second;
        score[j]+=weights[i]*it->second;
    }
    *signatures=memo.size();
    return int(std::max_element(score,score+n)-score);
}
