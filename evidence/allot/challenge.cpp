// Structured tally probes, conditional integer sampling and a one-rule decision.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace challenge {
using namespace std;
using Vec=array<int,16>;
using Bits=array<int,8>;
using Real=array<double,16>;
using Byte=uint8_t;
using Bank=array<double,7>;
using Mode=array<double,4>;
constexpr int LIMIT=32;
constexpr double sd=.18,v=sd*sd;
struct Work {
    int64_t updates=0,clones=0,distinct=0,lines=0,attempt=0,rejected=0,moves=0,
        offers=0,skipped=0,entropy=0,predictions=0,draws=0,tests=0,
        duplicates=0,refits=0,proxy=0,truths=0,examined=0,accept=0;
};
inline int signbit(int value,int axis){return 2*((value>>axis)&1)-1;}
inline int dot(int code,const Vec& w) {
    int t=0;
    for(int i=0;i<16;i++)t+=signbit(code,i)*w[i];
    return t;
}
inline int code(int a,int b){return (255^a)|(b<<8);}
inline Vec static_rule(int i,int j) {Vec w{};w[i]=w[8+j]=1;return w;}

struct Probe {
    int size=0;bool column=false;
    array<int,3> pair{},mult{};
    bool operator<(const Probe& x)const {
        if(column!=x.column)return column<x.column;
        if(pair!=x.pair)return pair<x.pair;
        return mult<x.mult;
    }
    bool operator==(const Probe& x)const {
        return size==x.size&&column==x.column&&pair==x.pair&&mult==x.mult;
    }
    int count(int law,int mask)const {
        int total=0;
        for(int i=0;i<size;i++) {
            if(mask>>i&1)total+=mult[i];
            else if(law==2&&column)break;
        }
        return total;
    }
    int eval(int law,const Vec& w)const {
        int mask=0;
        for(int i=0;i<size;i++)mask|=(dot(pair[i],w)>=0)<<i;
        return count(law,mask);
    }
    int anchor()const{return column?pair[0]>>8:255^(pair[0]&255);}
    int other(int i)const{return column?255^(pair[i]&255):pair[i]>>8;}
    void change(int i,int other){
        int a=anchor();
        pair[i]=column?code(other,a):code(a,other);
    }
};
struct Head {
    double b=8,a=2.5;
    double operator()(int q)const{return b+a*q;}
};
struct Observations {
    double sum=0,sum2=0;
    int n=0;
    void add(double y){sum+=y;sum2+=y*y;++n;}
};
struct Regression {
    double sc=0,scc=0,scy=0,score=0;
    void add(int c,double y,const Observations& obs) {
        sc+=c; scc+=c*c; scy+=c*y;
        double n=obs.n;
        double xx=scc-sc*sc/n,xy=scy-sc*obs.sum/n,yy=obs.sum2-obs.sum*obs.sum/n;
        // Integrate the slope on [2,3] after eliminating the intercept.
        // Include an approximate intercept truncation factor.
        if(xx<1e-10) {
            score=-yy/(2*v)-.5*log(n);
            return;
        }
        double ahat=xy/xx;
        double b=obs.sum/n-ahat*sc/n;
        double sa=sd/sqrt(xx),sb=sd*sqrt(1/n+sc*sc/(n*n*xx));
        auto mass=[](double x,double lo,double hi,double s) {
            double left=(lo-x)*.7071067811865475/s,right=(hi-x)*.7071067811865475/s;
            double z=.5*(left>=0?erfc(left)-erfc(right):erfc(-right)-erfc(-left));
            if(z>1e-200)return log(z);
            double x0=max(left,-right);
            return -x0*x0-log(1+x0)-1.2655;
        };
        score=-(yy-xy*ahat)/(2*v)-.5*log(n)+log(2.506628274631*sa)
              +mass(ahat,2,3,sa)+mass(b,6,10,sb);
    }
    Head head(const Observations& obs)const {
        double n=obs.n;
        double a=(scy-sc*obs.sum/n+.25)/(scc-sc*sc/n+.1);
        return {(obs.sum-a*sc)/n,a};
    }
    Head sample(const Observations& obs,mt19937& rng,normal_distribution<double>& gauss)const {
        double n=obs.n,xx=scc-sc*sc/n,xy=scy-sc*obs.sum/n;
        Head h;
        for(int i=0;i<12;++i) {
            h.a=xx>1e-9?xy/xx+sd*gauss(rng)/sqrt(xx):uniform_real_distribution<double>(2,3)(rng);
            h.b=obs.sum/n-h.a*sc/n+sd*gauss(rng)/sqrt(n);
            if(h.b>=6&&h.b<=10&&h.a>=2&&h.a<=3)return h;
        }
        h.a=clamp(h.a,2.,3.);
        h.b=clamp(obs.sum/n-h.a*sc/n,6.,10.);
        return h;
    }
};

struct Atom {
    Vec w{};
    array<int16_t,3*LIMIT> margin{};
    Regression fit;
    array<Byte,LIMIT> counts{};
};
struct Clause {
    int index[3],sign[3],n=0;
    bool either=false,possible=false;
    void init(int law,const Probe& q,int t,int observed) {
        int first=-1;
        for(int value=0;value<(1<<q.size);++value)
            if(q.count(law,value)==observed){
                if(first<0)first=value;
                else if(!q.column||law!=2) {
                    if((first^value)!=7)throw runtime_error("unexpected ambiguity");
                    either=true;
                }
            }
        if(first<0)return;
        possible=true;
        for(int j=0;j<q.size;++j) {
            index[n]=3*t+j; sign[n]=(first>>j&1)?1:-1; ++n;
            if(q.column&&law==2&&!(first>>j&1))break;
        }
    }
};

struct Sample {
    int law; Vec w;Head meter;
};
struct Item {
    int law=0; Vec w{};
    bool operator<(const Item& a)const{return law==a.law?w<a.w:law<a.law;}
    bool operator==(const Item& a)const{return law==a.law&&w==a.w;}
};

struct State {
    int n=0,sign=1,N,sweeps;
    mt19937 rng;
    normal_distribution<double> normal;
    vector<Atom> pool[2];
    vector<Atom> fixed;
    double logmass[2]{};
    Mode modes{};
    vector<double> fixedmass;
    array<Probe,LIMIT> queries{};
    array<double,LIMIT> answers{};
    int16_t direction[16][3*LIMIT]{};
    Clause rule[2][LIMIT][7]{};
    Observations obs;
    Work work;
    int uniform(int m){return uniform_int_distribution<int>(0,m-1)(rng);}
    double random(){return generate_canonical<double,53>(rng);}
    State(bool planning):N(4096),sweeps(planning?32:44),rng(planning?779137:329683) {
        for(auto& b:pool) {
            b.resize(N);
            for(auto& a:b)for(int& t:a.w)t=uniform(129)-64;
        }
        fixed.resize(50);fixedmass.resize(50);
        fixed[0].w=static_rule(0,0);
        for(int i=1;i<8;i++)for(int j=1;j<8;j++)fixed[7*(i-1)+j].w=static_rule(i,j);
    }
    void move(Atom& a,int law) {
        int literal[3*LIMIT],want[3*LIMIT],L=0,D=0;
        const Clause* ambiguous[LIMIT];
        for(int i=0;i<n;i++) {
            auto& c=rule[law-2][i][a.counts[i]];
            if(!c.possible)throw runtime_error("impossible tally");
            if(c.either)ambiguous[D++]=&c;
            else for(int j=0;j<c.n;j++) {
                literal[L]=c.index[j];want[L]=c.sign[j]; ++L;
            }
        }
        for(int j=0;j<sweeps;j++) {
            int u=uniform(16),r=uniform(4);
            int d=r<2?0:r==2?1:-1;
            int o=(u+1+uniform(15))%16;
            int lo=-64-a.w[u],hi=64-a.w[u];
            if(d) {
                lo=max(lo,-64-d*a.w[o]);
                hi=min(hi,64-d*a.w[o]);
            }
            int16_t delta[3*LIMIT];
            for(int i=0;i<3*n;i++)delta[i]=direction[u][i]+d*direction[o][i];
            for(int i=0;i<L;++i) {
                int k=literal[i],s=want[i],slope=s*delta[k];
                int z=s==1?a.margin[k]:-1-a.margin[k];
                if(slope>0)lo=max(lo,-(z>>(slope-1)));
                if(slope<0)hi=min(hi,z>>(-slope-1));
            }
            ++work.lines;
            if(hi<0||lo>0)throw runtime_error("inconsistent line");
            if(hi==lo)continue;
            for(int attempt=0;attempt<6;++attempt) {
                int t=lo+uniform(hi-lo+1);
                ++work.attempt;
                bool ok=true;
                for(int i=0;i<D&&ok;i++) {
                    auto& c=*ambiguous[i];
                    int hits=0;
                    for(int k=0;k<3;k++) {
                        int h=c.index[k];
                        hits+=((a.margin[h]+t*delta[h]>=0)==(c.sign[k]==1));
                    }
                    ok=hits==0||hits==3;
                }
                if(!ok){++work.rejected;continue;}
                if(t) {
                    ++work.moves;
                    a.w[u]+=t;
                    a.w[o]+=t*d;
                    for(int k=0;k<3*n;k++)a.margin[k]+=t*delta[k];
                }
                break;
            }
        }
    }
    void update(int law,double y) {
        int q=n-1;
        auto& source=pool[law-2];
        const auto& probe=queries[q];
        vector<double> scores;
        double best=-1.e300;
        for(auto& a:source) {
            int mask=0;
            for(int j=0;j<probe.size;j++) {
                a.margin[q*3+j]=dot(probe.pair[j],a.w);
                mask|=(a.margin[q*3+j]>=0)<<j;
            }
            a.counts[q]=probe.count(law,mask);
            double previous=a.fit.score;
            a.fit.add(a.counts[q],y,obs);
            double inc=a.fit.score-previous;
            best=max(best,inc);
            scores.push_back(inc);
            ++work.updates;
        }
        if(q==0) {logmass[law-2]=best;return;}
        double total=0;
        for(double& score:scores) {total+=exp(score-best);score=total;}
        logmass[law-2]+=best+log(total/N);
        double first=random();
        int j=0,before=-1;
        vector<Atom> next;
        next.reserve(N);
        for(int i=0;i<N;i++) {
            double goal=total*(i+first)/N;
            while(j+1<N&&scores[j]<=goal)++j;
            work.distinct+=before!=j;before=j;
            next.push_back(source[j]);
            ++work.clones;
            move(next.back(),law);
        }
        shuffle(next.begin(),next.end(),rng);
        source.swap(next);
    }
    void append(const Probe& q,double price) {
        if(n==0)sign=price<0?-1:1;
        double y=sign*price;
        for(int i=0;i<q.size;i++)for(int j=0;j<16;j++)direction[j][3*n+i]=signbit(q.pair[i],j);
        for(int law=2;law<=3;++law)for(int c=0;c<=6;c++)rule[law-2][n][c].init(law,q,n,c);
        answers[n]=y;
        queries[n++]=q;
        obs.add(y);
        for(auto& a:fixed) {
            a.fit.add(q.eval(0,a.w),y,obs);
            ++work.updates;
        }
        update(2,y);update(3,y);
        double peak=max(logmass[0],logmass[1]);
        for(auto& a:fixed)peak=max(peak,a.fit.score);
        modes={0,0,exp(logmass[0]-peak),exp(logmass[1]-peak)};
        for(int i=0;i<50;i++) {
            fixedmass[i]=exp(fixed[i].fit.score-peak)*(i?1./49:2.);
            modes[!!i]+=fixedmass[i];
        }
        double total=accumulate(modes.begin(),modes.end(),0.);
        for(auto& a:modes)a/=total;
        for(auto& a:fixedmass)a/=total;
    }
    Sample draw(bool rates=true) {
        double u=random();
        int law=0;
        while(law<3&&u>=modes[law])u-=modes[law++];
        const Atom* a=nullptr;
        if(law<2) {
            int i=law;
            while(i<49&&u>=fixedmass[i])u-=fixedmass[i++];
            a=&fixed[i];
        }else a=&pool[law-2][uniform(N)];
        ++work.draws;
        return {law,a->w,rates?a->fit.sample(obs,rng,normal):Head{}};
    }
    struct Lookup {
        int law;
        Real ray{};
        int16_t req[256],slot[256];
        Lookup(int law,const Vec& w):law(law) {
            double norm=0;
            for(double t:w)norm+=t*t;
            norm=1./sqrt(max(1.,norm));
            for(int h=0;h<16;h++)ray[h]=w[h]*norm;
            int u=0,v=0;
            for(int i=0;i<8;i++) {u-=w[i];v-=w[8+i];}
            req[0]=u;slot[0]=v;
            for(int j=1;j<256;j++){
                int i=__builtin_ctz(j);
                req[j]=req[j&(j-1)]+2*w[i];
                slot[j]=slot[j&(j-1)]+2*w[8+i];
            }
        }
    };
    double information(const Probe& q,const vector<Lookup>& cloud,int size) {
        int codes[2][8]{};
        for(int mask=0;mask<8;mask++){
            codes[0][mask]=q.count(0,mask);
            codes[1][mask]=q.count(2,mask);
        }
        double sums[7][16]{};
        int counts[4][7]{},labels[4]{},total[7]{};
        int a=q.anchor(),b=q.other(0),c=q.other(1),d=q.other(2);
        for(int j=0;j<size;j++) {
            const auto& x=cloud[j];
            int mask;
            if(q.column) {
                int h=x.slot[a];
                mask=(x.req[b]<=h)+2*(x.req[c]<=h)+4*(x.req[d]<=h);
            }else {
                int h=x.req[a];
                mask=(x.slot[b]>=h)+2*(x.slot[c]>=h)+4*(x.slot[d]>=h);
            }
            int result=codes[x.law==2][mask];
            for(int h=0;h<16;h++)sums[result][h]+=x.ray[h];
            ++counts[x.law][result];++labels[x.law];++total[result];
        }
        double H=0,within=0;
        for(int i=0;i<7;i++)if(total[i])H-=total[i]*log(double(total[i])/size);
        for(int k=0;k<4;k++)for(int h:counts[k])if(h)within-=h*log(double(h)/labels[k]);
        ++work.entropy;work.predictions+=size;
        double gain=0.,whole=size*1.;
        for(int h=0;h<16;h++) {
            double mean=0;
            for(int c=0;c<7;c++)if(total[c]) {
                gain+=sums[c][h]*sums[c][h]/total[c];
                mean+=sums[c][h];
            }
            gain-=mean*mean/size;
            whole-=mean*mean/size;
        }
        double ident=3.2;
        // Once all contenders agree, prefer a wide calibration span.
        return 1.8*gain/max(0.01,whole)+(H+ident*(H-within)+1.e-7*(total[0]+total[6]))/size;
    }
    Probe propose(double* stats) {
        constexpr int small=256,full=1536;
        vector<Lookup> cloud;
        cloud.reserve(full);
        for(int j=0;j<full;++j) {
            auto s=draw(false);
            cloud.emplace_back(s.law,s.w);
        }
        double rx[256]{},sx[256]{};
        for(int j=0;j<small;j++)for(int i=0;i<256;i++){
            rx[i]+=cloud[j].req[i];sx[i]+=cloud[j].slot[i];
        }
        int near[2][256][32];
        vector<Probe> menu;
        for(int col=0;col<2;col++)for(int a=0;a<256;a++) {
            array<pair<double,int>,256> list;
            for(int t=0;t<256;t++)list[t]={abs((col?sx[a]-rx[t]:sx[t]-rx[a])+.5*small),t};
            partial_sort(list.begin(),list.begin()+32,list.end());
            for(int j=0;j<32;j++)near[col][a][j]=list[j].second;
            for(int j=0;j<5;j++) {
                Probe p;p.size=3;p.column=col;p.mult={1,2,3};
                shuffle(p.mult.begin(),p.mult.end(),rng);
                array<int,3> selected{};
                for(int i=0;i<3;i++) {
                    int id;
                    do id=j==0?uniform(256):near[col][a][uniform(j==1?6:j==2?12:32)];
                    while(find(selected.begin(),selected.begin()+i,id)!=selected.begin()+i);
                    selected[i]=id;
                    p.pair[i]=col?code(id,a):code(a,id);
                }
                menu.push_back(p);
            }
        }
        vector<pair<double,Probe>> order;
        auto offer=[&](const Probe& p) {
            ++work.offers;
            if(p.pair[0]==p.pair[1]||p.pair[1]==p.pair[2]||p.pair[0]==p.pair[2]||
               find(queries.begin(),queries.begin()+n,p)!=queries.begin()+n) {
                ++work.skipped;return;
            }
            order.emplace_back(-information(p,cloud,small),p);
        };
        for(const auto& p:menu)offer(p);
        sort(order.begin(),order.end());
        int elites=min<int>(12,order.size());
        for(int j=0;j<elites;j++) {
            Probe p=order[j].second;
            for(int k=0;k<3;k++)for(int t:near[p.column][p.anchor()]) {
                Probe u=p;u.change(k,t);offer(u);
            }
        }
        sort(order.begin(),order.end());
        auto last=unique(order.begin(),order.end());
        order.erase(last,order.end());
        if(order.empty())throw runtime_error("empty menu");
        double best=-1.;
        Probe chosen;
        for(int j=0;j<min(96,int(order.size()));j++) {
            auto& p=order[j].second;
            double score=information(p,cloud,full);
            if(score>best){best=score;chosen=p;}
        }
        stats[0]=best;stats[1]=order.size();
        for(int j=0;j<4;j++)stats[j+2]=modes[j];
        return chosen;
    }
    struct Goal {
        int nr,ns,r[8],s[12];
        int eval(const Lookup& a)const {
            if(a.law<2) {
                int result=0;
                for(int j=0;j<min(nr,ns);j++)result+=a.req[r[j]]<=a.slot[s[j]];
                return result;
            }
            if(a.law==2) {
                int t=0;
                for(int j=0;t<nr&&j<ns;j++)t+=a.req[r[t]]<=a.slot[s[j]];
                return t;
            }
            // Bit-parallel prefix-increment DP for ordered assignments.
            unsigned state=0;
            for(int j=0;j<ns;j++) {
                unsigned mask=0;
                int q=a.slot[s[j]];
                for(int i=0;i<nr;i++)mask|=unsigned(a.req[r[i]]<=q)<<i;
                unsigned z=state|mask;
                state=z&~(z-((state<<1)|1u));
            }
            return __builtin_popcount(state);
        }
    };
    static Vec rounded(const Real& center,double scale) {
        Vec w{};
        double peak=0;
        for(double d:center)peak=max(peak,abs(d));
        for(int k=0;k<16;k++)w[k]=int(round(scale*center[k]/max(peak,1.e-9)));
        return w;
    }
    Item select(double* stats) {
        constexpr int goals=1280,draws=1024;
        vector<Goal> tasks(goals);
        for(auto& g:tasks) {
            g.nr=7+uniform(2);g.ns=7+uniform(6);
            for(int& i:g.r)i=uniform(256);
            for(int& i:g.s)i=uniform(256);
        }
        vector<array<double,draws>> targets(goals);
        for(int j=0;j<draws;j++) {
            Sample s=draw();
            Lookup a(s.law,s.w);
            for(int i=0;i<goals;i++)targets[i][j]=s.meter(tasks[i].eval(a));
        }
        work.truths+=goals*draws;
        for(auto& x:targets)sort(x.begin(),x.end());
        vector<Item> candidates;
        for(int j=0;j<50;j++)candidates.push_back({int(j>0),fixed[j].w});
        for(int law=2;law<=3;++law)if(modes[law]>=1.e-6) {
            Real center{},normal{},rescaled{};
            for(auto& a:pool[law-2]) {
                double l2=0,m=1;
                for(int j:a.w) {l2+=j*j;m=max(m,double(abs(j)));}
                for(int j=0;j<16;j++) {
                    center[j]+=a.w[j];
                    normal[j]+=a.w[j]/sqrt(max(1.,l2));
                    rescaled[j]+=a.w[j]/m;
                }
            }
            for(auto& c:{center,normal,rescaled})for(int m=32;m<=64;m++)
                candidates.push_back({law,rounded(c,m)});
            for(int j=0;j<96;j++) {
                const auto& a=pool[law-2][uniform(N)];
                candidates.push_back({law,a.w});
                Real partial{};
                double f=uniform_real_distribution<double>(.05,.75)(rng);
                for(int i=0;i<16;i++)partial[i]=(1.-f)*center[i]/N+f*a.w[i];
                candidates.push_back({law,rounded(partial,64)});
            }
        }
        struct Record {
            int hits;
            double err;
            Item item;
            bool operator<(const Record& other)const {
                if(hits!=other.hits)return hits>other.hits;
                if(err!=other.err)return err<other.err;
                return item<other.item;
            }
        };
        vector<Record> ranking;
        vector<Item> evaluated;
        for(int round=0;round<6;round++) {
            work.tests+=candidates.size();
            sort(candidates.begin(),candidates.end());
            auto last=unique(candidates.begin(),candidates.end());
            work.duplicates+=candidates.end()-last;
            candidates.erase(last,candidates.end());
            for(auto& c:candidates) {
                if(binary_search(evaluated.begin(),evaluated.end(),c)){++work.duplicates;continue;}
                Regression f;
                for(int j=0;j<n;j++) {
                    double x=queries[j].eval(c.law,c.w);
                    f.sc+=x;f.scc+=x*x;f.scy+=x*answers[j];
                }
                ++work.refits;
                Head meter=f.head(obs);
                double err=obs.sum2+meter.b*meter.b*n+meter.a*meter.a*f.scc+2*meter.a*meter.b*f.sc
                           -2*meter.b*obs.sum-2*meter.a*f.scy;
                Lookup lut(c.law,c.w);
                int sum=0;
                for(int j=0;j<goals;j++) {
                    double prediction=meter(tasks[j].eval(lut));
                    const auto& values=targets[j];
                    sum+=upper_bound(values.begin(),values.end(),prediction+.9)
                         -lower_bound(values.begin(),values.end(),prediction-.9);
                }
                work.proxy+=goals;
                ranking.push_back({sum,err,c});
            }
            sort(ranking.begin(),ranking.end());
            if(round==5||ranking.front().item.law<2)break;
            evaluated.insert(evaluated.end(),candidates.begin(),candidates.end());
            sort(evaluated.begin(),evaluated.end());
            candidates.clear();
            int span=round<2?4:(round==2?2:1);
            for(int j=0;j<3;j++) {
                const Item& top=ranking[j].item;
                if(top.law<2)continue;
                for(int i=0;i<16;i++)for(int delta:{-span,-1,1,span}) {
                    Item child=top;child.w[i]+=delta;
                    ++work.examined;
                    if(abs(child.w[i])<=64){candidates.push_back(child);++work.accept;}
                }
            }
        }
        stats[0]=ranking.front().hits;stats[1]=draws*goals;
        for(int j=0;j<4;j++)stats[j+2]=modes[j];
        return ranking.front().item;
    }
};
}
extern "C" {
using challenge::State;
void* ac_new(int planning) {
    try {return new State(planning!=0);}catch(...){return nullptr;}
}
void ac_delete(void* ptr) {delete static_cast<State*>(ptr);}
int ac_add(void* ptr,const int* d,double y){
    try {
        auto& e=*static_cast<State*>(ptr);
        if(e.n>=32||!std::isfinite(y))return 1;
        challenge::Probe q;
        q.size=d[0];q.column=d[1];
        if(q.size<0||q.size>3)return 1;
        for(int i=0;i<q.size;i++){q.pair[i]=d[2+i];q.mult[i]=d[5+i];}
        e.append(q,y);
        return 0;
    }catch(...){return 2;}
}
int ac_propose(void* ptr,int* d,double* stats) {
    try {
        auto q=static_cast<State*>(ptr)->propose(stats);
        d[0]=q.size;d[1]=q.column;
        for(int i=0;i<3;i++){d[2+i]=q.pair[i];d[5+i]=q.mult[i];}
        return 0;
    }catch(...){return 1;}
}
int ac_select(void* ptr,int* weights,double* stats) {
    try {
        auto item=static_cast<State*>(ptr)->select(stats);
        std::copy(item.w.begin(),item.w.end(),weights);
        return item.law;
    }catch(...){return -1;}
}
void ac_stats(void* ptr,int64_t* out) {
    auto& s=*static_cast<State*>(ptr);
    auto& w=s.work;
    int64_t data[]={w.updates,w.clones,w.distinct,w.lines,w.attempt,w.rejected,w.moves,
                    w.offers,w.skipped,w.entropy,w.predictions,w.draws,w.tests,w.duplicates,
                    w.refits,w.proxy,w.truths,w.examined,w.accept,s.n,s.N,s.sweeps};
    std::copy(std::begin(data),std::end(data),out);
}
}
