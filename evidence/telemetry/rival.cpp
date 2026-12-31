// Independent finite-prior pressure test for pair-event loggers.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <sstream>
#include <vector>
using namespace std;
namespace {
using U=uint64_t;
constexpr int N=120, K=16, T=8, MAX=32;
struct Bits {
    U a=0,b=0;
    inline bool has(int j) const{return ((j<64?a:b)>>(j&63))&1;}
    inline void set(int j){(j<64?a:b)|=U(1)<<(j&63);}
    inline void toggle(int j){(j<64?a:b)^=U(1)<<(j&63);}
    inline bool hit(Bits m) const{return ((a&m.a)|(b&m.b))!=0;}
    inline int size() const{return __builtin_popcountll(a)+__builtin_popcountll(b);}
    bool operator==(Bits m) const{return a==m.a&&b==m.b;}
    bool operator<(Bits m) const{return a!=m.a?a<m.a:b<m.b;}
    inline int nth(int n) const {
        int base=0,t=__builtin_popcountll(a); U mask=a;
        if(n>=t){n-=t;mask=b;base=64;}
        while(n-->0)mask&=mask-1;
        return base+__builtin_ctzll(mask);
    }
};
struct Graph {
    bool posted=false;
    Bits active;
    bool operator<(const Graph& r) const{return posted==r.posted?active<r.active:posted<r.posted;}
    bool operator==(const Graph& r) const{return posted==r.posted&&active==r.active;}
};
struct RNG {
    mt19937_64 engine;
    explicit RNG(U seed):engine(seed){}
    double u(){return double(engine()>>11)*0x1.0p-53;}
    int get(int n){return int((__uint128_t(engine())*n)>>64);}
    int off(Bits h){int i;do{i=get(N);}while(h.has(i));return i;}
    Bits graph(){
        Bits h;
        for(int i=0;i<K;i++)h.set(off(h));
        return h;
    }
    int mask(int k){
        int v=0;
        for(int i=0;i<k;){
            int t=1<<get(16);
            if(!(v&t)){v|=t;i++;}
        }
        return v;
    }
};
struct Tables {
    array<int,N> edge;
    Bits cat[65536];
    double log_count=0;
    double a[18],b[18],la[18],lb[18],na[18],nb[18];
    Tables(){
        int k=0;
        for(int i=0;i<16;i++)for(int j=i+1;j<16;j++)edge[k++]=(1<<i)|(1<<j);
        for(int r=0;r<65536;r++)for(int i=0;i<N;i++)
            if((r&edge[i])==edge[i])cat[r].set(i);
        for(int j=0;j<K;j++)log_count+=log(double(N-j)/(j+1));
        k=0;
        for(int flip:{0,1})for(int f:{2,5,10})for(int m:{2,5,10}){
            a[k]=(flip?100-f:f)/100.;
            b[k]=(flip?m:100-m)/100.;
            la[k]=log(a[k]); lb[k]=log(b[k]); na[k]=log(1-a[k]); nb[k]=log(1-b[k]);
            k++;
        }
    }
};
const Tables& tables(){static const Tables t;return t;}
struct Work {
    U eval[2]{},cache[2]{},propose[2]{},accept[2]{},same[2]{};
    U cooling[2]{},resampled[2]{},search[2]{},local[2]{};
    U tests=0,probe_steps=0,pruned=0,entropy_bins=0,projection=0,goal_frames=0,starts=0;
};
struct Likelihood {
    double score=0,low=0,high=0,flip=0;
};
// A graph's calibration posterior depends only on its event counts in
// the positive and negative displayed frames.
struct Tape {
    const Tables& t;
    Work& w;
    int n,ones=0,stride;
    int label[MAX]{};
    Bits delta[MAX][T][T]; // reset or previous nonempty latch, current step
    U hit[N][4]{},truth[4]{};
    vector<Likelihood> likelihood;
    struct Saved {Bits bits; int idx=-1;};
    static constexpr int C=1<<15;
    vector<Saved> cache;
    Tape(int n,const int* x,const int* y,Work& w):t(tables()),w(w),n(n),cache(2*C) {
        for(int i=0;i<n;i++)for(int j=0;j<T;j++){
            int s=T*i+j;
            ones+=y[s];
            label[i]|=y[s]<<j;
            truth[s/64]|=U(y[s])<<(s%64);
            for(int l=0;l<=j;l++)
                delta[i][j][l]=t.cat[x[s]^(l?x[T*i+l-1]:0)];
            for(int e=0;e<N;e++)if(delta[i][j][j].has(e))
                hit[e][s/64]|=U(1)<<(s%64);
        }
        stride=T*n-ones+1;
        likelihood.resize((ones+1)*stride);
        for(int p=0;p<=ones;p++)for(int f=0;f<stride;f++){
            Likelihood& l=likelihood[p*stride+f];
            double u[18],mx=-1.e100;
            for(int j=0;j<18;j++){
                u[j]=p*t.lb[j]+f*t.nb[j]+(ones-p)*t.la[j]+(stride-1-f)*t.na[j];
                mx=max(mx,u[j]);
            }
            double sum=0;
            for(int j=0;j<18;j++){
                double v=exp(u[j]-mx);
                sum+=v;l.low+=v*t.a[j];l.high+=v*t.b[j];l.flip+=v*(j>=9);
            }
            l.low/=sum;l.high/=sum;l.flip/=sum;l.score=mx+log(sum/18.);
        }
    }
    inline int adjacent(Bits h) const {
        U word[4]={};
        for(int offset:{0,64}){
            U m=offset?h.b:h.a;
            for(;m;m&=m-1){
                const U* v=hit[offset+__builtin_ctzll(m)];
                for(int i=0;i<4;i++)word[i]|=v[i];
            }
        }
        int a=0,b=0;
        for(int j=0;j<4;j++){
            a+=__builtin_popcountll(word[j]&truth[j]);
            b+=__builtin_popcountll(word[j]&~truth[j]);
        }
        return a*stride+b;
    }
    inline int posted(Bits h) const {
        int p=0,f=0;
        for(int i=0;i<n;i++){
            int r=0,z=0;
            for(int j=0;j<T;j++){
                bool here=h.hit(delta[i][j][r]);
                z|=here<<j;
                r=here?j+1:r;
            }
            p+=__builtin_popcount(z&label[i]);
            f+=__builtin_popcount(z&~label[i]);
        }
        return p*stride+f;
    }
    inline int assess(Graph g){
        const Bits h=g.active;
        auto& q=cache[g.posted*C+(((h.a*0x9e3779b97f4a7c15ULL)^(h.b*0xbf58476d1ce4e5b9ULL))>>49)];
        if(q.idx>=0&&q.bits==h){w.cache[g.posted]++;return q.idx;}
        w.eval[g.posted]++;
        q.bits=h;
        return q.idx=g.posted?posted(h):adjacent(h);
    }
    const Likelihood& at(Graph g){return likelihood[assess(g)];}
    array<double,18> noise(Graph g){
        int k=assess(g),p=k/stride,f=k%stride;
        array<double,18> v;
        for(int j=0;j<18;j++)
            v[j]=exp(p*t.lb[j]+f*t.nb[j]+(ones-p)*t.la[j]+(stride-1-f)*t.na[j]-likelihood[k].score)/18.;
        return v;
    }
};
double logplus(double x,double y){
    double mx=max(x,y);
    return mx+log1p(exp(min(x,y)-mx));
}
struct Atom {
    Graph graph;
    double ll;
};
struct Cloud {
    vector<Atom> final;
    double z=-1.e90;
    void add(Atom a){final.push_back(a);z=logplus(z,a.ll);}
};
struct Anneal {
    Tape& data;
    RNG& rng;
    bool mode;
    Work& w;
    int pop,moves;
    vector<Atom> states;
    double best=-1.e100;
    Bits champion;
    Anneal(Tape& d,RNG& r,bool posted,int count,int steps):
        data(d),rng(r),mode(posted),w(d.w),pop(count),moves(steps),states(count){}
    inline double rate(Bits bits){
        double value=data.at({mode,bits}).score;
        if(value>best){best=value;champion=bits;}
        return value;
    }
    double run(){
        for(auto& a:states){
            auto h=rng.graph();
            a={{mode,h},rate(h)};
        }
        double beta=0,evidence=0;
        vector<double> cum(pop);
        vector<Atom> fresh(pop);
        while(beta<1.-1.e-12){
            double mx=-1.e90;
            for(const auto& q:states)mx=max(mx,q.ll);
            auto candidates=[&](double inc){
                double total=0,s2=0;
                for(int i=0;i<pop;i++){
                    double v=exp(inc*(states[i].ll-mx));
                    total+=v;s2+=v*v;cum[i]=total;
                }
                return total*total/s2;
            };
            double step=1-beta;
            if(candidates(step)<.62*pop){
                double a=0,b=step;
                for(int j=0;j<14;j++){
                    double p=(a+b)*.5;
                    if(candidates(p)<.62*pop)b=p;
                    else a=p;
                }
                step=min(step,max(1./32,a));
                candidates(step);
            }
            evidence+=step*mx+log(cum.back()/pop);
            beta+=step;
            w.cooling[mode]++;
            w.resampled[mode]+=pop;
            int index=0;
            double first=rng.u();
            for(int i=0;i<pop;i++){
                double thresh=(first+i)*cum.back()/pop;
                while(index+1<pop&&thresh>=cum[index])index++;
                fresh[i]=states[index];
            }
            states.swap(fresh);
            for(auto& q:states)for(int i=0;i<moves;i++){
                Bits h=q.graph.active;
                w.propose[mode]++;
                int steps=1;
                int tag=rng.get(100);
                if(tag<17)steps=2;
                if(tag<4)steps=4;
                if(tag==0)h=rng.graph();
                else for(int j=0;j<steps;j++){
                    int from=h.nth(rng.get(K)),to=rng.off(h);
                    h.toggle(from);h.set(to);
                }
                if(h==q.graph.active)w.same[mode]++;
                double ll=rate(h);
                if(ll>=q.ll || rng.u()<exp(beta*(ll-q.ll))){
                    q={{mode,h},ll};w.accept[mode]++;
                }
            }
        }
        return evidence;
    }
};
struct Summary {
    double smc=0,lower=0,weight=0;
    int local=0;
};
// Improve sparse late modes found in annealing, recording the prior
// probability of every distinct evaluated neighbor as a lower bound.
Cloud dynamic(Tape& d,RNG& random,bool posted,bool buying,Summary& stats) {
    const int particles=buying?224:512;
    const int moves=buying?17:27;
    const int runs=buying?2:3;
    vector<Atom> samples;
    vector<Atom> seeds;
    double normal=-1.e90;
    for(int j=0;j<runs;j++){
        Anneal sampler(d,random,posted,particles,moves);
        double z=sampler.run();
        normal=logplus(normal,z);
        seeds.push_back({{posted,sampler.champion},sampler.best});
        for(auto q:sampler.states){
            samples.push_back({q.graph,z-log(particles)});
            seeds.push_back(q);
        }
    }
    normal-=log(runs);
    sort(seeds.begin(),seeds.end(),[](const Atom& a,const Atom& b){
        return a.ll!=b.ll?a.ll>b.ll:a.graph<b.graph;
    });
    map<Bits,double> seen;
    vector<Bits> tried;
    vector<Bits> peaks;
    for(const auto& seed:seeds){
        Bits h=seed.graph.active;
        bool possible=true;
        for(auto top:tried)
            if(__builtin_popcountll(top.a^h.a)+__builtin_popcountll(top.b^h.b)<6){
                possible=false;break;
            }
        if(!possible)continue;
        tried.push_back(h);
        double value=seed.ll;
        seen[h]=value;
        for(int turn=0;turn<(buying?3:8);turn++){
            if(find(peaks.begin(),peaks.end(),h)!=peaks.end())break;
            peaks.push_back(h);
            Bits choice=h;
            for(int a=0;a<N;a++)if(h.has(a))
                for(int b=0;b<N;b++)if(!h.has(b)){
                    d.w.search[posted]++;
                    Bits r=h;r.toggle(a);r.set(b);
                    double v=d.at({posted,r}).score;
                    seen[r]=v;
                    if(v>value+1.e-12){choice=r;value=v;}
                }
            if(h==choice)break;
            h=choice;
        }
        if(int(tried.size())>=(buying?2:6))break;
    }
    for(const auto& seed:seeds)seen[seed.graph.active]=seed.ll;
    double lower=-1.e90;
    for(auto& q:seen)lower=logplus(lower,q.second-d.t.log_count);
    d.w.local[posted]=seen.size();
    double z=max(lower,normal);
    double fraction=exp(lower-z);
    stats={normal,lower,fraction,int(seen.size())};
    // Split between the empirical posterior and finite local support.
    // This is an approximation, with no disjoint-support assumption.
    Cloud out;
    if(fraction<1.-1.e-12){
        for(auto& sample:samples)out.add({sample.graph,sample.ll-log(runs)-normal+z+log1p(-fraction)});
    }
    for(auto& atom:seen)if(atom.second-d.t.log_count>lower-45.)
        out.add({{posted,atom.first},atom.second-d.t.log_count});
    return out;
}
struct Particle {
    Graph g;
    double low,high;
};
struct Belief {
    Summary estimates[2];
    double masses[4]{};
    double top=0,log_peak=0,entropy=0;
    int distinct=0;
    Graph frequent,map_fit;
    vector<Particle> reps;
    vector<Graph> leaders;
    Belief(Tape& tape,RNG& random,bool buying) {
        Cloud total;
        for(int i=0;i<N;i++){
            Bits h;h.set(i);
            Graph g{false,h};
            total.add({g,tape.at(g).score+(i?log(.2/119):log(.4))});
        }
        for(int i=0;i<2;i++){
            auto q=dynamic(tape,random,i,buying,estimates[i]);
            for(auto& a:q.final)total.add({a.graph,a.ll+log(.2)});
        }
        log_peak=-1.e90;
        map<Graph,double> posterior;
        for(auto a:total.final){
            Graph g=a.graph;
            int family=g.active.size()==1?int(!g.active.has(0)):2+int(g.posted);
            double v=exp(a.ll-total.z);
            posterior[g]+=v;masses[family]+=v;
            double score=tape.at(g).score;
            score+=family==0?log(.4):family==1?log(.2/119):log(.2)-tape.t.log_count;
            if(score>log_peak+1.e-12 || (abs(score-log_peak)<1.e-12&&g<map_fit)){
                log_peak=score;map_fit=g;
            }
        }
        vector<Atom> ordered;
        for(auto& item:posterior){
            ordered.push_back({item.first,item.second});
            if(item.second>0)entropy-=item.second*log(item.second);
        }
        distinct=ordered.size();
        sort(ordered.begin(),ordered.end(),[](const Atom& a,const Atom& b){
            return a.ll!=b.ll?a.ll>b.ll:a.graph<b.graph;
        });
        top=ordered[0].ll;frequent=ordered[0].graph;
        for(int i=0;i<min(32,distinct);i++)leaders.push_back(ordered[i].graph);
        // Stratification with a fresh uniform in each equal-mass stratum.
        int size=buying?448:512,index=0;
        double c=ordered[0].ll;
        for(int i=0;i<size;i++){
            double q=(i+random.u())/size;
            while(index+1<distinct&&c<=q)c+=ordered[++index].ll;
            auto g=ordered[index].graph;
            const auto& p=tape.at(g);
            reps.push_back({g,p.low,p.high});
        }
    }
};
struct Goals {
    static constexpr int L=24;
    vector<int> frame;
    explicit Goals(int n):frame(n*L) {
        RNG r(2904731001ULL);
        for(int j=0;j<n;j++){
            int prev=0;
            for(int k=0;k<L;k++){
                int f=r.mask(2+r.get(4));
                if(!(j&1))f^=prev;
                prev=frame[j*L+k]=f;
            }
        }
    }
    template<class F> void apply(Graph g,int n,F fn) const {
        const auto& t=tables();
        for(int j=0;j<n;j++){
            int prev=0;
            for(int k=0;k<L;k++){
                int index=j*L+k,x=frame[index];
                bool z=g.active.hit(t.cat[x^prev]);
                fn(index,z);
                if(!g.posted||z)prev=x;
            }
        }
    }
};
struct Project {
    Tape& tape;
    Work& w;
    static constexpr int broad=96,precise=768;
    const Goals goals{precise};
    vector<double> mean;
    vector<Atom> coarse;
    int finalists=0;
    double selected=0,base=0;
    Project(Tape& t,const Belief& q):tape(t),w(t.w),mean(goals.frame.size()){
        for(auto& p:q.reps){
            goals.apply(p.g,precise,[&](int i,bool event){mean[i]+=event?p.high:p.low;});
            w.goal_frames+=goals.frame.size();
        }
        for(auto& t:mean)t/=q.reps.size();
    }
    double loss(Graph g,int n) {
        const auto& l=tape.at(g);
        double value=0;
        goals.apply(g,n,[&](int i,bool z){
            double v=mean[i]-(z?l.high:l.low);
            value+=v*v;
        });
        w.projection++;
        w.goal_frames+=n*Goals::L;
        return value/(n*Goals::L);
    }
    double trygraph(Graph g){
        auto value=loss(g,broad);
        coarse.push_back({g,value});
        return value;
    }
    Graph fit(const Belief& q) {
        struct Less{
            bool operator()(const Atom& a,const Atom& b) const{
                return a.ll!=b.ll?a.ll<b.ll:a.graph<b.graph;
            }
        };
        vector<Graph> starts={q.map_fit,q.frequent};
        for(auto g:q.leaders)starts.push_back(g);
        array<int,N> freq{};
        for(auto& a:q.reps)for(int j=0;j<N;j++)freq[j]+=a.g.active.has(j);
        int order[N];iota(order,order+N,0);
        stable_sort(order,order+N,[&](int i,int j){return freq[i]>freq[j];});
        for(int m=0;m<2;m++){
            Bits h;
            for(int i=0;i<32;i++){
                h.set(order[i]);
                starts.push_back({bool(m),h});
            }
        }
        for(auto g:starts)trygraph(g);
        sort(coarse.begin(),coarse.end(),Less());
        vector<Graph> search;
        for(int m=0;m<2;m++){
            for(auto& seed:coarse)if(seed.graph.posted==bool(m)){
                search.push_back(seed.graph);break;
            }
        }
        for(auto g:search){
            w.starts++;
            double value=trygraph(g);
            for(int i=0;i<6;i++){
                auto choice=g;
                int cards=g.active.size();
                auto consider=[&](Bits h){
                    double v=trygraph({g.posted,h});
                    if(v<value-1.e-13){value=v;choice={g.posted,h};}
                };
                for(int j=0;j<N;j++){
                    bool on=g.active.has(j);
                    if((on&&cards>1)||(!on&&cards<32)){
                        auto h=g.active; h.toggle(j);consider(h);
                    }
                    if(on)for(int r=0;r<N;r++)if(!g.active.has(r)){
                        auto h=g.active; h.toggle(j);h.set(r);consider(h);
                    }
                }
                if(choice==g)break;
                g=choice;
            }
        }
        sort(coarse.begin(),coarse.end(),Less());
        map<Graph,int> unique;
        vector<Graph> check;
        for(auto g:starts)if(!unique[g]++)check.push_back(g);
        for(auto& a:coarse){
            auto g=a.graph;
            if(!unique[g]++)check.push_back(g);
            if(check.size()>=192)break;
        }
        finalists=check.size();
        Graph winner=q.map_fit;
        selected=base=loss(winner,precise);
        for(auto g:check){
            double v=loss(g,precise);
            if(v<selected-1.e-13){winner=g;selected=v;}
        }
        return winner;
    }
};
struct Buyer {
    const Belief& bank;
    Tape& tape;
    RNG& r;
    Work& w;
    vector<int> refs,code;
    array<int,8> x{};
    array<double,8> p{},entropies{};
    int positive=-1;
    int exposure[N]{};
    U verifications=0;
    // Under the current graph, a disagreement can first appear when
    // deleting a sole witness, or adding one missing activating edge.
    double falsify(int change,bool charge){
        auto active=bank.frequent.active;
        auto possible=tape.t.cat[change];
        Bits on{active.a&possible.a,active.b&possible.b};
        if(on.size()>1)return 0.;
        Bits witnesses=on.size()?on:possible;
        double sum=0;
        for(int i=0;i<N;i++)if(witnesses.has(i)){
            sum+=1./(1+exposure[i]);
            if(charge)exposure[i]++;
        }
        return sum/(on.size()?active.size():N-active.size());
    }
    double base_rate=0;
    explicit Buyer(const Belief& q,Tape& d,RNG& rng):
        bank(q),tape(d),r(rng),w(d.w),refs(q.reps.size()),code(q.reps.size()){}
    int allocation(){
        // If one graph is nearly settled, reserve its quota of positive
        // outputs to identify the two remaining sensor parameters.
        Goals goals(256);int hits=0;
        goals.apply(bank.frequent,256,[&](int,bool z){hits+=z;});
        w.goal_frames+=goals.frame.size();
        base_rate=double(hits)/goals.frame.size();
        auto weights=tape.noise(bank.frequent);
        double best=1.e90;int use=-1;
        double choose[9][9]{};
        for(int i=0;i<=8;i++){
            choose[i][0]=choose[i][i]=1;
            for(int j=1;j<i;j++)choose[i][j]=choose[i-1][j-1]+choose[i-1][j];
        }
        auto& t=tape.t;
        for(int k=0;k<=8;k++){
            double risk=0;
            for(int i=0;i<=k;i++)for(int j=0;j<=8-k;j++){
                double mass=0,sa=0,sb=0;
                for(int m=0;m<18;m++){
                    double q=weights[m]*exp(i*t.lb[m]+(k-i)*t.nb[m]+j*t.la[m]+(8-k-j)*t.na[m]);
                    mass+=q;sa+=q*t.a[m];sb+=q*t.b[m];
                }
                risk-=choose[k][i]*choose[8-k][j]*((1-base_rate)*sa*sa+base_rate*sb*sb)/mass;
            }
            if(risk<best){best=risk;use=k;}
        }
        return use;
    }
    // Binary symmetric noise surrogate on the joint, not eight marginal
    // entropies. Exact forecasts of individual bits use each fitted head.
    double utility(int step,int value) {
        int size=2<<step;
        double count[256];
        fill_n(count,size,0.);
        for(size_t i=0;i<refs.size();i++){
            auto& a=bank.reps[i];
            bool z=a.g.active.hit(tape.t.cat[refs[i]^value]);
            int display=z^(a.low>a.high);
            count[code[i]|(display<<step)]+=1;
        }
        w.probe_steps+=refs.size();
        for(int b=1;b<size;b*=2){
            for(int base=0;base<size;base+=2*b){
                for(int j=base;j<base+b;j++){
                    double change=.06*(count[j+b]-count[j]);
                    count[j]+=change;
                    count[j+b]-=change;
                }
            }
        }
        w.entropy_bins+=size;
        double score=0;
        for(int i=0;i<size;i++)score-=count[i]*log(count[i]);
        return score/refs.size()+log(double(refs.size()));
    }
    void run(){
        auto top=bank.frequent;
        if(bank.top>=.90){
            positive=allocation();
            for(int j=0;j<tape.n;j++){
                int ref=0;
                for(int k=0;k<8;k++){
                    auto set=tape.delta[j][k][ref];
                    bool z=top.active.hit(set);
                    int mask=0;
                    if(set.a||set.b)for(int i=0;i<N;i++)
                        if(set.has(i))mask|=tape.t.edge[i];
                    falsify(mask,true);
                    if(!top.posted||z)ref=k+1;
                    verifications++;
                }
            }
        }
        int best_ref=0,used=0;
        for(int step=0;step<T;step++){
            double score=-1.e80;
            int winner=0;
            auto offer=[&](int frame){
                w.tests++;
                bool ok=top.active.hit(tape.t.cat[frame^best_ref]);
                if(positive>=0&&(used+ok>positive||used+ok+7-step<positive)){w.pruned++;return;}
                double v=utility(step,frame);
                if(positive>=0){
                    v+=.015*falsify(frame^best_ref,false);
                    verifications++;
                }
                if(v>score+1.e-12){score=v;winner=frame;}
            };
            offer(best_ref);offer(65535^best_ref);
            for(int e:tape.t.edge)offer(e^best_ref);
            for(int i=0;i<260;i++){
                int base=refs[r.get(refs.size())];
                int k=(i<190?3+r.get(3):2+r.get(12));
                offer(base^r.mask(k));
            }
            for(int pass=0;pass<3;pass++){
                int origin=winner;
                for(int i=0;i<16;i++)offer(origin^(1<<i));
                if(winner==origin)break;
            }
            if(score<0)throw runtime_error("candidate menu");
            x[step]=winner;
            entropies[step]=score;
            if(positive>=0){
                entropies[step]-=.015*falsify(winner^best_ref,true);
                verifications++;
            }
            double forecast=0;
            for(size_t i=0;i<refs.size();i++){
                auto& a=bank.reps[i];
                bool z=a.g.active.hit(tape.t.cat[refs[i]^winner]);
                forecast+=z?a.high:a.low;
                code[i]|=(int(z^(a.low>a.high))<<step);
                if(z||!a.g.posted)refs[i]=winner;
            }
            p[step]=forecast/refs.size();
            bool z=top.active.hit(tape.t.cat[best_ref^winner]);
            used+=z;
            if(z||!top.posted)best_ref=winner;
        }
        if(positive>=0&&positive!=used)throw runtime_error("calibration quota");
    }
};

template<class T> void emit(ostringstream& out,const T& seq){
    bool first=true;
    out<<"[";
    for(auto& v:seq){if(!first)out<<",";first=false;out<<v;}
    out<<"]";
}
void emit_graph(ostringstream& out,Graph g){
    vector<int> terms;
    for(int i=0;i<N;i++)if(g.active.has(i))terms.push_back(tables().edge[i]);
    sort(terms.begin(),terms.end());
    out<<(g.posted?"[true,":"[false,");
    emit(out,terms);out<<"]";
}
void common(ostringstream& out,const Work& w){
    out<<",\"evaluations\":";emit(out,w.eval);
    out<<",\"cache_hits\":";emit(out,w.cache);
    out<<",\"proposals\":";emit(out,w.propose);
    out<<",\"accepted\":";emit(out,w.accept);
    out<<",\"rejected\":["<<w.propose[0]-w.accept[0]<<","<<w.propose[1]-w.accept[1]<<"]";
    out<<",\"self_moves\":";emit(out,w.same);
    out<<",\"levels\":";emit(out,w.cooling);
    out<<",\"resampled\":";emit(out,w.resampled);
    out<<",\"neighbor_tests\":";emit(out,w.search);
    out<<",\"local_graphs\":";emit(out,w.local);
    out<<",\"frame_candidates\":"<<w.tests<<",\"quota_exclusions\":"<<w.pruned
        <<",\"particle_events\":"<<w.probe_steps<<",\"entropy_bins\":"<<w.entropy_bins
        <<",\"projection_scores\":"<<w.projection<<",\"integration_frames\":"<<w.goal_frames
        <<",\"edit_starts\":"<<w.starts;
}
string solve(int n,const int* x,const int* y,int arm){
    Work w;
    Tape data(n,x,y,w);
    RNG r(127833017ULL+17*n);
    Belief bank(data,r,arm==0);
    ostringstream out;
    out<<setprecision(17)<<"{\"queries\":"<<n<<",\"bank\":"<<bank.reps.size()
       <<",\"distinct\":"<<bank.distinct<<",\"max_mass\":"<<bank.top
       <<",\"posterior_entropy\":"<<bank.entropy<<",\"max_log_joint\":"<<bank.log_peak
       <<",\"mode_mass\":";emit(out,bank.masses);
    out<<",\"normal_log_smc\":["<<bank.estimates[0].smc<<","<<bank.estimates[1].smc<<"]";
    out<<",\"normal_log_lower\":["<<bank.estimates[0].lower<<","<<bank.estimates[1].lower<<"]";
    out<<",\"local_share\":["<<bank.estimates[0].weight<<","<<bank.estimates[1].weight<<"]";
    out<<",\"map\":";emit_graph(out,bank.map_fit);
    out<<",\"highest_mass\":";emit_graph(out,bank.frequent);
    if(arm==0){
        Buyer b(bank,data,r);
        b.run();
        out<<",\"word\":";emit(out,b.x);
        out<<",\"p\":";emit(out,b.p);
        out<<",\"joint_entropy\":";emit(out,b.entropies);
        out<<",\"positive_quota\":"<<b.positive<<",\"goal_rate\":"<<b.base_rate
           <<",\"confirmation_tests\":"<<b.verifications;
    }else if(arm==1){
        Project projector(data,bank);
        Graph g=projector.fit(bank);
        out<<",\"project\":";emit_graph(out,g);
        out<<",\"finalists\":"<<projector.finalists<<",\"distance\":"<<projector.selected
           <<",\"map_distance\":"<<projector.base;
    }
    common(out,w);
    out<<"}";
    return out.str();
}
} // namespace
extern "C" int telem_rival(int n,const int* x,const int* y,int arm,char* dst,int capacity){
    if(n<2||n>32||arm<0||arm>2)return -1;
    for(int j=0;j<n*8;j++)if(x[j]<0||x[j]>=65536||y[j]<0||y[j]>1)return -1;
    try{
        string s=solve(n,x,y,arm);
        if(int(s.size())+1>capacity)return -2;
        memcpy(dst,s.c_str(),s.size()+1);
    }catch(...){return -3;}
    return 0;
}
extern "C" int telem_init(){return tables().edge[0];}
