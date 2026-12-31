// Finite-population conventional benchmark for hidden majority rankings.
// C++17, CPU only. All randomness is reset for each prefix.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>
using namespace std;
namespace {
constexpr int N=24,T=8,D=25,H=18;
using ID=uint8_t;
using Mask=uint32_t;
using U=uint64_t;
using Order=array<ID,D>;     // ascending priority, converted on export
using Word=array<int,D>;
using Trial=array<int,T+1>;
struct Stream {
    mt19937_64 r;
    explicit Stream(U seed):r(seed){}
    double u(){return (r()>>11)*0x1.0p-53;}
    int pick(int n){return (__uint128_t(r())*n)>>64;}
    template<class A> void permute(A& p,int size){
        for(int i=size;i>=2;--i)swap(p[i],p[1+pick(i)]);
    }
};
Order identity(){
    Order q; iota(q.begin(),q.end(),0);
    return q;
}
Order ranks(const Order& o){
    Order r{};
    for(int k=1;k<=N;k++)r[o[k]]=k;
    return r;
}
struct Design{
    int mode=0;              // natural, single, majority, majority with appeal
    array<Order,3> o{};
    bool appeal()const{return mode==3;}
    int size()const{return mode<2?1:3;}
    explicit Design(int m=0):mode(m){
        for(int j=0;j<size();j++)o[j]=identity();
    }
};
struct Rule {
    Mask beats[D];
    bool appeal;
    explicit Rule(const Design& g):appeal(g.appeal()){
        Mask vote[3][D];
        for(int j=0;j<g.size();j++){
            Mask lower=0;
            for(auto i:g.o[j]){
                vote[j][i]=lower;
                lower|=1u<<i;
            }
        }
        if(g.size()==1)copy(vote[0],vote[0]+D,beats);
        else for(int i=0;i<D;i++)
            beats[i]=(vote[0][i]&vote[1][i])|((vote[0][i]|vote[1][i])&vote[2][i]);
    }
    bool wins(int x,int leader,int previous)const{
        return x!=leader && ((beats[x]>>leader)&1 || (appeal && (beats[x]>>previous&1)));
    }
    template<bool A,class Seq> Mask code(const Seq& x,int n)const{
        int chief=x[0];
        Mask result=0;
        for(int j=1;j<=n;j++){
            int c=x[j];
            Mask votes=beats[c];
            bool ok=(votes>>chief)&1;
            if(A)ok|=(chief!=c)&((votes>>x[j-1])&1);
            result|=Mask(ok)<<(j-1);
            chief=ok?c:chief;
        }
        return result;
    }
    template<class Seq> Mask code(const Seq& x,int n)const{
        return appeal?code<true>(x,n):code<false>(x,n);
    }
};
struct Work {
    U scores[4]{}, trajectories=0, cells=0, moves[7]{}, initial[4]{}, proposals[4]{},
      accepted[4]{}, levels[4]{},local[4]{},draws[4]{}, refined=0,
      proxy_draws=0,coarse=0,precise=0,goal_frames=0,menus=0,entropy_bins=0,
      entropy_particles=0,words=0,risk_cells=0, quota_tests=0;
};
struct Prior {
    double a[H],b[H],la[H],lb[H],ca[H],cb[H],family[4];
    Prior(){
        int j=0;
        for(int flip:{0,1})for(int f:{3,8,15})for(int m:{3,8,15}){
            a[j]=(flip?100-f:f)/100.;
            b[j]=(flip?m:100-m)/100.;
            la[j]=log(a[j]);lb[j]=log(b[j]);
            ca[j]=log1p(-a[j]);cb[j]=log1p(-b[j]);j++;
        }
        family[0]=log(.4);
        for(int m=1;m<4;m++)family[m]=log(.2);
    }
};
struct Mean {
    double ll=1,off=0,on=0,s00=0,s01=0,s11=0;
    int index=0;
    double joint(int z,int y)const{return z+y==0?s00:(z+y==1?s01:s11);}
    double p(int z)const{return z?on:off;}
};
struct Data {
    int n,positive=0,negative;
    int x[32][T+1]{};
    Mask y[32]{};
    vector<Mean> table;
    Work w;
    Prior head;
    Data(int n,const int* a,const int* b):n(n){
        for(int i=0;i<n;i++){
            for(int j=0;j<=T;j++){
                x[i][j]=*a++;
                if(x[i][j]<0||x[i][j]>N)throw invalid_argument("input");
            }
            for(int j=0;j<T;j++){
                int r=*b++;
                if(r!=0&&r!=1)throw invalid_argument("reply");
                positive+=r;y[i]|=r<<j;
            }
        }
        negative=n*T-positive;
        table.resize((positive+1)*(negative+1));
    }
    template<bool A> int counts(const Rule& rule)const{
        int p=0,f=0;
        for(int i=0;i<n;i++){
            Mask u=rule.code<A>(x[i],T);
            p+=__builtin_popcount(u&y[i]);
            f+=__builtin_popcount(u&~y[i]);
        }
        return p*(negative+1)+f;
    }
    int index(const Rule& rule){
        w.trajectories+=n;
        return rule.appeal?counts<true>(rule):counts<false>(rule);
    }
    array<double,H> log_weights(int h)const{
        int p=h/(negative+1),f=h%(negative+1);
        array<double,H> q;
        for(int j=0;j<H;j++)
            q[j]=head.la[j]*(positive-p)+head.ca[j]*(negative-f)+head.lb[j]*p+head.cb[j]*f;
        return q;
    }
    const Mean& at(int h){
        Mean& q=table[h];
        if(q.ll>0){
            auto z=log_weights(h);
            double mx=*max_element(z.begin(),z.end()),total=0;
            for(int j=0;j<H;j++){
                double wt=exp(z[j]-mx),a=head.a[j],b=head.b[j];
                total+=wt;
                q.off+=a*wt;q.on+=b*wt;
                q.s00+=a*a*wt;q.s01+=a*b*wt;q.s11+=b*b*wt;
            }
            q.index=h;
            q.ll=mx+log(total/H);
            q.off/=total;q.on/=total;q.s00/=total;q.s01/=total;q.s11/=total;
            w.cells++;
        }
        return q;
    }
    const Mean& assess(const Design& g){
        w.scores[g.mode]++;
        return at(index(Rule(g)));
    }
};
inline void insert_at(Order& o,int a,int b){
    auto z=o[a];
    if(a<b)move(o.begin()+a+1,o.begin()+b+1,o.begin()+a);
    else move_backward(o.begin()+b,o.begin()+a,o.begin()+a+1);
    o[b]=z;
}
int modify(Design& g,Stream& r){
    // Every transition has the same proposal probability as its inverse.
    int which=r.pick(g.size());
    auto& o=g.o[which];
    int tag=r.pick(100),a,b;
    if(tag<28){
        int gap=1+r.pick(4);
        a=1+r.pick(N-gap);b=a+gap;
        if(r.pick(2))swap(a,b);
        insert_at(o,a,b);
        return 0;
    }
    a=1+r.pick(N); b=1+r.pick(N-1); b+=int(b>=a);
    if(tag<60){insert_at(o,a,b);return 1;}
    if(tag<78){swap(o[a],o[b]);return 2;}
    if(tag<85){
        reverse(o.begin()+min(a,b),o.begin()+max(a,b)+1);return 3;
    }
    if(tag<94){
        for(int j=0;j<g.size();j++)for(int k=1;k<=N;k++){
            auto& v=g.o[j][k];
            v=v==a?b:(v==b?a:v);
        }
        return 4;
    }
    if(tag<98&&g.size()==3){
        // Exchange a disagreeing label pair on each of two ballots.
        int other=(which+1+r.pick(2))%3;
        auto& w=g.o[other];
        int i=0,j=0;
        for(int k=1;k<=N;k++){
            if(o[k]==a||o[k]==b)i=o[k];
            if(w[k]==a||w[k]==b)j=w[k];
        }
        if(i!=j){
            for(int k=1;k<=N;k++){
                if(o[k]==a||o[k]==b)o[k]=o[k]==a?b:a;
                if(w[k]==a||w[k]==b)w[k]=w[k]==a?b:a;
            }
        }
        return 5;
    }
    r.permute(o,N);return 6;
}
struct Candidate {
    Design g;
    double ll=-1.e50;
};
struct Posterior {
    Data& data;
    Stream& r;
    bool buy;
    Candidate mode[4];
    double z[4]{},mass[4]{},evidence=0;
    int best=0,point=0;
    struct Draw{
        Design g;
        double score;
    };
    vector<Draw> cloud;
    struct Rep{
        Design g;
        Rule rule;
        Mean head;
        Rep(const Design& g,const Mean& m):g(g),rule(g),head(m){}
    };
    vector<Rep> reps;
    explicit Posterior(Data& d,Stream& random,bool acquiring):data(d),r(random),buy(acquiring) {
        mode[0]=evaluate(Design());
        z[0]=mode[0].ll;
        cloud.push_back({mode[0].g,z[0]+d.head.family[0]});
        for(int i=1;i<4;i++)sample(i);
        double sum=0,mx=-1.e50;
        for(int i=0;i<4;i++)mx=max(mx,z[i]+d.head.family[i]);
        for(int i=0;i<4;i++){
            mass[i]=exp(z[i]+d.head.family[i]-mx);sum+=mass[i];
            if(mass[i]>mass[best])best=i;
        }
        evidence=mx+log(sum);
        for(auto& p:mass)p/=sum;
        if(!buy)for(int i=1;i<4;i++)optimize(i);
        const double single=lgamma(N+1.);
        double peak=mode[0].ll+d.head.family[0];
        for(int i=1;i<4;i++){
            double joint=mode[i].ll+d.head.family[i]-single*mode[i].g.size();
            if(joint>peak){peak=joint;point=i;}
        }
        // Stratify the finite estimate across equal posterior mass slices.
        int size=buy?192:384;
        double cumulative=exp(cloud[0].score-evidence);
        size_t pos=0;
        for(int i=0;i<size;i++){
            double u=(i+r.u())/size;
            while(pos+1<cloud.size()&&u>=cumulative)
                cumulative+=exp(cloud[++pos].score-evidence);
            const auto& g=cloud[pos].g;
            d.w.draws[g.mode]++;
            reps.emplace_back(g,d.assess(g));
        }
    }
    Candidate evaluate(const Design& g){
        double ll=data.assess(g).ll;
        Candidate item{g,ll};
        if(ll>mode[g.mode].ll+1.e-12)mode[g.mode]=item;
        return item;
    }
    void sample(int m){
        int repeats=2,pop=buy?64:224,moves=buy?9:18;
        double normal[2]{};
        auto& w=data.w;
        vector<Candidate> population(pop),next(pop);
        vector<double> weights(pop);
        for(int run=0;run<repeats;run++){
            for(auto& item:population){
                Design g(m);
                for(int i=0;i<g.size();i++)r.permute(g.o[i],N);
                item=evaluate(g);
                w.initial[m]++;
            }
            double beta=0;
            while(beta<1.-1.e-13){
                double mx=-1.e50;
                for(auto& item:population)mx=max(mx,item.ll);
                auto ess=[&](double step){
                    double sum=0,ss=0;
                    for(int i=0;i<pop;i++){
                        double v=exp((population[i].ll-mx)*step);
                        sum+=v;ss+=v*v;weights[i]=sum;
                    }
                    return sum*sum/ss;
                };
                double inc=1.-beta;
                if(ess(inc)<pop*.58){
                    double low=0,high=inc;
                    for(int i=0;i<13;i++){
                        double mid=.5*(low+high);
                        if(ess(mid)<pop*.58)high=mid;else low=mid;
                    }
                    inc=min(inc,max(low,1./24));
                    ess(inc);
                }
                normal[run]+=inc*mx+log(weights.back()/pop);
                beta+=inc;
                w.levels[m]++;
                int a=0;
                double offset=r.u();
                for(int i=0;i<pop;i++){
                    double u=(i+offset)*weights.back()/pop;
                    while(a+1<pop&&weights[a]<=u)a++;
                    next[i]=population[a];
                }
                population.swap(next);
                for(auto& item:population)for(int j=0;j<moves;j++){
                    Design trial=item.g;
                    w.moves[modify(trial,r)]++;
                    auto proposed=evaluate(trial);
                    w.proposals[m]++;
                    if(proposed.ll>=item.ll || r.u()<exp(beta*(proposed.ll-item.ll))){
                        item=proposed;w.accepted[m]++;
                    }
                }
            }
            for(auto& item:population)
                cloud.push_back({item.g,normal[run]+data.head.family[m]-log(repeats*pop)});
        }
        double mx=max(normal[0],normal[1]);
        z[m]=mx+log(.5*(exp(normal[0]-mx)+exp(normal[1]-mx)));
    }
    void optimize(int m){
        for(int pass=0;pass<4;pass++){
            Candidate base=mode[m];
            for(int i=0;i<base.g.size();i++)for(int a=1;a<=N;a++)for(int b=1;b<=N;b++){
                if(a==b)continue;
                auto g=base.g;insert_at(g.o[i],a,b);evaluate(g);data.w.local[m]++;
            }
            if(mode[m].ll<=base.ll+1.e-12)break;
        }
    }
};
struct Goals{
    vector<Word> x;
    explicit Goals(int n):x(n){
        Stream seq(1739760191ULL);
        for(int i=0;i<n;i++){
            auto labels=identity();
            if(i&1)seq.permute(labels,N);
            for(int j=0;j<D;j++)x[i][j]=labels[1+seq.pick((i&1)?6:N)];
        }
    }
};
struct Projection{
    static constexpr int fine=320,broad=64;
    Data& data;
    Posterior& posterior;
    Stream rng{70311450981ULL};
    Goals goals{fine};
    vector<double> mean;
    double pair[D][D]{};
    Design selected;
    double selected_loss=0,map_loss=0;
    struct Rated { Design g;double distance; };
    vector<Rated> pool;
    Projection(Data& d,Posterior& p):data(d),posterior(p),mean(fine*N,0.){
        for(auto& q:p.reps){
            for(int i=1;i<=N;i++)for(int j=1;j<=N;j++)
                if(i!=j)pair[i][j]+=((q.rule.beats[i]>>j)&1)?1.:-1.;
            for(int i=0;i<fine;i++){
                Mask z=q.rule.code(goals.x[i],N);
                for(int j=0;j<N;j++)mean[N*i+j]+=q.head.p((z>>j)&1);
            }
        }
        for(auto& v:mean)v/=p.reps.size();
        d.w.proxy_draws=p.reps.size();
        d.w.goal_frames+=p.reps.size()*fine*N;
    }
    double loss(const Design& g,int n){
        Rule f(g);
        auto h=data.assess(g);
        double v=0;
        for(int i=0;i<n;i++){
            Mask z=f.code(goals.x[i],N);
            for(int j=0;j<N;j++){
                double e=h.p((z>>j)&1)-mean[N*i+j];
                v+=e*e;
            }
        }
        data.w.goal_frames+=n*N;
        (n==fine?data.w.precise:data.w.coarse)++;
        return v/(n*N);
    }
    double propose(const Design& g){
        double e=loss(g,broad);
        pool.push_back({g,e});
        return e;
    }
    Design consensus(Design g){
        // Optimize the sampled pair objective by insertions of each
        // label on ballots where it can change the majority.
        for(int pass=0;pass<8;pass++){
            bool changed=false;
            for(int b=0;b<g.size();b++){
                auto q1=ranks(g.o[(b+1)%g.size()]),q2=ranks(g.o[(b+2)%g.size()]);
                auto& o=g.o[b];
                auto delta=[&](int x,int y){
                    if(g.size()>1 && (q1[x]<q1[y])==(q2[x]<q2[y]))return 0.;
                    return pair[x][y];
                };
                for(int i=1;i<=N;i++){
                    double best=0,score=0;
                    int at=i;
                    for(int j=i+1;j<=N;j++){
                        score+=delta(o[i],o[j]);
                        if(score>best){best=score;at=j;}
                    }
                    score=0;
                    for(int j=i-1;j>=1;j--){
                        score-=delta(o[i],o[j]);
                        if(score>best){best=score;at=j;}
                    }
                    if(at!=i){changed=true;insert_at(o,i,at);}
                }
            }
            if(!changed)break;
        }
        return g;
    }
    void run(){
        vector<Design> important;
        for(auto& top:posterior.mode)important.push_back(top.g);
        Design borda(1);
        double points[D]{};
        for(int i=1;i<=N;i++)points[i]=accumulate(pair[i]+1,pair[i]+D,0.);
        stable_sort(borda.o[0].begin()+1,borda.o[0].end(),
                    [&](int a,int b){return points[a]<points[b];});
        important.push_back(borda);important.push_back(consensus(borda));
        for(int k=0;k<8;k++){
            Design g=posterior.mode[2+k%2].g;
            if(k>1){
                for(auto& o:g.o)rng.permute(o,N);
                g.o[0]=borda.o[0];
            }
            auto update=consensus(g);
            for(int m=2;m<=3;m++){update.mode=m;important.push_back(update);}
        }
        for(auto& g:important)propose(g);
        for(auto& q:posterior.reps)propose(q.g);
        for(int m=1;m<=3;m++){
            double low=1.e9;
            Design current(m);
            for(auto& q:pool)if(q.g.mode==m && q.distance<low){
                low=q.distance;current=q.g;
            }
            for(int round=0;round<5;round++){
                Design origin=current;
                double start=low;
                auto consider=[&](const Design& g){
                    double dist=propose(g);
                    if(dist<low-1.e-12){low=dist;current=g;}
                };
                for(int k=0;k<origin.size();k++)for(int a=1;a<N;a++){
                    auto g=origin;swap(g.o[k][a],g.o[k][a+1]);consider(g);
                }
                for(int j=0;j<156;j++){
                    auto g=origin;modify(g,rng);consider(g);
                }
                if(low>=start-1.e-12)break;
            }
            important.push_back(current);
        }
        stable_sort(pool.begin(),pool.end(),[](const Rated& a,const Rated& b){
            return a.distance<b.distance;
        });
        for(int i=0;i<120;i++)important.push_back(pool[i].g);
        selected=posterior.mode[posterior.best].g;
        selected_loss=map_loss=loss(selected,fine);
        for(auto& g:important){
            double v=loss(g,fine);
            if(v<selected_loss-1.e-12){selected_loss=v;selected=g;}
        }
    }
};
struct Buyer {
    static constexpr int trials=10,proxy=12,frames=N*proxy,width=192;
    Data& data;Posterior& post;Stream& random;
    Goals goals{proxy};
    int quota=-1;
    double rate=0,variance=0;
    double target[frames]{};
    unsigned char hidden[width][frames]{};
    Trial winner{};
    double metric=-1.e50,entropy=0,reduction=0;
    array<double,T> forecast{};
    ID chief[width]{};
    int prefix[width]{};
    Buyer(Data& d,Posterior& p,Stream& stream):data(d),post(p),random(stream){
        for(int i=0;i<width;i++){
            auto& a=post.reps[i];
            const auto& h=a.head;
            for(int j=0;j<proxy;j++){
                auto code=a.rule.code(goals.x[j],N);
                for(int t=0;t<N;t++){
                    int z=(code>>t)&1,k=N*j+t;
                    hidden[i][k]=z;
                    target[k]+=h.p(z)/width;
                    variance+=h.joint(z,z)/width;
                }
            }
        }
        for(double v:target)variance-=v*v;
        variance=max(0.,variance);
        d.w.goal_frames+=width*frames;
        d.w.proxy_draws=width;
    }
    int allocation(){
        // Posterior squared error after k active and 8-k quiet observations.
        auto weights=data.log_weights(data.index(Rule(Design())));
        double mx=*max_element(weights.begin(),weights.end());
        for(auto& v:weights)v=exp(v-mx);
        int hit=0;
        Rule natural{Design()};
        Goals pool(144);
        for(auto& x:pool.x)hit+=__builtin_popcount(natural.code(x,N));
        rate=double(hit)/(144*N);
        data.w.goal_frames+=144*N;
        int pick=0;double best=-1.;
        double choose[9][9]{};
        for(int i=0;i<=8;i++){
            choose[i][0]=choose[i][i]=1.;
            for(int j=1;j<i;j++)choose[i][j]=choose[i-1][j]+choose[i-1][j-1];
        }
        for(int k=0;k<=T;k++){
            double value=0;
            for(int i=0;i<=k;i++)for(int j=0;j<=T-k;j++){
                double total=0,off=0,on=0;
                auto& h=data.head;
                for(int s=0;s<H;s++){
                    double u=weights[s]*exp(h.lb[s]*i+h.cb[s]*(k-i)+h.la[s]*j+h.ca[s]*(T-k-j));
                    total+=u;off+=u*h.a[s];on+=u*h.b[s];
                }
                value+=choose[k][i]*choose[T-k][j]*((1-rate)*off*off+rate*on*on)/total;
                data.w.quota_tests++;
            }
            if(value>best){pick=k;best=value;}
        }
        return pick;
    }
    double uncertain(const Trial& x,int j,int token,double& balance){
        int length=1<<j;
        double bins[256]={};
        int potential=0;
        for(int i=0;i<width;i++){
            auto& q=post.reps[i];
            bool z=q.rule.wins(token,chief[i],x[j-1]);
            bool flip=q.head.off>q.head.on;
            bins[prefix[i]|(int(z^flip)<<(j-1))]++;
            int next=z?token:chief[i];
            potential+=N-__builtin_popcount(q.rule.beats[next]);
        }
        balance=potential/double(width*N);
        // Convolution with an 8% independent flip channel is used for
        // ranking only. Output predictions integrate the full noise model.
        for(int offset=1;offset<length;offset*=2)
            for(int j=0;j<length;j+=2*offset)for(int k=j;k<j+offset;k++){
                double d=.08*(bins[k+offset]-bins[k]);
                bins[k]+=d;bins[k+offset]-=d;
            }
        double h=0;
        for(int i=0;i<length;i++)h-=bins[i]*log(bins[i]);
        data.w.entropy_bins+=length;
        data.w.entropy_particles+=width;
        return log(width)+h/width;
    }
    void update(const Trial& x,int j){
        int c=x[j];
        for(int i=0;i<width;i++){
            auto& q=post.reps[i];
            bool event=q.rule.wins(c,chief[i],x[j-1]);
            prefix[i]|=int(event^(q.head.off>q.head.on))<<(j-1);
            if(event)chief[i]=c;
        }
    }
    void score(const Trial& x,double h){
        // Conditional covariance between a future goal probability and
        // each display in this word, allowing for shared sensor parameters.
        double cross[T][frames]{},cov[T][T]{};
        array<double,T> mu{};
        for(int i=0;i<width;i++){
            auto& q=post.reps[i];
            auto& f=q.head;
            Mask bits=q.rule.code(x,T);
            for(int a=0;a<T;a++){
                int u=(bits>>a)&1;
                mu[a]+=f.p(u)/width;
                cov[a][a]+=f.p(u)/width;
                for(int b=0;b<a;b++)cov[a][b]+=f.joint(u,(bits>>b)&1)/width;
                double low=f.joint(u,0)/width,inc=f.joint(u,1)/width-low;
                for(int m=0;m<frames;m++)cross[a][m]+=low+inc*hidden[i][m];
            }
        }
        data.w.words++;data.w.risk_cells+=T*frames*width;
        double gain=0;
        // Cholesky whitening of the eight possible observation coordinates.
        for(int i=0;i<T;i++){
            for(int j=0;j<=i;j++){
                double v=cov[i][j]-mu[i]*mu[j];
                for(int k=0;k<j;k++)v-=cov[i][k]*cov[j][k];
                if(i==j){
                    if(v<=0.)throw logic_error("covariance");
                    cov[i][j]=sqrt(v);
                }else cov[i][j]=v/cov[j][j];
            }
            for(int m=0;m<frames;m++){
                double v=cross[i][m]-mu[i]*target[m];
                for(int k=0;k<i;k++)v-=cov[i][k]*cross[k][m];
                v/=cov[i][i];cross[i][m]=v;gain+=v*v;
            }
        }
        double objective=h+2.5*sqrt(gain/max(.5,variance));
        if(objective>metric+1.e-12){
            metric=objective;winner=x;entropy=h;reduction=gain;forecast=mu;
        }
    }
    void run(){
        if(data.n==2){
            // After the inserted zeros the last three nonzero challenges
            // all succeed in Appeal and all fail in direct arbitration.
            Trial test={17,0,8,0,17,0,8,0,17};
            fill_n(chief,width,test[0]);
            for(int j=1;j<T;j++)update(test,j);
            double balance=0;
            score(test,uncertain(test,T,test[T],balance));
            return;
        }
        if(post.mass[0]>.95)quota=allocation();
        auto starts=identity();
        random.permute(starts,N);
        for(int run=0;run<trials;run++){
            Trial x{};
            x[0]=quota<0?starts[run+1]:1+random.pick(N-quota);
            fill_n(chief,width,x[0]);fill_n(prefix,width,0);
            int natural=x[0],used=0;
            double joint=0;
            for(int j=1;j<=T;j++){
                double best=-1.e50;
                int choice=-1,offset=random.pick(D);
                for(int k=0;k<D;k++){
                    int c=(k+offset)%D;
                    data.w.menus++;
                    if(quota>=0){
                        int left=quota-used-int(c>natural);
                        if(left<0||left>T-j||left>N-max(natural,c))continue;
                    }
                    double balance=0;
                    double h=uncertain(x,j,c,balance);
                    double adjust=(run%3)*.043*(T-j)/T;
                    double val=h-adjust*abs(balance-.44);
                    if(val>best+1.e-12){choice=c;joint=h;best=val;}
                }
                if(choice<0)throw logic_error("candidate");
                x[j]=choice;
                if(choice>natural){used++;natural=choice;}
                update(x,j);
            }
            if(quota>=0&&used!=quota)throw logic_error("quota");
            score(x,joint);
        }
    }
};
template<class A> void emit(ostringstream& out,const A& a){
    out<<'[';
    bool first=true;
    for(auto v:a){if(!first)out<<',';out<<+v;first=false;}
    out<<']';
}
void output(ostringstream& out,const Design& g){
    out<<(g.appeal()?"[true,[":"[false,[");
    for(int i=0;i<g.size();i++){
        if(i)out<<',';
        emit(out,ranks(g.o[i]));
    }
    out<<"]]";
}
string run(int n,const int* x,const int* y,int branch){
    Data d(n,x,y);
    Stream random(928031ULL+101*n);
    Posterior posterior(d,random,branch==0);
    auto& p=posterior;
    ostringstream out;
    out<<setprecision(17)<<"{\"queries\":"<<n<<",\"family_log_evidence\":";
    emit(out,p.z);
    out<<",\"family_mass\":";emit(out,p.mass);
    out<<",\"log_evidence\":"<<p.evidence<<",\"bank\":"<<p.reps.size()
       <<",\"conditional_family\":"<<p.best<<",\"map\":";
    output(out,p.mode[p.best].g);
    out<<",\"joint_point\":";output(out,p.mode[p.point].g);
    out<<",\"best_ll\":[";
    for(int i=0;i<4;i++){if(i)out<<',';out<<p.mode[i].ll;}
    out<<']';
    out<<",\"centers\":[";
    for(int i=0;i<4;i++){if(i)out<<',';output(out,p.mode[i].g);}
    out<<']';
    if(branch==0){
        Buyer q(d,p,random);
        q.run();
        out<<",\"word\":";emit(out,q.winner);
        out<<",\"p\":";emit(out,q.forecast);
        out<<",\"joint_entropy\":"<<q.entropy<<",\"utility\":"<<q.metric
           <<",\"variance\":"<<q.variance/Buyer::frames<<",\"reduction\":"<<q.reduction/Buyer::frames
           <<",\"positive_quota\":"<<q.quota<<",\"natural_rate\":"<<q.rate;
        // Sufficient counts for separate arithmetic on a selected word.
        vector<array<int,3>> signatures;
        for(const auto& a:p.reps){
            int h=a.head.index;
            signatures.push_back({h/(d.negative+1),h%(d.negative+1),int(a.rule.code(q.winner,T))});
        }
        sort(signatures.begin(),signatures.end());
        out<<",\"forecasts\":[";
        for(size_t i=0,j;i<signatures.size();i=j){
            auto a=signatures[i];
            j=i+1;
            while(j<signatures.size()&&signatures[j]==a)j++;
            if(i)out<<',';
            out<<'['<<a[0]<<','<<a[1]<<','<<a[2]<<','<<j-i<<']';
        }
        out<<"],\"forecast_replays\":"<<signatures.size();
    }else if(branch==1){
        Projection q(d,p);q.run();
        out<<",\"project\":";output(out,q.selected);
        out<<",\"project_ll\":"<<d.assess(q.selected).ll
           <<",\"distance\":"<<q.selected_loss<<",\"map_distance\":"<<q.map_loss;
    }
    const auto& w=d.w;
    out<<",\"scores\":";emit(out,w.scores);
    out<<",\"initial\":";emit(out,w.initial);
    out<<",\"proposals\":";emit(out,w.proposals);
    out<<",\"accepted\":";emit(out,w.accepted);
    out<<",\"moves\":";emit(out,w.moves);
    out<<",\"levels\":";emit(out,w.levels);
    out<<",\"local\":";emit(out,w.local);
    out<<",\"draws\":";emit(out,w.draws);
    out<<",\"trajectories\":"<<w.trajectories<<",\"cells\":"<<w.cells
       <<",\"head_evaluations\":"<<18*w.cells<<",\"goal_frames\":"<<w.goal_frames
       <<",\"coarse\":"<<w.coarse<<",\"precise\":"<<w.precise<<",\"menus\":"<<w.menus
       <<",\"entropy_particles\":"<<w.entropy_particles<<",\"entropy_bins\":"<<w.entropy_bins
       <<",\"finalists\":"<<w.words<<",\"risk_cells\":"<<w.risk_cells<<",\"quota_tests\":"<<w.quota_tests
       <<"}";
    return out.str();
}
} // anonymous
extern "C" int council_rival(int n,const int* x,const int* y,int branch,char* dst,int capacity){
    if(n<2||n>32||(n==32&&branch==0)||branch<0||branch>2)return -1;
    try{
        auto text=run(n,x,y,branch);
        if(int(text.size())+1>capacity)return -2;
        copy(text.begin(),text.end(),dst);dst[text.size()]=0;return 0;
    }catch(...){return -3;}
}
