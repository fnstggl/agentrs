// Full Bayesian ring inference and adaptive fixed-word design, single threaded.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

namespace {
using U=std::uint64_t;
using B=unsigned char;
using Word=std::array<B,12>;
using Ring=std::array<B,10>;
constexpr int N=181440, S=4*N+22, H=12*32;
enum Charge {layouts_considered, rings, obs, updates, scored_rings, hypothesis_terms,
              signed_margins, local_tests, knapsack_steps, candidate_words, bank_states,
              outcomes, path_cells, scenarios, local_updates, targeting_tests,
              stratified_draws, active_steps, moves_tried, TOTAL};

struct Rng {
    U s;
    unsigned next(){
        s^=s>>12; s^=s<<25; s^=s>>27;
        return (s*0x2545F4914F6CDD1DULL)>>32;
    }
    int pick(int n){return int((U(next())*n)>>32);}
    double draw(){return (double(next())+.5)*0x1p-32;}
    template<class Seq>
    void shuffle(Seq &x){for(int i=x.size();i>1;--i)std::swap(x[i-1],x[pick(i)]);}
};
struct Layout {
    B a[10][36]{},b[10][36]{},code[10][10][10]{};
    double prob[4]{};
    double both=0;
    Layout(){
        for(int i=0;i<10;++i){
            int k=0;
            for(int u=0;u<10;++u)for(int v=u+1;v<10;++v)if(u!=i&&v!=i){
                a[i][k]=u; b[i][k]=v;
                code[i][u][v]=code[i][v][u]=k++;
            }
        }
        for(int n=1;n<=3;++n)for(int t=0;t<24;++t)
            prob[n]+=(1.-std::pow(1.-.1*n,t))/24.;
        both=2*prob[1]-prob[2];
    }
};
const Layout table;
struct Universe {
    std::vector<Ring> ref;
    double threes[385]{};
    explicit Universe(U *work){
        ref.reserve(N);
        std::array<int,10> p={0,1,2,3,4,5,6,7,8,9};
        do {
            ++work[layouts_considered];
            if(p[1]>=p[9])continue;
            Ring row;
            for(int i=0;i<10;++i){
                int x=p[i];
                row[x]=table.code[x][p[(i+9)%10]][p[(i+1)%10]];
            }
            ref.push_back(row);
            ++work[rings];
        }while(std::next_permutation(p.begin()+1,p.end()));
        threes[0]=1.;
        for(int j=1;j<=384;++j)threes[j]=threes[j-1]*3.;
    }
    double factor(int n,int agreement)const{
        return std::ldexp(threes[(n+agreement)/2],-n);
    }
};
struct Counts {
    int n=0,key[11]{},r[10][36]{},a[10][36]{},s[10][10]{},nr[10][36]{},na[10][36]{};
    void append(const int *x,const int *y,U *bill){
        int last[10]{},value[10]{};
        n+=12;
        for(int t=0;t<12;++t){
            int i=x[t]>>1;
            int obs_sign=(2*(x[t]&1)-1)*y[t];
            ++bill[obs];
            for(int j=0;j<11;++j)key[j]+=j==i?-obs_sign:obs_sign;
            for(int j=0;j<10;++j)s[i][j]+=obs_sign*value[j];
            for(int j=0;j<36;++j){
                int u=table.a[i][j],v=table.b[i][j];
                int z=value[last[u]>last[v]?u:v],w=value[u]*value[v];
                nr[i][j]+=std::abs(z); na[i][j]+=std::abs(w);
                r[i][j]+=obs_sign*z; a[i][j]+=obs_sign*w;
            }
            bill[updates]+=11+10+72;
            value[i]=y[t];last[i]=t+1;
        }
    }
};
struct Row {
    double key=0,r[36]{},a[36]{},single[10]{};
    void add(int i,int j,double recent,double agree){
        r[j]+=recent; a[j]+=agree;
        single[table.a[i][j]]+=recent;
        single[table.b[i][j]]+=recent;
    }
    double recent(int i,int j)const{
        return table.prob[2]*r[j]+table.prob[3]*
            (single[table.a[i][j]]+single[table.b[i][j]]-2.*r[j])/3.;
    }
    double dot(int i,int j,int c)const{
        if(!c)return 0;
        double z=0;
        switch(std::abs(c)){
            case 1:z=recent(i,j);break;
            case 2:z=table.both*a[j];break;
            case 3:z=single[table.a[i][j]]*table.prob[2]*.5;break;
            case 4:z=single[table.b[i][j]]*table.prob[2]*.5;break;
        }
        return c>0?z:-z;
    }
};
struct Mean {
    Row row[10];
    double control(double w,int i)const{
        double s=0;
        for(int j=0;j<10;++j)s+=(i==j?-1:1)*row[j].key;
        return 2*w*s-10;
    }
};
struct Atom {
    int key=-1; // -1 Recent, -2 Agreement, otherwise Stripe or constant.
    int sign=1;
    Ring p{};
    double w=0;
};
struct Posterior {
    std::vector<double> mass;
    double total=0,rec[10][36]{},agr[10][36]{},kind[5]{};
    Mean mu;
    Atom map;
    int best=-1;
    double truth=0;
    static Atom decode(const Universe &u,int id,double w){
        Atom m;
        if(id>=4*N)m.key=(id-4*N)/2;
        else {m.p=u.ref[id/4];m.key=-1-((id>>1)&1);}
        m.sign=1-2*(id&1); m.w=w;
        return m;
    }
    Posterior(const Universe &u,const Counts &c,U *work):mass(S){
        double peak=-1;
        for(int j=0;j<N;++j){
            int r=0,a=0,nr=0,na=0;
            const auto &p=u.ref[j];
            for(int i=0;i<10;++i){
                int k=p[i];r+=c.r[i][k];a+=c.a[i][k];
                nr+=c.nr[i][k];na+=c.na[i][k];
            }
            mass[4*j]=u.factor(nr,r);mass[4*j+1]=u.factor(nr,-r);
            mass[4*j+2]=u.factor(na,a);mass[4*j+3]=u.factor(na,-a);
        }
        for(int j=0;j<=10;++j)for(int t=0;t<2;++t)
            mass[4*N+2*j+t]=u.factor(c.n,(1-2*t)*c.key[j])*(j==10?2*N:N/10.);
        for(int j=0;j<S;++j){
            if(mass[j]>peak){peak=mass[j];best=j;}
            total+=mass[j];
        }
        work[scored_rings]+=N;work[hypothesis_terms]+=S;
        for(auto &w:mass)w/=total;
        map=decode(u,best,mass[best]);
        for(int j=0;j<N;++j){
            double mr=mass[4*j],nr=mass[4*j+1],ma=mass[4*j+2],na=mass[4*j+3];
            kind[3]+=mr+nr;kind[4]+=ma+na;
            const auto &p=u.ref[j];
            for(int i=0;i<10;++i){
                int k=p[i];
                rec[i][k]+=mr+nr;
                agr[i][k]+=ma+na;
                mu.row[i].add(i,k,mr-nr,ma-na);
            }
        }
        for(int j=4*N;j<S;++j){
            Atom a=decode(u,j,mass[j]);
            kind[a.key==10?(a.sign==-1):2]+=a.w;
            for(int i=0;i<10;++i)mu.row[i].key+=a.w*(a.key==i?-a.sign:a.sign);
        }
        work[signed_margins]+=10*(2*N+22);
        truth=kind[0]+kind[1]+kind[2]+kind[3]*table.prob[2]+kind[4]*table.both;
    }
    std::vector<Atom> sample(const Universe &u,Rng &g,int trials,U *work)const{
        std::vector<Atom> bank;
        std::vector<double> sorted(trials);
        for(int k=0;k<trials;++k)sorted[k]=(k+g.draw())/trials;
        int a=0,last=-1;
        double r=mass[0];
        for(double x:sorted){
            while(r<=x&&a+1<S)r+=mass[++a];
            if(a!=last){bank.push_back(decode(u,a,0));last=a;}
            bank.back().w+=1./trials;
        }
        work[stratified_draws]+=trials;work[bank_states]+=bank.size();
        return bank;
    }
};
struct Option {
    int j=0,code=0,corr=0;
    double gain=0;
};
struct Choice {
    int key=-1,corr=0,relaxed=0;
    double gain=0,before=0;
    Option rules[10];
};
double norm(int code){
    switch(std::abs(code)){
        case 1:return table.prob[2];
        case 2:return table.both;
        case 3:case 4:return table.prob[1];
        default:return 0;
    }
}
Choice optimize(const Mean &m,const Counts &data,U *work){
    std::array<std::vector<Option>,10> options;
    Choice out;
    for(int i=0;i<10;++i){
        auto push=[&](int j,int k,int corr){
            ++work[local_tests];
            double gain=2*m.row[i].dot(i,j,k)-norm(k);
            Option a{j,k,corr,gain};
            if(a.gain>out.rules[i].gain)out.rules[i]=a;
            options[i].push_back(a);
        };
        push(0,0,0);
        bool first[10]{};
        for(int j=0;j<36;++j){
            int a=table.a[i][j],b=table.b[i][j];
            for(int t:{1,-1}){
                push(j,t,data.r[i][j]*t);push(j,2*t,data.a[i][j]*t);
                if(!first[a])push(j,3*t,data.s[i][a]*t);
                if(!first[b])push(j,4*t,data.s[i][b]*t);
            }
            first[a]=first[b]=true;
        }
        out.corr+=out.rules[i].corr;out.gain+=out.rules[i].gain;
    }
    out.before=out.gain;out.relaxed=out.corr;
    if(out.corr<0){
        constexpr int D=2*H+1;
        double dp[11][D]; int prev[11][D]{};
        for(auto &v:dp)std::fill_n(v,D,-1.e100);
        dp[0][H]=0;
        for(int i=0;i<10;++i){
            for(int j=0;j<D;++j)if(dp[i][j]>-1.e80){
                work[knapsack_steps]+=options[i].size();
                for(int k=0;k<int(options[i].size());++k){
                    auto z=options[i][k];
                    int b=j+z.corr;
                    double val=dp[i][j]+z.gain;
                    if(val>dp[i+1][b]){dp[i+1][b]=val;prev[i+1][b]=k;}
                }
            }
        }
        int j=std::max_element(dp[10]+H,dp[10]+D)-dp[10];
        out.corr=j-H;out.gain=dp[10][j];
        for(int i=9;i>=0;--i){
            out.rules[i]=options[i][prev[i+1][j]];j-=out.rules[i].corr;
        }
    }
    for(int key=0;key<=10;++key){
        double val=m.control(data.key[key]<0?-1:1,key);
        if(val>out.gain){out.key=key;out.gain=val;out.corr=data.key[key];}
    }
    return out;
}
void encode(const Choice &c,int *z){
    z[0]=c.key;
    if(c.key<0)for(int i=0;i<10;++i){
        auto h=c.rules[i];
        z[3*i+1]=table.a[i][h.j]; z[3*i+2]=table.b[i][h.j];z[3*i+3]=h.code;
    }
}
void summary(const Posterior &p,const Choice &c,int *out,double *scores){
    encode(c,out);out[31]=c.corr;out[32]=c.relaxed;
    out[33]=p.map.key;out[34]=p.map.sign;
    for(int i=0;i<10;++i)out[35+i]=p.map.p[i];
    for(int i=0;i<5;++i)scores[i]=p.kind[i];
    scores[5]=p.map.w;scores[6]=p.truth;scores[7]=c.gain/10;scores[8]=c.before/10;
    scores[9]=1.-.25*(p.truth-c.gain/10);
}
// An unconstrained-sign planning surrogate and exact-goal squared norm.
Choice relaxed(const Mean &m){
    Choice c;
    for(int i=0;i<10;++i){
        auto &z=c.rules[i];
        auto offer=[&](int j,int k,double dot){
            double v=2*std::abs(dot)-norm(k);
            if(v>z.gain)z={j,dot<0?-k:k,0,v};
        };
        for(int j=0;j<36;++j){
            offer(j,1,m.row[i].recent(i,j));
            offer(j,2,m.row[i].a[j]*table.both);
        }
        for(int a=0;a<10;++a)if(i!=a){
            int b=0;while(b==a||b==i)++b;
            offer(table.code[i][a][b],a<b?3:4,m.row[i].single[a]*table.prob[2]*.5);
        }
        c.gain+=z.gain;
    }
    for(int k=0;k<=10;++k)for(int s:{1,-1}){
        double val=m.control(s,k);
        if(val>c.gain){c.key=k;c.corr=s;c.gain=val;}
    }
    return c;
}
void add(Mean &m,const Atom &q,double amount){
    amount*=q.sign;
    if(q.key==-1){
        for(int i=0;i<10;++i)m.row[i].add(i,q.p[i],amount,0);
    }else if(q.key==-2){
        for(int i=0;i<10;++i)m.row[i].a[q.p[i]]+=amount;
    }else{
        for(int i=0;i<10;++i)m.row[i].key+=i==q.key?-amount:amount;
    }
}
double fixed(const Mean &m,const Choice &c){
    if(c.key>=0)return m.control(c.corr,c.key);
    double gain=0;
    for(int i=0;i<10;++i){
        auto v=c.rules[i];gain+=2*m.row[i].dot(i,v.j,v.code)-norm(v.code);
    }
    return gain;
}
double distance(const Mean &u,const Mean &v){
    // Off-diagonal inner products of Recent pairs occur at exactly one shared address.
    auto sq=[](double x){return x*x;};
    double d=0;
    for(int i=0;i<10;++i){
        const auto &a=u.row[i],&b=v.row[i];
        d+=sq(a.key-b.key);
        for(int j=0;j<10;++j)d+=table.prob[3]/3.*sq(a.single[j]-b.single[j]);
        for(int j=0;j<36;++j){
            d+=(table.prob[2]-2*table.prob[3]/3.)*sq(a.r[j]-b.r[j]);
            d+=table.both*sq(a.a[j]-b.a[j]);
        }
    }
    return d;
}
struct Value {
    double score=-1,mi=0,spread=0,switching=0;
};
struct Factors {
    float mask[13][13][2048];
    Factors(){
        for(int i=0;i<=12;++i)for(int j=0;j<=12;++j)
            for(int k=0;k<2048;++k){
                int a=i==12?1:2*((k>>i)&1)-1;
                int b=j==12?1:2*((k>>j)&1)-1;
                mask[i][j][k]=a*b;
            }
    }
};
struct Planner {
    static constexpr int size=128,quadrature=32,attempts=30;
    const Factors &fac;
    const Posterior &post;
    U *work;
    Rng g;
    std::vector<Atom> bank;
    Mean average;
    Choice base;
    std::vector<float> cells;
    int m;
    double cuts[quadrature];
    Value top;
    Word selected{};
    Planner(const Universe &u,const Factors &f,const Posterior &p,int prefix,U *bill):
        fac(f),post(p),work(bill),g{U(817208509+prefix*37)},bank(p.sample(u,g,size,bill)),
        cells(4096*bank.size()),m(bank.size()){
        for(const auto &a:bank)add(average,a,a.w);
        base=relaxed(average);
        for(int i=0;i<quadrature;++i)cuts[i]=(i+g.draw())/quadrature;
    }
    // Per-poll posterior variance under as-yet unchosen iid fair polarities.
    double variance(const Word &word){
        ++work[targeting_tests];
        int seen[10]{},times[10]{};
        double total=0;
        for(int t=0;t<12;++t){
            int i=word[t]>>1;
            auto &row=post.mu.row[i];
            double e=post.kind[0]+post.kind[1]+post.kind[2]-row.key*row.key;
            double last[10]{};
            for(int j=0;j<36;++j){
                int a=table.a[i][j],b=table.b[i][j];
                if(seen[a]||seen[b]){
                    last[seen[a]>seen[b]?a:b]+=row.r[j];
                    e+=post.rec[i][j];
                }
                if(seen[a]&&seen[b])e+=post.agr[i][j]-row.a[j]*row.a[j];
            }
            for(double v:last)e-=v*v;
            total+=e/(1.+times[i]*.16);++times[i];
            seen[i]=t+1;
        }
        return total;
    }
    Word permutation(){
        Word z;
        for(int i=0;i<12;++i)z[i]=2*(i<10?i:g.pick(10))+g.pick(2);
        g.shuffle(z);return z;
    }
    void alter(Word &w){
        ++work[moves_tried];
        int i=g.pick(12);
        if(g.pick(3)==0)std::swap(w[i],w[g.pick(12)]);
        else w[i]=g.pick(20);
    }
    Word hill(){
        auto w=permutation();
        double best=variance(w);
        for(int k=0;k<46;++k){
            Word z=w;alter(z);
            if(g.pick(3)==0)alter(z);
            double q=variance(z);
            if(q>best){best=q;w=z;}
        }
        return w;
    }
    Word target(){
        Word z;
        int m=0;
        for(int i=0;i<10;++i){
            auto &r=post.mu.row[i];
            if(std::abs(r.key)<std::abs(post.mu.row[m].key))m=i;
        }
        if(post.kind[0]+post.kind[1]+post.kind[2]>.65){
            if(g.pick(2))m=g.pick(10);
            for(auto &v:z)v=m*2+g.pick(2);
        }else{
            int a=g.pick(bank.size());
            for(int t=0;t<12;t+=3){
                int i=g.pick(10);
                int pair=bank[a].key>=0?g.pick(36):bank[a].p[i];
                z[t]=2*table.a[i][pair]+g.pick(2);
                z[t+1]=2*table.b[i][pair]+g.pick(2);
                z[t+2]=2*i+g.pick(2);
            }
        }
        return z;
    }
    Value assess(const Word &w){
        ++work[candidate_words];
        int history[12][10],last[10];
        std::fill_n(last,10,-1);
        for(int t=0;t<12;++t){
            std::copy_n(last,10,history[t]);
            last[w[t]>>1]=t;
        }
        // Exact joint response probabilities for this empirical posterior.
        double mixture[4096]{},active=0;
        for(int k=0;k<m;++k){
            const auto &q=bank[k];
            float *p=cells.data()+4096*k;
            p[0]=1;
            int effective=0;
            for(int t=0;t<12;++t){
                int n=1<<t;
                int i=w[t]>>1;
                int d=q.sign*((w[t]&1)?1:-1);
                int a=12,b=12;
                if(q.key>=0){
                    if(q.key==i)d=-d;
                }else{
                    int j=q.p[i];
                    a=history[t][table.a[i][j]];
                    int u=history[t][table.b[i][j]];
                    if(q.key==-1)a=std::max(a,u);else b=u;
                }
                if(a<0||b<0){
                    for(int j=0;j<n;++j){float v=2*p[j];p[j+n]=v;p[j]=v;}
                }else{
                    ++effective;
                    const float *gate=fac.mask[a][b];
                    for(int j=0;j<n;++j){
                        float v=p[j],z=d*gate[j];p[j+n]=v*(2.f+z);p[j]=v*(2.f-z);
                    }
                }
            }
            active+=q.w*effective;
            for(int y=0;y<4096;++y)mixture[y]+=q.w*p[y];
        }
        work[path_cells]+=U(m)*4095;
        work[outcomes]+=4096;work[active_steps]+=12*m;
        double entr=0,cdf=0;
        int a=0;
        Value v;
        for(int j=0;j<4096;++j){
            double prob=mixture[j]*0x1p-24;
            entr-=prob*std::log2(prob);cdf+=prob;
            if(a<quadrature&&cuts[a]<cdf){
                Mean conditional;
                for(int k=0;k<m;++k)
                    add(conditional,bank[k],bank[k].w*cells[k*4096+j]/mixture[j]);
                int start=a;
                while(a<quadrature&&cuts[a]<cdf)++a;
                work[local_updates]+=m*10;
                ++work[scenarios];
                double weight=double(a-start)/quadrature;
                v.spread+=weight*distance(average,conditional);
                v.switching+=weight*(relaxed(conditional).gain-fixed(conditional,base));
            }
        }
        // Information in bits plus two reductions in fresh signed-direction risk.
        v.mi=entr-12+active*(.75*std::log2(3.)-1.);
        v.score=v.mi+.7*(v.spread+v.switching);
        return v;
    }
    void run(double *trace){
        for(int j=0;j<attempts;++j){
            Word w;
            if(j<8)w=hill();
            else if(j<14)w=permutation();
            else if(j<19)w=target();
            else {
                w=selected;
                for(int n=g.pick(4)+1;n;--n)alter(w);
            }
            Value q=assess(w);
            for(int k=0;k<12;++k)trace[j*16+k]=w[k];
            trace[j*16+12]=q.mi;trace[j*16+13]=q.spread;
            trace[j*16+14]=q.switching;trace[j*16+15]=q.score;
            if(q.score>top.score+1e-12){top=q;selected=w;}
        }
    }
};
} // namespace
extern "C" int beacons(int n,const int *x,const int *y,int buyer,int *out,U *bill,
                       double *stats,double *trace){
    Universe u(bill);
    Counts counts;
    for(int i=0;i<n;++i)counts.append(x+12*i,y+12*i,bill);
    Posterior p(u,counts,bill);
    Choice c=optimize(p.mu,counts,bill);
    summary(p,c,out,stats);
    if(buyer){
        Factors f;
        Planner planner(u,f,p,n,bill);
        planner.run(trace);
        for(int i=0;i<12;++i)out[45+i]=planner.selected[i];
        stats[10]=planner.top.mi;stats[11]=planner.top.spread;
        stats[12]=planner.top.switching;stats[13]=planner.top.score;
    }
    return TOTAL;
}
