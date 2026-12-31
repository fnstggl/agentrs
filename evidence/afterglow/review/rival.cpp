// Single-preset Gaussian profile search and conditional input synthesis.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <tuple>
#include <vector>
namespace {
using namespace std;
using U=uint64_t;
using R=array<int,5>;
using V=array<int,5>;
using B=array<int,6>;
using Random=std::mt19937_64;
constexpr int NP=29160, NR=1024, E=5, dark=11, maxN=32;
constexpr double TWO=1.28;
constexpr R ID={0,1,2,3,4};
struct Local {R perm{},a{};};
struct Question {B x,m;array<double,6> y;};
struct Sum {
    double z=0,sq=0,yz=0;
    void tick(int v,double y) {z+=v;sq+=v*v;yz+=v*y;}
    void add(const Sum&src,double w=1.) {z+=w*src.z;sq+=w*src.sq;yz+=w*src.yz;}
};
struct Tape {vector<Question> jobs;bool opening=false;double white=0;};
struct Params {double g=1.,b=0;};
struct Total{
    double y=0,sq=0,b0=0;int n=0;
    void tick(double v){y+=v;sq+=v*v;n++;}
    Params ols(const Sum&t,bool restriction)const {
        double a=n*t.sq-t.z*t.z;
        double g=a>0?(n*t.yz-t.z*y)/a:0;
        if(restriction)g=clamp(g,.85,1.15);
        double b=(y-g*t.z)/n;
        if(restriction && abs(b)>2){
            b=clamp(b,-2.,2.);
            if(t.sq)g=clamp((t.yz-b*t.z)/t.sq,.85,1.15);
        }
        return {g,b};
    }
    double base(Params c)const{return sq-2*c.b*y+n*c.b*c.b;}
};
inline double term(const Sum& t,Params c){
    return c.g*(c.g*t.sq+2*c.b*t.z-2*t.yz);
}
struct Tables {
    vector<Local> rows;array<R,NR> old;
    array<int,4> cycle{};
    Tables(){
        R p=ID;
        do{
            for(int s=0;s<243;s++){
                int v=s;
                R a;
                for(int&x:a){x=1+v%3;v/=3;}
                rows.push_back({p,a});
            }
        }while(next_permutation(p.begin(),p.end()));
        for(int i=0;i<NR;i++){
            for(int j=0;j<5;j++)old[i][j]=(j+1+((i>>(2*j))&3))%5;
        }
        for(int k=0;k<4;k++)cycle[k]=k*341;
    }
};
inline int update(int a,int h,int x){return ((4-a)*h+2)/4+2*a*x;}
inline int step(const Local&t,const R*old,int x,int mask,R&u,R&v){
    R w;int z=0;
    for(int j=0;j<5;j++){
        int h=old?(u[j]+v[(*old)[j]]+1)/2:u[j];
        w[j]=update(t.a[j],h,(x>>t.perm[j])&1);
        z+=w[j]*((mask>>j)&1);
    }
    v=u;u=w;
    return z;
}
inline void apply(Sum&s,const Question&q,const Local&t,const R*old){
    R u{},v{};
    for(int k=0;k<6;k++)s.tick(step(t,old,q.x[k],q.m[k],u,v),q.y[k]);
}
inline Sum measure(const Tape&data,const Local&t,const R*old){
    Sum s;
    if(data.opening)s.tick(2*accumulate(t.a.begin(),t.a.end(),0),data.white);
    for(auto&q:data.jobs)apply(s,q,t,old);
    return s;
}
struct Match {int row;Sum s;};
struct Cell {
    vector<Match> v;
    void push(int i,Sum s){v.push_back({i,s});}
    // Stable conditional mass, moments and optionally draw probabilities.
    double evidence(Params c,double temp,Sum* mean=nullptr,vector<double>*cum=nullptr)const{
        double d=1e90;
        for(auto&z:v)d=min(d,term(z.s,c));
        double weight=0;
        Sum m;
        for(auto&z:v){
            double e=(d-term(z.s,c))/temp;
            if(e<-60&&!cum)continue;
            double a=e<-60?0:exp(e);
            weight+=a;
            if(mean)m.add(z.s,a);
            if(cum)cum->push_back(weight);
        }
        if(mean)mean->add(m,1./weight);
        return log(weight)-d/temp;
    }
};
struct Model{bool trail=false;int ri=0;array<int,8> rows{};};
struct Estimate {Params c;double value=-1e100;};
struct Bank {
    bool trail;
    int count;
    vector<array<Cell,8>> b;
    Bank(bool trail):trail(trail),count(trail?NR:1),b(count){}
};
constexpr int G=21;
Params grid(int k,double b0){
    return {.85+.05*(k/3),clamp(b0+(k%3-1)*.32,-2.,2.)};
}
using Survey=array<array<double,G>,2>;
struct State{
    array<Tape,8> data;
    Total t;
    double sign=1;
    U *bill;
    Tables tables;
    State(U *bill):bill(bill){}
    void opening(double*y){
        for(int i=0;i<11;i++)t.b0+=y[i]/11;
        sign=y[11]>t.b0?1:-1;
        t.b0=clamp(t.b0*sign,-2.,2.);
        for(int i=0;i<12;i++)t.tick(sign*y[i]);
        data[0].opening=true;
        data[0].white=sign*y[11];
    }
    void ingest(int *x,double *y){
        int p=x[0]/1024;
        Question q;
        for(int i=0;i<6;i++){
            q.x[i]=(x[i]/32)%32;
            q.m[i]=x[i]%32;
            q.y[i]=y[i]*sign;
            t.tick(q.y[i]);
        }
        data[p].jobs.push_back(q);
    }
    pair<double,R> route(){
        double best=1e90;
        R perm=ID,win=ID;
        do{
            Sum f;f.tick(40,data[0].white);
            for(auto&p:data)for(auto&q:p.jobs)for(int k=0;k<6;k++){
                int val=0;
                for(int j=0;j<5;j++)val+=((q.x[k]>>perm[j])&(q.m[k]>>j)&1)*8;
                f.tick(val,q.y[k]);
            }
            auto c=t.ols(f,true);
            double ss=t.base(c)+term(f,c);
            if(ss<best)best=ss,win=perm;
            bill[0]++;
        }while(next_permutation(perm.begin(),perm.end()));
        return {best,win};
    }
    // Four cyclic maps for the preliminary older-source proposal.
    void setup(int p,array<Cell,2>&v){
        for(int j=0;j<NP;j++){
            auto &u=tables.rows[j];
            v[0].push(j,measure(data[p],u,nullptr));
            for(auto r:tables.cycle)v[1].push(j,measure(data[p],u,&tables.old[r]));
        }
        bill[1]+=NP*E;
        bill[2]+=NP*E*(data[p].jobs.size()*6+data[p].opening);
    }
    void evaluate(array<Cell,2>&v,Survey&scores){
        for(int z=0;z<2;z++){
            double scale=z?2.9:TWO;
            for(int k=0;k<G;k++){
                scores[z][k]=v[z].evidence(grid(k,t.b0),scale)-log(double(v[z].v.size()));
                bill[3]+=v[z].v.size();
            }
        }
    }
    array<Estimate,2> start(const array<Survey,8>&scores){
        array<Estimate,2> r;
        for(int z=0;z<2;z++)
            for(int k=0;k<G;k++){
                Params c=grid(k,t.b0);
                double val=-t.base(c);
                for(auto&v:scores)val+=v[z][k]*(z?2.9:TWO);
                if(val>r[z].value)r[z]={c,val};
            }
        return r;
    }
    Params improve(Params c,const array<array<Cell,2>,8>&raw,int z){
        for(int k=0;k<2;k++){
            Sum avg;
            for(auto&u:raw){
                u[z].evidence(c,z?2.9:TWO,&avg);
                bill[3]+=u[z].v.size();
            }
            c=t.ols(avg,true);
        }
        return c;
    }
    void screen(Bank&bank,int p,const Cell&samples,Params c,int*retained){
        int orders=data[p].jobs.size();
        int width=orders<2?512:orders==2?224:96;
        vector<pair<double,int>> rank;
        if(!orders&&!data[p].opening)width=32;
        for(int i=0;i<NP;i++){
            double sum=0,d=1e90;
            for(int r=0;r<4;r++){
                double e=term(samples.v[4*i+r].s,c);
                d=min(e,d);sum+=e;
            }
            rank.emplace_back(.65*d+.0875*sum,i);
        }
        partial_sort(rank.begin(),rank.begin()+width,rank.end());
        retained[p]=width;
        bill[4]+=NP-width;
        vector<Match> all(width);
        for(int r=0;r<NR;r++){
            auto &bin=bank.b[r][p];
            double d=1e90;
            for(int i=0;i<width;i++){
                int j=rank[i].second;
                auto s=measure(data[p],tables.rows[j],&tables.old[r]);
                all[i]={j,s};
                d=min(d,term(s,c));
            }
            for(auto&a:all)
                if(term(a.s,c)<d+50)bin.v.push_back(a);
            bill[5]+=width;
            bill[6]+=bin.v.size();
        }
        bill[7]+=U(width)*NR*(orders*6+data[p].opening);
    }
    struct Point{double l;Params c;Sum mean;int r;};
    vector<Point> rank(const Bank&bank,Params c,double temp,bool moment){
        vector<Point> r;
        for(int k=0;k<bank.count;k++){
            Point p{-t.base(c)/temp,c,{},k};
            for(auto&b:bank.b[k]){
                p.l+=b.evidence(c,temp,moment?&p.mean:nullptr)-log(NP);
                bill[8]+=b.v.size();
            }
            p.l-=log(bank.count);
            r.push_back(p);
        }
        return r;
    }
    Estimate update_cal(const Bank&bank,Params c){
        double value=-1e90;
        for(int i=0;i<6;i++){
            auto r=rank(bank,c,TWO,true);
            double m=-1e100;
            for(auto&v:r)m=max(m,v.l);
            double a=0;
            Sum mean;
            for(auto&v:r){
                double w=exp(v.l-m);
                a+=w;
                mean.add(v.mean,w);
            }
            Sum s;s.add(mean,1./a);
            value=m+log(a);
            c=t.ols(s,true);
        }
        return {c,value};
    }
};
double unit(Random&r){return (r()>>11)*0x1.0p-53;}
int draw(const vector<double>&v,Random&r){
    double z=unit(r)*v.back();
    return min(int(v.size())-1,int(upper_bound(v.begin(),v.end(),z)-v.begin()));
}
void emit(const Tables&tables,const Model&m,int*out){
    out[0]=m.trail?3:2;
    for(int p=0;p<8;p++){
        const auto&v=tables.rows[m.rows[p]];
        for(int j=0;j<5;j++){
            out[1+p*10+j]=v.perm[j];
            out[6+p*10+j]=v.a[j];
        }
    }
    if(m.trail)copy_n(tables.old[m.ri].begin(),5,out+81);
}
struct Inverse:State{
    Random rng{65227};
    Inverse(U*bill):State(bill){}
    Sum fitted(const Model&m)const{
        Sum a;
        for(int i=0;i<8;i++)a.add(measure(data[i],tables.rows[m.rows[i]],m.trail?&tables.old[m.ri]:nullptr));
        return a;
    }
    // Approximate posterior simulation over the two calibrated laws.
    vector<Model> pool(const Bank&plain,const Bank&trail,Params a,Params b,int n,double*report){
        auto l=rank(plain,a,TWO,false);
        auto alternatives=rank(trail,b,TWO,false);
        l.insert(l.end(),alternatives.begin(),alternatives.end());
        double peak=-1e90;int best=-1;
        for(int i=0;i<=NR;i++)if(l[i].l>peak)peak=l[i].l,best=i;
        vector<double> cumulative;
        double z=0;
        for(auto&v:l)cumulative.push_back(z+=exp(v.l-peak));
        report[7]=1-cumulative[0]/z;
        report[8]=1/z;
        vector<Model> sample;
        vector<array<vector<double>,8>> cdf(l.size());
        for(int i=0;i<=n;i++){
            int k=i?draw(cumulative,rng):best;
            Model m;
            m.trail=k>0;
            m.ri=l[k].r;
            auto&cells=(k?trail:plain).b[m.ri];
            for(int p=0;p<8;p++){
                auto&bin=cells[p];
                if(i){
                    auto &weights=cdf[k][p];
                    if(weights.empty()){
                        weights.reserve(bin.v.size());
                        bin.evidence(l[k].c,TWO,nullptr,&weights);
                        bill[9]+=bin.v.size();
                    }
                    m.rows[p]=bin.v[draw(weights,rng)].row;
                }else{
                    double minloss=1e90;
                    for(auto&q:bin.v){
                        double v=term(q.s,l[k].c);
                        if(v<minloss)minloss=v,m.rows[p]=q.row;
                    }
                }
                if(!i)bill[9]+=bin.v.size();
            }
            sample.push_back(m);
        }
        return sample;
    }
    constexpr static int commands=14*64;
    array<int,commands> schedule;
    vector<array<double,41>> goal;
    void forecast(const Model&m,int *target)const{
        R u{},v{};
        for(int k=0;k<commands;k++){
            int w=schedule[k];
            if(w>=8192)u=v=R{};
            target[k]=step(tables.rows[m.rows[(w/1024)%8]],m.trail?&tables.old[m.ri]:nullptr,
                           w/32%32,w%32,u,v);
        }
    }
    void objectives(const vector<Model>&sample,Params a,Params b){
        int n=0;
        for(int q=0;q<64;q++)for(int j=0;j<(q%2?16:12);j++)
            schedule[n++]=(j?0:8192)+(rng()%8192);
        goal.resize(n);
        for(size_t h=1;h<sample.size();h++){
            int work[commands];
            forecast(sample[h],work);
            auto c=sample[h].trail?b:a;
            for(int k=0;k<n;k++)
                for(int j=0;j<=40;j++)goal[k][j]+=max(0.,8.-abs(j-work[k])*c.g);
        }
        bill[10]+=commands*(sample.size()-1);
    }
    double gain(const Model&x){
        int target[commands];
        forecast(x,target);
        double q=0;
        for(int k=0;k<commands;k++)q+=goal[k][target[k]];
        bill[11]++;
        return q;
    }
    Model project(const vector<Model>&sample,Params a,Params b,double*info){
        objectives(sample,a,b);
        Model answer;
        double utility=-1;
        auto accept=[&](Model m){
            double z=gain(m);
            if(z>utility)answer=m,utility=z;
        };
        for(auto&m:sample)accept(m);
        const double scale=(sample.size()-1)*8.*commands;
        info[9]=utility/scale;
        for(int pass=0;pass<3;pass++){
            double start=utility;
            if(answer.trail){
                for(int j=0;j<5;j++)
                    for(int a=0;a<4;a++){
                        Model proposal=answer;
                        proposal.ri=(proposal.ri&~(3<<(j*2)))|(a<<(j*2));
                        accept(proposal);
                    }
            }
            for(int p=0;p<8;p++){
                vector<int> keys;
                for(const auto&m:sample)if(m.trail==answer.trail)keys.push_back(m.rows[p]);
                sort(keys.begin(),keys.end());keys.erase(unique(keys.begin(),keys.end()),keys.end());
                for(int key:keys){
                    Model proposal=answer;proposal.rows[p]=key;accept(proposal);
                }
            }
            if(utility==start)break;
        }
        info[10]=utility/scale;
        return answer;
    }
    void solve(int *out,double *report,int*retained){
        auto [loss,binding]=route();
        report[0]=loss;
        if(loss<t.n*1.32){
            if(binding!=ID){out[0]=1;copy_n(binding.begin(),5,out+1);}
            return;
        }
        array<array<Cell,2>,8> raw;
        array<Survey,8> screen_scores;
        for(int p=0;p<8;p++)setup(p,raw[p]),evaluate(raw[p],screen_scores[p]);
        auto rough=start(screen_scores);
        Params f=improve(rough[0].c,raw,0),g=improve(rough[1].c,raw,1);
        Bank plain(false),trail(true);
        for(int p=0;p<8;p++){
            plain.b[0][p]=move(raw[p][0]);
            screen(trail,p,raw[p][1],g,retained);
            raw[p][1].v.clear();
        }
        auto fade=update_cal(plain,f);
        auto late=update_cal(trail,g);
        report[1]=fade.c.g*sign;report[2]=fade.c.b*sign;report[3]=fade.value;
        report[4]=late.c.g*sign;report[5]=late.c.b*sign;report[6]=late.value;
        auto sample=pool(plain,trail,fade.c,late.c,192,report);
        emit(tables,sample[0],out+86);
        auto answer=project(sample,fade.c,late.c,report);
        emit(tables,answer,out);
        auto model=fitted(answer);
        auto c=t.ols(model,false);
        report[11]=t.base(c)+term(model,c);
    }
};
}
extern "C" void solve(int n,int*x,double*y,int*out,U*bill,double*metrics,int*retained){
    Inverse test(bill);test.opening(y);
    for(int j=2;j<n;j++)test.ingest(x+6*j,y+6*j);
    test.solve(out,metrics,retained);
}

namespace {
struct Buyer:State{
    static constexpr int N=384;
    struct Draw{int row;int context;R u{},v{};};
    array<Draw,N> pool{};
    array<array<Cell,2>,8> cells;
    array<Params,2> cal{};
    array<array<Sum,2>,8> moments{};
    array<array<double,2>,8> likelihood{};
    array<double,8> uncertainty{};
    bool static_seen=false;
    R static_p{};
    double avoid=0;
    Random rng{1109221};
    Buyer(U*bill):State(bill){}
    Params mean(int z)const{
        Sum s;
        for(auto&p:moments)s.add(p[z]);
        return t.ols(s,true);
    }
    void observe(int p){
        auto&where=cells[p];
        if(where[0].v.empty())setup(p,where);
        else{
            for(int z=0;z<2;z++){
                int n=0;
                for(auto&u:where[z].v){
                    apply(u.s,data[p].jobs.back(),tables.rows[u.row],z?&tables.old[tables.cycle[n++%4]]:nullptr);
                }
                bill[1]+=where[z].v.size();
                bill[2]+=6*where[z].v.size();
            }
        }
        for(int z=0;z<2;z++){
            auto&v=where[z];
            auto temperature=z?3.0:1.85;
            auto&stat=moments[p][z];
            stat={};
            double loss=v.evidence(cal[z],temperature,&stat)-log(v.v.size());
            bill[3]+=v.v.size();
            likelihood[p][z]=loss*temperature+(z?1.1:0)*data[p].jobs.size();
            cal[z]=mean(z);
        }
    }
    void select(int p){
        bool uniform=cells[p][0].v.empty();
        // Future older-source combinations remain random when their
        // projection to the cyclic surrogate is only weakly identified.
        vector<double> fmt[2];
        if(!uniform)for(int z=0;z<2;z++){
            auto&sel=cells[p][z];
            sel.evidence(cal[z],z?2.45:1.67,nullptr,&fmt[z]);
            bill[3]+=sel.v.size();
        }
        double odds=0;
        for(auto&scores:likelihood)odds+=scores[0]-scores[1];
        avoid=.04+.92/(1.+exp(clamp(odds/8.,-30.,30.)));
        for(auto &s:pool){
            int z=unit(rng)<avoid;
            s=Draw{};
            if(uniform){
                s.row=rng()%NP;
                s.context=z?int(rng()%NR):-1;
            }else{
                int k=draw(fmt[z],rng);
                s.row=cells[p][z].v[k].row;
                s.context=z?(rng()%2?tables.cycle[k%4]:int(rng()%NR)):-1;
            }
        }
    }
    double difference(const Draw&a,const Draw&b)const{
        auto &l=tables.rows[a.row],&r=tables.rows[b.row];double q=0;
        for(int k=0;k<5;k++)
            q+=(l.perm[k]!=r.perm[k])*3.+abs(l.a[k]-r.a[k])*.75;
        if((a.context<0)!=(b.context<0))q+=.8;
        else if(a.context>=0)for(int j=0;j<5;j++)
            q+=.07*(tables.old[a.context][j]!=tables.old[b.context][j]);
        return q;
    }
    double difficulty(){
        double sum=0;
        for(int i=0;i<N/2;i++)sum+=difference(pool[2*i],pool[2*i+1]);
        return sum/(N/2);
    }
    void suggest(int p,int*word,double*forecast,double*info){
        array<double,N/2> weight;
        for(int i=0;i<N/2;i++)weight[i]=.015+difference(pool[2*i],pool[2*i+1]);
        double spread[81];
        for(int i=0;i<=80;i++)spread[i]=exp(-(i-40)*(i-40)/3.4);
        for(int q=0;q<6;q++){
            double scores[1024]{};
            for(int j=0;j<N/2;j++){
                const auto &a=pool[2*j],&b=pool[2*j+1];
                auto&sa=tables.rows[a.row];auto&sb=tables.rows[b.row];
                int baseline[5];
                for(int m=0;m<5;m++){
                    auto level=[&](const Draw&d,const Local&s){
                        int h=d.context<0?d.u[m]:(d.u[m]+d.v[tables.old[d.context][m]]+1)/2;
                        return update(s.a[m],h,0);
                    };
                    baseline[m]=level(a,sa)-level(b,sb);
                }
                for(int x=0;x<32;x++){
                    int val[32]{};
                    for(int k=0;k<5;k++){
                        int d=baseline[k]+2*(sa.a[k]*((x>>sa.perm[k])&1)-sb.a[k]*((x>>sb.perm[k])&1));
                        for(int r=0;r<(1<<k);r++)val[(1<<k)+r]=val[r]+d;
                    }
                    for(int k=1;k<32;k++)scores[x*32+k]+=weight[j]*(1-spread[val[k]+40]);
                }
            }
            int cmd=int(max_element(scores,scores+1024)-scores);
            if(cmd==0)cmd=int((rng()%32)*32+1+rng()%31);
            word[q]=p*1024+cmd;
            info[3+q]=scores[cmd];
            int ans[N];
            double pred=0;
            for(int i=0;i<N;i++){
                auto &z=pool[i];
                ans[i]=step(tables.rows[z.row],z.context<0?nullptr:&tables.old[z.context],
                            cmd/32,cmd%32,z.u,z.v);
                auto c=cal[z.context>=0];
                pred+=sign*(ans[i]*c.g+c.b);
            }
            forecast[q]=pred/N;
            for(int k=0;k<N/2;k++)
                weight[k]*=.045+.955*spread[40+ans[2*k]-ans[2*k+1]];
        }
        bill[4]+=6*1024;bill[5]+=6*31*32*N/2;bill[6]+=6*N;
    }
    void next(int n,int*x,double*y,int*word,double*forecast,double*info){
        if(n==2){
            opening(y);
            cal[0]=cal[1]={1,t.b0};
        }else{
            int*last=x+6*n-6;
            ingest(last,y+6*n-6);
            int p=last[0]/1024;
            if(!static_seen&&n>=4&&n<=7){
                auto hit=route();
                if(hit.first<1.15*t.n){
                    static_seen=true;
                    static_p=hit.second;
                }
            }
            if(!static_seen){
                observe(p);
                select(p);
                uncertainty[p]=difficulty();
            }
        }
        int p=(n-2)%8;
        if(n>=10&&!static_seen){
            double merit=-1;
            for(int i=0;i<8;i++){
                int j=data[i].jobs.size();
                double v=(j<2?100.:0.)+uncertainty[i]/(j*j)+.15/j;
                if(j<6&&v>merit)merit=v,p=i;
            }
        }
        if(static_seen){
            Sum f;f.tick(40,data[0].white);
            auto predict=[&](int x,int m){
                int v=0;
                for(int i=0;i<5;i++)v+=8*((x>>static_p[i])&(m>>i)&1);
                return v;
            };
            for(auto&d:data)for(auto&q:d.jobs)
                for(int k=0;k<6;k++)f.tick(predict(q.x[k],q.m[k]),q.y[k]);
            Params c=t.ols(f,true);
            for(int k=0;k<6;k++){
                word[k]=p*1024+rng()%1024;
                forecast[k]=sign*(c.g*predict(word[k]/32%32,word[k]%32)+c.b);
            }
            info[0]=1;
            bill[7]+=t.n+6;
            return;
        }
        select(p);
        info[1]=avoid;
        info[2]=difficulty();
        suggest(p,word,forecast,info);
    }
};
}
extern "C" void* begin_order(U*bill){return new Buyer(bill);}
extern "C" void finish_order(void*p){delete static_cast<Buyer*>(p);}
extern "C" void advance(void*p,int n,int*x,double*y,int*word,double*forecast,double*info){
    static_cast<Buyer*>(p)->next(n,x,y,word,forecast,info);
}
