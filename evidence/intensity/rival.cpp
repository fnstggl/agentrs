// Discrete conditional reconstruction. C++17. One invocation owns all state.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
using std::array;
using std::vector;
constexpr int P=12,N=256,G=768;
constexpr double SIG=160;
using Vec=array<int,P>;
struct Axis {int mode,lag; Vec w;};
using Program=array<Axis,2>;
using Gains=array<double,3>;
struct Fit {Program p; Gains a; double loss;};
struct Meter {
    uint64_t restarts=0,sweeps=0,sites=0,retained=0,proposals=0,projections=0,profiles=0;
    uint64_t samples=0,judged=0,panel=0,degenerate=0,polish=0;
    uint64_t families=0,draws=0,static_control=0,isolated=0;
};
struct Random {
    uint64_t state=103125401;
    uint64_t bits(){
        uint64_t q=(state+=0x9e3779b97f4a7c15ULL);
        q=(q^(q>>30))*0xbf58476d1ce4e5b9ULL;
        q=(q^(q>>27))*0x94d049bb133111ebULL;
        return q^(q>>31);
    }
    double u(){return ((bits()>>12)+0.5)*0x1p-52;}
    int num(int n){return int(u()*n);}
    double normal(){return std::sqrt(-2*std::log(u()))*std::cos(6.283185307179586*u());}
    double truncated(double mu,double sd,double lo,double hi){
        double l=(lo-mu)/sd,h=(hi-mu)/sd;
        // Rejection from a near-flat density, normal or exponential tail.
        bool flip=h<0;
        if(flip){double t=-h; h=-l; l=t;}
        double a=0;
        for(int i=0;i<256;++i){
            if((h-l)*(1+std::max(l,0.0))<2){
                a=l+u()*(h-l);
                if(u()<=std::exp(.5*(std::pow(std::max(l,0.0),2)-a*a))) break;
            }else if(l>0){
                double rate=.5*(l+std::sqrt(l*l+4));
                a=l-std::log(u())/rate;
                if(a<h && u()<=std::exp(-.5*(a-rate)*(a-rate))) break;
            }else{
                a=normal();
                if(a>l && a<h) break;
            }
        }
        return std::clamp(mu+(flip?-sd:sd)*a,lo,hi);
    }
};

struct Template {
    double u[P][N],v[P][N],k[P][N];
};
inline int signbit(int w,int j){ return w?2*(((w-1)>>j)&1)-1:0; }
inline int slot(const Axis& a){return a.mode?4*(a.mode-1)+a.lag:0;}
struct Data {
    Template t[13]; double y[N]; int n;
    void prepare(int len,const int* x,const double* z){
        n=len;
        for(int i=0;i<n;++i) y[i]=z[i];
        for(int k=0;k<13;++k){
            int lag=k?(k-1)%4+1:0,mode=k?(k-1)/4+1:0;
            for(int j=0;j<P;++j) for(int i=0;i<n;++i){
                int a=signbit(x[i],j),b=(i%8>=lag && lag)?signbit(x[i-lag],j):0;
                auto& c=t[k];
                c.u[j][i]=mode==2?a-b:mode==3?a+b:a;
                c.v[j][i]=mode==1?b:0;
                c.k[j][i]=c.u[j][i]*c.u[j][i]+c.v[j][i]*c.v[j][i];
            }
        }
    }
};
struct Moment{
    double f,g,ff,gg,fg,y,yf,yg,yy,n;
    void read(const Data& d,const double* u,const double* v){
        f=g=ff=gg=fg=y=yf=yg=yy=0;n=d.n;
        for(int i=0;i<d.n;++i){
            double a=u[i],b=v[i],z=d.y[i];
            f+=a;g+=b;ff+=a*a;gg+=b*b;fg+=a*b;y+=z;yf+=a*z;yg+=b*z;yy+=z*z;
        }
    }
    double loss(const Gains& a)const{
        auto [r,s,b]=a;
        return (yy+r*(r*ff+2*s*fg+2*b*f-2*yf)+s*(s*gg+2*b*g-2*yg)+b*(b*n-2*y))/(2*SIG*SIG);
    }
    bool unconstrained(Gains& a)const{
        double A=ff-f*f/n,B=fg-f*g/n,C=gg-g*g/n,r=yf-y*f/n,s=yg-y*g/n;
        double D=A*C-B*B;
        if(D<=std::max(1.e-10,1e-13*A*C)) return false;
        a[0]=(C*r-B*s)/D;a[1]=(A*s-B*r)/D;
        a[2]=(y-f*a[0]-g*a[1])/n;
        return true;
    }
    // Minimize over the prior box by checking its six faces and edges.
    double profile(Gains& out)const{
        constexpr double lo[3]={.65,.65,-240},hi[3]={1.35,1.35,240};
        Gains b{};
        if(unconstrained(b) && b[0]>=lo[0] && b[0]<=hi[0] && b[1]>=lo[1] &&
           b[1]<=hi[1] && std::abs(b[2])<=240){out=b;return loss(out);}
        double m[3][3]={{ff,fg,f},{fg,gg,g},{f,g,n}},r[3]={yf,yg,y};
        double best=1e300;
        auto candidate=[&](){double score=loss(b);if(score<best){best=score;out=b;}};
        for(int t=0;t<3;++t)for(double fixed:{lo[t],hi[t]}){
            b[t]=fixed;
            int j=(t+1)%3,k=(t+2)%3;
            double A=m[j][j],B=m[j][k],C=m[k][k],D=A*C-B*B;
            double h=r[j]-fixed*m[t][j],v=r[k]-fixed*m[t][k];
            if(D>0){
                b[j]=(C*h-B*v)/D;b[k]=(A*v-B*h)/D;
                if(b[j]>=lo[j] && b[j]<=hi[j] && b[k]>=lo[k] && b[k]<=hi[k])candidate();
            }
            // Cyclic indexing covers every pair of fixed coordinates once.
            for(double z:{lo[j],hi[j]}){
                b[j]=z; b[k]=C?std::clamp((v-B*z)/C,lo[k],hi[k]):lo[k];
                candidate();
            }
        }
        return best;
    }
    void draw(Gains& a,Random& rng,double temp)const{
        double sd=SIG*std::sqrt(temp);
        for(int j=0;j<3;++j){
            a[2]=rng.truncated((y-a[0]*f-a[1]*g)/n,sd/std::sqrt(n),-240,240);
            a[0]=ff?rng.truncated((yf-a[2]*f-a[1]*fg)/ff,sd/std::sqrt(ff),.65,1.35):.65+.70*rng.u();
            a[1]=gg?rng.truncated((yg-a[2]*g-a[0]*fg)/gg,sd/std::sqrt(gg),.65,1.35):.65+.70*rng.u();
        }
    }
};

struct Signal{
    double u[N],v[N],f[N];
    void build(const Template& t,const Vec& w,int n){
        std::fill_n(u,n,0);std::fill_n(v,n,0);
        for(int j=0;j<P;++j)for(int i=0;i<n;++i){
            u[i]+=t.u[j][i]*w[j];v[i]+=t.v[j][i]*w[j];
        }
        for(int i=0;i<n;++i)f[i]=u[i]*u[i]+v[i]*v[i];
    }
};
struct Chain {
    Signal z[2];
    Fit fit;
    Moment m;
    void init(const Data& d,Program p,Meter& cost){
        fit.p=p;
        for(int j=0;j<2;++j)z[j].build(d.t[slot(p[j])],p[j].w,d.n);
        profile(d,cost);
    }
    void profile(const Data& d,Meter& cost){
        m.read(d,z[0].f,z[1].f);
        fit.loss=m.profile(fit.a);++cost.profiles;
    }
    void sweep(const Data& d,Random& rng,double T,bool sample,Meter& cost){
        ++cost.sweeps;cost.draws+=sample?1:0;
        if(sample)m.draw(fit.a,rng,T);
        int order[2*P];for(int j=0;j<2*P;++j)order[j]=j;
        for(int q=2*P;q>0;--q){
            int u=rng.num(q),key=order[u];order[u]=order[q-1];
            int k=key/P,j=key%P;
            int& w=fit.p[k].w[j];
            const auto& t=d.t[slot(fit.p[k])];
            auto& axis=z[k];
            double r=fit.a[k],s=fit.a[1-k],b=fit.a[2];
            double c1=0,c2=0,c3=0,c4=0;
            for(int i=0;i<d.n;++i){
                double e=r*axis.f[i]+s*z[1-k].f[i]+b-d.y[i];
                double h=2*r*(axis.u[i]*t.u[j][i]+axis.v[i]*t.v[j][i]);
                double a=r*t.k[j][i];
                c1+=e*h;c2+=h*h+2*e*a;c3+=h*a;c4+=a*a;
            }
            double values[17],best=1e300;int win=8+w;
            for(int v=0;v<17;++v){
                double a=v-8-w,loss=a*(2*c1+a*(c2+a*(2*c3+a*c4)));
                values[v]=loss;
                if(loss<best){best=loss;win=v;}
            }
            if(T>0){
                double sum=0;
                for(double& v:values){sum+=std::exp((best-v)/(2*SIG*SIG*T));v=sum;}
                double threshold=sum*rng.u();
                win=0;while(win<16 && values[win]<=threshold)++win;
            }
            int dx=win-8-w;
            ++cost.sites;cost.proposals+=17;
            if(dx==0){++cost.retained;continue;}
            w+=dx;
            for(int i=0;i<d.n;++i){
                axis.u[i]+=t.u[j][i]*dx;axis.v[i]+=t.v[j][i]*dx;
                axis.f[i]=axis.u[i]*axis.u[i]+axis.v[i]*axis.v[i];
            }
        }
        if(sample){
            m.read(d,z[0].f,z[1].f);fit.loss=m.loss(fit.a);
        }else profile(d,cost);
    }
};
bool better(const Fit& a,const Fit& b){return a.loss<b.loss;}
using Beam=vector<Fit>;
void keep(Beam& pool,const Fit& f,int limit){
    if(int(pool.size())>=limit && pool.back().loss<=f.loss) return;
    auto it=std::lower_bound(pool.begin(),pool.end(),f,better);
    if(it!=pool.end() && it->loss==f.loss) return;
    pool.insert(it,f);if(int(pool.size())>limit)pool.pop_back();
}
Program make(int mode,int d,int e){
    return Program{Axis{mode,d,{}},Axis{mode==2?3:mode,e,{}}};
}
void randomize(Program& p,Random& rng){
    for(auto& axis:p)for(int& v:axis.w)v=rng.num(17)-8;
}
void anneal(const Data& d,Random& rng,Beam& bank,Program p,int steps,Meter& cost){
    ++cost.restarts;
    Chain c;c.init(d,p,cost);
    Fit best=c.fit;
    for(int i=0;i<steps;++i){
        double T=i<steps-3?std::exp(2.1-4.5*i/(steps-3)):0;
        c.sweep(d,rng,T,false,cost);
        if(c.fit.loss<best.loss)best=c.fit;
    }
    keep(bank,best,24);
}

struct Group {Program family;Beam pool;};
struct Search {
    Data d;
    Meter work{};
    Random rng;
    double sign;
    Fit keepfit,map,choice;
    vector<Group> groups;
};
}
namespace {
void explore(Search& v,int n,const int* x,const double* y){
    auto& cost=v.work;
    auto& rng=v.rng;
    auto& d=v.d;
    bool blind=true;
    double null=0,signal=0;int empty=0;
    for(int i=0;i<n;++i){
        bool active=false;
        for(int j=1;j<=std::min(4,i%8);++j)active|=(x[i-j]!=0);
        if(active && x[i])blind=false;
        if(!active && !x[i]){null+=y[i];++empty;}
        else signal+=y[i];
    }
    v.sign=signal/(n-empty)>=null/empty?1:-1;
    d.prepare(n,x,y);
    for(int i=0;i<n;++i)d.y[i]*=v.sign;
    auto base=make(0,0,0);
    for(int j=0;j<P;++j){base[0].w[j]=4;base[1].w[j]=j%2?-4:4;}
    Chain c;c.init(d,base,cost);
    v.keepfit=c.fit;
    auto& groups=v.groups;
    groups.push_back({make(0,0,0),{}});
    for(int i=1;i<=4;++i)for(int j=i+1;j<=4;++j)groups.push_back({make(1,i,j),{}});
    if(!blind)for(int i=1;i<=4;++i)for(int j=1;j<=4;++j)if(i!=j)groups.push_back({make(2,i,j),{}});
    cost.families=groups.size();cost.isolated=blind;
    for(auto& group:groups){
        for(int t=0;t<12;++t){
            Program p=group.family;randomize(p,rng);
            anneal(d,rng,group.pool,p,15,cost);
        }
    }
    auto sort=[&](){
        std::stable_sort(groups.begin(),groups.end(),[](const Group& a,const Group& b){
            return better(a.pool[0],b.pool[0]);});
    };sort();
    for(int j=0;j<7;++j){
        auto& group=groups[j];
        for(int t=0;t<16;++t){
            Program p=group.family;
            randomize(p,rng);
            if(t>=4){
                auto q=groups[rng.num(6)].pool[0].p;
                if(t%2)std::swap(q[0],q[1]);
                p[0].w=q[0].w;
                if(t>=8)p[1].w=q[1].w;
            }
            anneal(d,rng,group.pool,p,18,cost);
        }
    }
    sort();
    if(v.keepfit.loss<groups[0].pool[0].loss+32){
        v.map=v.choice=v.keepfit;
        cost.static_control=1;groups.clear();return;
    }
    for(int j=0;j<4;++j){
        auto& group=groups[j];
        if(j && group.pool[0].loss>groups[0].pool[0].loss+45)break;
        for(int t=0;t<32;++t){
            auto p=group.pool[rng.num(std::min(6,int(group.pool.size())))].p;
            if(t%4==0)randomize(p,rng);
            else if(t%4==1){
                auto& z=p[rng.num(2)];
                for(int& w:z.w)w=rng.num(17)-8;
            }else{
                for(auto& z:p){
                    double factor=.75+.5*rng.u();
                    for(int& w:z.w)w=std::clamp(int(std::round(factor*w)),-8,8);
                }
            }
            anneal(d,rng,group.pool,p,20,cost);
        }
    }
    sort();
    v.map=v.choice=groups[0].pool[0];
}
// An independent forecast panel with both public frame processes.
using Panel = array<double,G>;
struct Sandbox {
    int x[G];
    Sandbox(Random& r){
        for(int i=0;i<G;++i){
            x[i]=1+r.num(4096);
            if(i>=G/2 && i%16){
                double u=r.u();
                if(u<.4)x[i]=x[i-1];
                else if(u<.7)x[i]=4097-x[i-1];
            }
        }
    }
    void project(const Axis& a,Panel& output)const{
        int q[G];
        std::fill_n(q,G,0);
        for(int j=0;j<P;++j){
            int w=a.w[j];
            for(int i=0;i<G;++i) q[i]+=(((x[i]-1)>>j)&1)?w:-w;
        }
        for(int i=0;i<G;++i){
            int u=q[i],v=i%16<a.lag?0:q[i-a.lag];
            output[i]=a.mode==0?u*u:a.mode==1?u*u+v*v:a.mode==2?(u-v)*(u-v):(u+v)*(u+v);
        }
    }
};
constexpr int bins=385;
constexpr int radius=bins/2;
struct Posterior {
    vector<Panel> obs;
    Panel mean{};
    vector<array<float,bins>> credits;
    void add(const Fit& f,const Sandbox& panel){
        Panel a,b;
        panel.project(f.p[0],a);panel.project(f.p[1],b);
        obs.emplace_back();
        for(int i=0;i<G;++i){
            double val=f.a[2]+f.a[0]*a[i]+f.a[1]*b[i];
            obs.back()[i]=val;
            mean[i]+=val;
        }
    }
    void compile(){
        int n=obs.size();
        credits.resize(G);
        for(int i=0;i<G;++i){
            mean[i]/=n;
            double diff[bins+1]{};
            for(auto& row:obs){
                // The 16 bins k-8,...,k+7 have center k-1/2.
                double v=(row[i]-mean[i])/20+radius+.5;
                int k=int(std::floor(v));
                double a=v-k;
                auto add=[&](int ix,double w){diff[std::clamp(ix,0,bins)]+=w;};
                add(k-8,1-a); add(k-7,a); add(k+8,-(1-a));add(k+9,-a);
            }
            // Taper the boundary using one more smoothing pass.
            for(int j=1;j<bins;++j)diff[j]+=diff[j-1];
            for(int j=0;j<bins;++j){
                double t=double(j-radius)/8;
                double hit=0;
                for(int k=-3;k<=3;++k)hit+=(4-std::abs(k))*diff[std::clamp(j+k,0,bins-1)];
                credits[i][j]=float(hit/(16*n)+.06/(1+t*t));
            }
        }
    }
    double score(const Panel& x,const Panel& y,const Gains& w)const{
        double total=0;
        for(int i=0;i<G;++i){
            double v=(x[i]*w[0]+y[i]*w[1]+w[2]-mean[i])/20+radius;
            if(v<=0 || v>=bins-1)continue;
            int j=int(v);
            total+=credits[i][j]+(v-j)*(credits[i][j+1]-credits[i][j]);
        }
        return total/G;
    }
};
void distill(Search& v){
    if(v.groups.empty())return;
    auto& d=v.d;
    auto& r=v.rng;
    auto& work=v.work;
    Random independent;
    independent.state=5103407129;
    Sandbox panel(independent);
    Posterior post;
    Beam candidates;
    bool blind=v.groups.size()==7;
    for(auto& g:v.groups)if(g.pool.front().loss<v.map.loss+10)
        for(auto& f:g.pool)if(f.loss<v.map.loss+16)candidates.push_back(f);
    // Approximate mode mixture, with equal-prior aliases handled analytically
    // when no two nonzero frames overlap at any permitted lag.
    vector<double> mass;
    double normalizer=0;
    for(auto& g:v.groups){
        double delta=g.pool.front().loss-v.map.loss;
        normalizer+=std::exp(-.6*delta)*(g.family[0].mode==0?6.:1.);
        mass.push_back(normalizer);
    }
    for(int start=0;start<24;++start){
        int id=std::lower_bound(mass.begin(),mass.end(),normalizer*(start+.5)/24)-mass.begin();
        auto& pool=v.groups[id].pool;
        int m=1;
        while(m<6 && m<int(pool.size()) && pool[m].loss<pool.front().loss+16)++m;
        Chain chain;chain.init(d,pool[(start%3==0)?0:r.num(m)].p,work);
        for(int j=0;j<72;++j){
            double t=j<8?1.8:1.;
            chain.sweep(d,r,t,true,work);
            if(j>=24 && j%3==2){
                Fit f=chain.fit;
                ++work.samples;
                if(j%6==5)candidates.push_back(f);
                if(blind && f.p[0].mode==1){
                    post.add(f,panel);post.add(f,panel);
                    f.p[0].mode=2;f.p[1].mode=3;post.add(f,panel);
                    f.p[0].mode=3;f.p[1].mode=2;post.add(f,panel);
                }else if(blind){
                    for(int q=0;q<4;++q)post.add(f,panel);
                }else post.add(f,panel);
            }
        }
    }
    post.compile();
    work.panel=post.obs.size()*G;
    Beam leading;
    auto evaluate=[&](const Program& p){
        ++work.judged;
        Signal a,b;
        a.build(d.t[slot(p[0])],p[0].w,d.n);
        b.build(d.t[slot(p[1])],p[1].w,d.n);
        Moment stats;stats.read(d,a.f,b.f);
        Gains g;
        if(!stats.unconstrained(g)){
            ++work.degenerate;return -1.0;
        }
        Panel u,vv;
        panel.project(p[0],u);panel.project(p[1],vv);
        ++work.projections;
        return post.score(u,vv,g);
    };
    for(auto& f:candidates){
        double score=evaluate(f.p);if(score<0)continue;
        keep(leading,Fit{f.p,{},-score},7);
    }
    if(leading.empty())return;
    auto best=leading.front();
    for(auto initial:leading){
        for(int pass=0;pass<3;++pass){
            bool changed=false;
            for(int j=0;j<2*P;++j){
                Fit win=initial;
                int a=j/P,b=j%P;
                for(int q:{-2,-1,1,2}){
                    auto p=initial.p;
                    int& w=p[a].w[b];w+=q;
                    if(std::abs(w)>8)continue;
                    double score=evaluate(p);++work.polish;
                    if(-score<win.loss-1.e-10)win=Fit{p,{},-score};
                }
                if(better(win,initial)){changed=true;initial=win;}
            }
            if(!changed)break;
        }
        if(better(initial,best))best=initial;
    }
    Chain q;q.init(d,best.p,work);
    v.choice=q.fit;
}

void export_program(int* ptr,const Program& p){
    for(auto& z:p){
        *ptr++=z.mode;*ptr++=z.lag;for(int w:z.w)*ptr++=w;
    }
}
}
extern "C" int intensity_fit(int n,const int* x,const double* y,int* result,double* summary,uint64_t* counts){
    if(n!=128 && n!=256)return 1;
    for(int i=0;i<n;++i){
        if(x[i]<0 || x[i]>4096 || !std::isfinite(y[i]))return 2;
        if((i<15 && x[i]!=0) || (i==15 && x[i]!=4096))return 3;
    }
    Search v;
    explore(v,n,x,y);
    distill(v);
    export_program(result,v.choice.p);
    export_program(result+28,v.map.p);
    int i=0;
    for(double z:{v.sign,v.map.loss,v.keepfit.loss,v.choice.loss})summary[i++]=z;
    auto& c=v.work;
    i=0;for(auto a:{c.restarts,c.sweeps,c.sites,c.retained,c.proposals,c.projections,c.profiles,c.samples,c.judged,c.panel,c.degenerate,c.polish,c.families,c.draws,c.static_control,c.isolated})counts[i++]=a;
    return 0;
}
