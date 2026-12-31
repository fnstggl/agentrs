// Exact paid profiles and a rejection proposal over all ordered matchings.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using Byte=std::uint8_t;
using U=std::uint64_t;
using Rng=std::mt19937_64;
constexpr int MAXN=32, SITE=8, EC=64*25, MATCH=1680, FLAGS=4;
constexpr double SIGMA=1.25, VAR2=2*SIGMA*SIGMA, LN2=.69314718055994530942;
constexpr double LO=.85, HI=1.15, CONST=2.5066282746310005024*SIGMA/(HI-LO);
constexpr U GRAPHS=656250000;
constexpr U LIMIT=300000;
enum { MASS, LOCAL, DIRECT, TRANSIT };
enum { CELLS, COUNT, BLOCKS, DOTS, CONTACTS, ALIASES, TRIES, RECALC, GAUSS,
       OUTSIDE, REJECT, SAMPS, LOST, PRUNED, BOUNDS, NCOUNTERS };
static_assert(sizeof(double)==8 && std::numeric_limits<double>::is_iec559);

inline double uniform(Rng& r){
    return double(r()>>11)*0x1.0p-53;
}
inline double lower_width(double h){
    return std::min(1.,CONST/std::sqrt(std::max(1.,h)));
}
inline double estimate(double h,double y){
    return std::min(HI,std::max(LO,std::abs(y)/std::max(h,1.)));
}
inline double energy(double q,double h,double y){
    double g=estimate(h,y);
    return q+g*(g*h-2*std::abs(y));
}
inline double cover(double r){
    // A tiny downward shift guards the floor near exact powers of two.
    int power=int(std::min(1000.,std::max(0.,r*(1./(LN2*VAR2))-1e-7)));
    U bits=U(1023-power)<<52;
    double value;
    std::memcpy(&value,&bits,sizeof(value));
    return value;
}
struct Graph {
    int kind=0;
    std::array<int,8> c{};
    std::array<int,8> p{};
    double theta=0.;
};
struct Profile {
    double h=0.,y=0.;
};
struct Word {
    int n;
    int i[14],v[14],d[14];
    void set(const Byte* t,int lim){
        n=t[0];
        if(n<1 || n>lim)throw std::runtime_error("length");
        for(int k=0;k<n;k++){
            if(t[k+1]>=144)throw std::runtime_error("token");
            i[k]=t[k+1]/18;
            v[k]=t[k+1]%18/2;
            d[k]=t[k+1]&1;
        }
    }
    int edge(bool lag,int u,int v1,int a,int b) const {
        int s=0,t=0,f=0,total=0;
        for(int k=0;k<n;k++){
            s=std::max(0,s-d[k])+(i[k]==u ? v[k] : 0);
            int spill=std::max(0,s-a);
            s-=spill;
            t=std::max(0,t-d[k])+(i[k]==v1 ? v[k] : 0)+(lag ? f : spill);
            f=spill;
            int run=std::max(0,t-b);
            t-=run;
            total+=run;
        }
        return total;
    }
    int cheap(int law) const {
        int total=0,storage[8]{};
        for(int k=0;k<n;k++){
            if(law==MASS){total+=v[k];continue;}
            for(int j=0;j<8;j++)storage[j]=std::max(0,storage[j]-d[k]);
            auto& x=storage[i[k]];
            x+=v[k];
            total+=std::max(0,x-4);
            x=std::min(x,4);
        }
        return total;
    }
};
struct Edge {
    int code,n=0;
    int patterns[25][MAXN]{};
    int alternatives[25][25]{};
    alignas(64) double h[25]{},y[25]{},mult[25]{};
    void make(int id,int law,int len,const Word* words,const double* ys){
        code=id;
        for(int a=2;a<=6;a++)for(int b=2;b<=6;b++){
            int value[MAXN]{};
            for(int i=0;i<len;i++)value[i]=words[i].edge(law==TRANSIT,id/8,id%8,a,b);
            int j=0;
            while(j<n && std::memcmp(patterns[j],value,len*sizeof(int)))++j;
            if(j==n){
                std::copy_n(value,len,patterns[j]);
                for(int i=0;i<len;i++){
                    h[j]+=value[i]*value[i];
                    y[j]+=ys[i]*value[i];
                }
                ++n;
            }
            alternatives[j][int(mult[j]++)]=a*8+b;
        }
    }
    void bind(Graph& model,int t,int j,Rng* rng)const{
        int k=rng ? int(uniform(*rng)*mult[j]) : 0;
        int r=alternatives[j][k];
        int u=code/8,v=code%8;
        model.c[u]=r/8;
        model.c[v]=r%8;
        model.p[t*2]=u;
        model.p[t*2+1]=v;
    }
};
struct Joint{
    int law;
    int edge[4];
};
struct Block {
    int j;
    int a,b;
    double crude;
    long double cdf;
};
struct Matrix {
    std::array<Edge,64> data;
    std::vector<double> twice;
    Matrix():twice(EC*EC){}
    double entry(int a,int b) const {return twice[EC*a+b];}
    void cross(int n,U* bill){
        for(const Edge& e:data)for(const Edge& f:data){
            if(!e.n||!f.n||e.code>f.code)continue;
            int u=e.code/8,v=e.code%8,r=f.code/8,s=f.code%8;
            if(u==r||u==s||v==r||v==s)continue;
            for(int i=0;i<e.n;i++)for(int j=0;j<f.n;j++){
                int z=0;
                for(int k=0;k<n;k++)z+=e.patterns[i][k]*f.patterns[j][k];
                int a=25*e.code+i,b=25*f.code+j;
                twice[a*EC+b]=twice[b*EC+a]=2*z;
                ++bill[DOTS];
            }
        }
    }
};
struct Cell {
    Profile p;
    int k,l;
    double weight;
};

struct Engine {
    int n;
    double q=0.;
    const Word* words;
    const double* ys;
    U* work;
    std::array<Matrix,2> modes;
    std::vector<Joint> covers;
    std::vector<Block> blocks;
    std::array<Block,4> best{};
    std::array<double,4> score;
    std::array<Profile,2> base{};
    long double mass=0.;
    std::normal_distribution<double> normal;
    Engine(int len,const Word* w,const double* y,U* bill):n(len),words(w),ys(y),work(bill){
        score.fill(std::numeric_limits<double>::infinity());
        blocks.reserve(2*MATCH*625+2);
        for(int i=0;i<n;i++)q+=ys[i]*ys[i];
    }
    void pairings(Joint shape,int t,int pool){
        if(t==4){
            const auto& v=modes[shape.law-2].data;
            std::sort(shape.edge,shape.edge+4,[&](int a,int b){
                return v[a].n<v[b].n || (v[a].n==v[b].n && a<b);
            });
            covers.push_back(shape);
            return;
        }
        int i=__builtin_ctz(pool);
        pool^=1<<i;
        for(int j=i+1;j<8;j++)if(pool&(1<<j)){
            for(int k=0;k<2;k++){
                shape.edge[t]=k?8*i+j:8*j+i;
                pairings(shape,t+1,pool^(1<<j));
            }
        }
    }
    void add(Block key,int law,double opt,double w){
        if(opt<score[law]){
            best[law]=key;
            score[law]=opt;
        }
        long double old=mass;
        mass+=w;
        if(mass==old)++work[LOST];
        key.cdf=mass;
        blocks.push_back(key);
        ++work[BLOCKS];
    }
    struct Bound {
        const Matrix& mat;
        const Edge *a,*b,*g,*w;
        double left[25],right[25];
        Bound(const Matrix& m,const Joint& shape):mat(m){
            a=&mat.data[shape.edge[0]];
            b=&mat.data[shape.edge[1]];
            g=&mat.data[shape.edge[2]];
            w=&mat.data[shape.edge[3]];
            // The vector of column means plus row-wise minimum remainders
            // is a separable lower bound for the interaction cross-term.
            for(int l=0;l<w->n;l++){
                double cost=0.;
                for(int k=0;k<g->n;k++)cost+=mat.entry(25*g->code+k,25*w->code+l);
                right[l]=cost/g->n;
            }
            for(int k=0;k<g->n;k++){
                double cost=1e12;
                for(int l=0;l<w->n;l++)
                    cost=std::min(cost,mat.entry(25*g->code+k,25*w->code+l)-right[l]);
                left[k]=cost+g->h[k];
            }
            for(int l=0;l<w->n;l++)right[l]+=w->h[l];
        }
        inline double segment(double a0,double a1,double v0,double v1)const{
            // Piecewise secant of a concave minimum of affine functions.
            double h=(v1-v0)/(a1-a0);
            double y=(h*a0-v0)/2;
            if(h<=0.)return std::min(v0*a0,v1*a1);
            double t=std::max(a0,std::min(a1,y/h));
            return t*(h*t-2*y);
        }
        inline void contribution(int x,int z,const Edge& e,const double* p,double& s0,double& s1,double& s2)const{
            double d0=1e12,d1=1e12,d2=1e12;
            const double *l=mat.twice.data()+x*EC+e.code*25;
            const double *r=mat.twice.data()+z*EC+e.code*25;
            const double *v=e.y;
            const int n=e.n;
            #pragma omp simd reduction(min:d0,d1,d2)
            for(int k=0;k<n;k++){
                double h=p[k]+l[k]+r[k], t=2*std::abs(v[k]);
                d0=std::min(d0,LO*h-t);
                d1=std::min(d1,h-t);
                d2=std::min(d2,HI*h-t);
            }
            s0+=d0;s1+=d1;s2+=d2;
        }
        inline double lower(int i,int j,double q)const{
            int x=a->code*25+i,z=b->code*25+j;
            double h=a->h[i]+b->h[j]+mat.entry(x,z);
            double t=2*std::abs(a->y[i]+b->y[j]);
            double s0=LO*h-t,s1=h-t,s2=HI*h-t;
            contribution(x,z,*g,left,s0,s1,s2);
            contribution(x,z,*w,right,s0,s1,s2);
            return q+std::min(segment(LO,1,s0,s1),segment(1,HI,s1,s2))-1e-6;
        }
    };
    template<bool collect> double slab(int j,int i,int b,Cell* out,double& opt,double& bound){
        const Joint& joint=covers[j];
        const Matrix& mat=modes[joint.law-2];
        int a0=joint.edge[0],a1=joint.edge[1],a2=joint.edge[2],a3=joint.edge[3];
        const Edge &e=mat.data[a0],&f=mat.data[a1],&g=mat.data[a2],&v=mat.data[a3];
        int ai=25*a0+i,bi=25*a1+b;
        double h=e.h[i]+f.h[b]+mat.entry(ai,bi), y=e.y[i]+f.y[b];
        alignas(64) double tail[25];
        double hmin=1e10;
        for(int l=0;l<v.n;l++){
            tail[l]=v.h[l]+mat.entry(ai,a3*25+l)+mat.entry(bi,a3*25+l);
            hmin=std::min(hmin,tail[l]);
        }
        double ws=0.,hfloor=1e10;
        opt=std::numeric_limits<double>::infinity();
        const int nl=v.n,nk=g.n;
        const double* mult=v.mult;
        const double* vy=v.y;
        const double total=q;
        for(int k=0;k<nk;k++){
            int ci=25*a2+k;
            double hk=h+g.h[k]+mat.entry(ai,ci)+mat.entry(bi,ci),yk=y+g.y[k];
            hfloor=std::min(hfloor,hk+hmin);
            const double* cross=mat.twice.data()+ci*EC+a3*25;
            double cum=0.,low=std::numeric_limits<double>::infinity();
            if constexpr(collect){
                for(int l=0;l<nl;l++){
                    double hv=hk+tail[l]+cross[l],yv=yk+vy[l];
                    double r=energy(total,hv,yv);
                    double z=cover(r)*mult[l];
                    low=std::min(low,r);
                    cum+=z;
                    out[k*nl+l]=Cell{{hv,yv},k,l,z*g.mult[k]};
                }
            }else{
                #pragma omp simd reduction(+:cum) reduction(min:low)
                for(int l=0;l<nl;l++){
                    double hv=hk+tail[l]+cross[l],yv=yk+vy[l];
                    double r=energy(total,hv,yv);
                    cum+=cover(r)*mult[l];
                    low=std::min(low,r);
                }
            }
            ws+=cum*g.mult[k];
            opt=std::min(opt,low);
        }
        bound=lower_width(hfloor);
        return ws*bound*e.mult[i]*f.mult[b];
    }
    void scan(){
        for(int law=0;law<2;law++){
            auto& x=base[law];
            for(int i=0;i<n;i++){
                double m=words[i].cheap(law);
                x.h+=m*m;
                x.y+=m*ys[i];
            }
            double r=energy(q,x.h,x.y);
            add(Block{law-2,0,0,0,0},law,r,cover(r)*lower_width(x.h)*double(GRAPHS)*(2-law));
        }
        for(int law=2;law<4;law++){
            Matrix& mat=modes[law-2];
            for(int u=0;u<8;u++)for(int v=0;v<8;v++)if(u!=v){
                int id=8*u+v;
                mat.data[id].make(id,law,n,words,ys);
                work[CONTACTS]+=25*n;
                work[ALIASES]+=25-mat.data[id].n;
            }
            mat.cross(n,work);
            const int start=covers.size();
            pairings(Joint{law,{0,0,0,0}},0,255);
            if(covers.size()!=size_t(start+MATCH))throw std::runtime_error("match count");
            for(int j=start;j<start+MATCH;j++){
                const auto& gs=covers[j];
                const auto& a=mat.data;
                const int na=a[gs.edge[0]].n,nb=a[gs.edge[1]].n;
                work[CELLS]+=U(na)*nb*a[gs.edge[2]].n*a[gs.edge[3]].n;
                work[COUNT]+=390625;
                const U atoms=U(a[gs.edge[2]].n)*a[gs.edge[3]].n;
                Bound bound(mat,gs);
                for(int i=0;i<na;i++)for(int b=0;b<nb;b++){
                    double lb=bound.lower(i,b,q);
                    ++work[BOUNDS];
                    if(lb>score[law] && lb>*std::min_element(score.begin(),score.end())+84.){
                        double w=cover(lb);
                        add(Block{j,i,b,w,0},law,lb,w*625.*a[gs.edge[0]].mult[i]*a[gs.edge[1]].mult[b]);
                        work[PRUNED]+=atoms;
                        continue;
                    }
                    double low,scale;
                    double w=slab<false>(j,i,b,nullptr,low,scale);
                    add(Block{j,i,b,0,0},law,low,w);
                }
            }
        }
    }
    Profile choose(Block block,Graph& model,double& wide,Rng* rng){
        if(block.j<0){
            model.kind=block.j+2;
            const auto& z=base[model.kind];
            wide=lower_width(z.h);
            return z;
        }
        Cell list[625];
        double opt;
        slab<true>(block.j,block.a,block.b,list,opt,wide);
        const Joint& j=covers[block.j];
        model.kind=j.law;
        const auto& modeset=modes[j.law-2].data;
        int ncell=modeset[j.edge[2]].n*modeset[j.edge[3]].n;
        work[RECALC]+=ncell;
        int pos=0;
        if(block.crude>0.){
            if(!rng)throw std::runtime_error("pruned optimum");
            wide=1.;
            for(int k=0;k<ncell;k++)list[k].weight=
                modeset[j.edge[2]].mult[list[k].k]*modeset[j.edge[3]].mult[list[k].l];
        }
        if(rng){
            double sum=0.;
            for(int k=0;k<ncell;k++)sum+=list[k].weight;
            double u=uniform(*rng)*sum;
            while(pos+1<ncell && u>=list[pos].weight)u-=list[pos++].weight;
        }else{
            for(;pos+1<ncell;pos++)
                if(energy(q,list[pos].p.h,list[pos].p.y)<=opt)break;
        }
        const auto& item=list[pos];
        int values[]={block.a,block.b,item.k,item.l};
        for(int t=0;t<4;t++)modeset[j.edge[t]].bind(model,t,values[t],rng);
        return item.p;
    }
    Graph optimum(int kind){
        Graph m;
        double wide;
        Profile p=choose(best[kind],m,wide,nullptr);
        m.theta=std::copysign(estimate(p.h,p.y),p.y);
        if(std::abs(energy(q,p.h,p.y)-score[kind])>1e-6)throw std::runtime_error("profile");
        return m;
    }
    Graph sample(Rng& rng){
        while(work[TRIES]<LIMIT){
            ++work[TRIES];
            const long double u=uniform(rng)*mass;
            auto it=std::upper_bound(blocks.begin(),blocks.end(),u,[](long double s,const Block& b){
                return s<b.cdf;
            });
            if(it==blocks.end())throw std::runtime_error("cdf");
            Graph g;
            double width0;
            const auto p=choose(*it,g,width0,&rng);
            const double amp=lower_width(p.h);
            if(width0*uniform(rng)>amp){++work[REJECT];continue;}
            int sign=uniform(rng)<.5 ? 1:-1;
            double y=p.y*sign;
            double radius=std::min(HI,std::max(LO,y/std::max(p.h,1.)));
            double exponent=0.,gain;
            if(amp==1.)gain=LO+uniform(rng)*(HI-LO);
            else{
                ++work[GAUSS];
                double z=normal(rng);
                gain=radius+SIGMA*z/std::sqrt(p.h);
                exponent=.5*z*z;
            }
            if(gain<LO||gain>HI){++work[OUTSIDE];continue;}
            const double residual=q+gain*(gain*p.h-2*y);
            double a=std::exp(exponent-residual/VAR2);
            double b=it->crude>0. ? it->crude : cover(energy(q,p.h,p.y));
            if(a>b*(1.+1e-8))throw std::runtime_error("envelope");
            if(uniform(rng)*b<a){
                g.theta=gain*sign;
                ++work[SAMPS];
                return g;
            }
            ++work[REJECT];
        }
        throw std::runtime_error("sampling cap");
    }
};
void save(const Graph& model,double* p){
    p[0]=model.kind;
    p[1]=model.theta;
    for(int i=0;i<8;i++){
        p[2+i]=model.c[i];
        p[10+i]=model.p[i];
    }
}
}

extern "C" int runoff_draw(int n,const Byte* words,const double* replies,int count,double* out,double* best,U* bill){
    if(n<2||n>MAXN||count<0||count>16384)return -1;
    try{
        for(int j=0;j<NCOUNTERS;j++)bill[j]=0;
        Word tests[MAXN];
        for(int i=0;i<n;i++){
            tests[i].set(words+7*i,6);
            if(!std::isfinite(replies[i]))return -1;
        }
        auto engine=std::make_unique<Engine>(n,tests,replies,bill);
        engine->scan();
        for(int k=0;k<4;k++){
            save(engine->optimum(k),out+18*k);
            best[k]=engine->score[k];
        }
        Rng rng(728153044ULL);
        for(int j=0;j<count;j++)save(engine->sample(rng),out+18*(j+4));
    }catch(...){
        return bill[TRIES]>=LIMIT?-2:-3;
    }
    return 0;
}

extern "C" int runoff_table(int n,const Byte* words,Byte* out){
    if(n<1||n>4096)return -1;
    try{
        std::vector<Word> all(n);
        for(int j=0;j<n;j++){
            all[j].set(words+15*j,14);
            out[j]=0;
            out[n+j]=Byte(all[j].cheap(MASS));
            out[2*n+j]=Byte(all[j].cheap(LOCAL));
        }
        for(int d=0;d<2;d++)for(int u=0;u<8;u++)for(int v=0;v<8;v++)if(u!=v){
            for(int a=0;a<5;a++)for(int b=0;b<5;b++){
                int id=3+d*1600+(8*u+v)*25+a*5+b;
                for(int j=0;j<n;j++)out[id*n+j]=Byte(all[j].edge(d!=0,u,v,a+2,b+2));
            }
        }
    }catch(...){return -1;}
    return 0;
}
