// Under unary or low-width binary orders, the latent variable of a command
// is its complete column of six ternary responses. All 729 columns start live.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <numeric>
#include <random>
#include <stdexcept>

namespace {
using U=std::uint64_t;
using B=std::uint8_t;
using G=std::mt19937;
using Set=std::vector<int>;
constexpr int W=729;
struct Table {
    int d[W][6]{};
    U read[13]{};
    Table(){
        for(int a=0;a<729;a++){
            int q=a;
            for(auto &v:d[a]) {v=q%3-1;q/=3;}
        }
        for(int k=0;k<13;k++) for(int r=0;r<4;r++) read[(k+r)%13]+=U(1)<<(3*k);
    }
};
struct State {
    int m=0;
    int col[8]={364,364,364,364,364,364,364,364};
};
struct Probe {
    B x[5]{};
    int a=0,b=0,p=0,y=0;
    int na=0,nb=0;
    void setup(const B* w,int site,int obs) {
        p=site;y=obs;
        std::copy_n(w,5,x);
        for(int v:x) if(v) {
            if(!a) a=v;
            if(v==a) na++;
            else {
                if(b && b!=v) throw std::domain_error("three commands");
                b=v;nb++;
            }
        }
    }
};
template<int Mode> inline U simulate(const Table& t,const State& v,const B* x,int n) {
    int loc[6]={0,2,4,6,8,10},proposed[6];
    int held=0;
    for(int j=0;j<n;j++) {
        if(Mode!=2 && !x[j]) continue;
        const int *d=t.d[v.col[x[j]]];
        unsigned occupied=0,shared=0;
        for(int k=0;k<6;k++) {
            int a=loc[k]+((Mode==2 && ((held>>k)&1)) ? 0 : d[k]);
            int q=(a+13)%13;
            proposed[k]=q;
            unsigned m=1u<<q;
            shared|=occupied&m;occupied|=m;
        }
        int freeze=0;
        for(int k=0;k<6;k++) {
            int p=proposed[k];
            int collide=(shared>>p)&1;
            if(Mode!=1 || !collide) loc[k]=p;
            if(Mode==2) freeze|=collide<<k;
        }
        if(Mode==2) held=freeze&~held;
    }
    U q=0;
    for(int j:loc) q+=t.read[j];
    return q;
}
inline U read(const Table& t,const State& v,const Probe& z) {
    if(v.m==1) return simulate<1>(t,v,z.x,5);
    if(v.m==2) return simulate<2>(t,v,z.x,5);
    const int *a=t.d[v.col[z.a]],*b=t.d[v.col[z.b]];
    U ans=0;
    for(int j=0;j<6;j++) ans+=t.read[(2*j+13+z.na*a[j]+z.nb*b[j])%13];
    return ans;
}
int bin(U q,int p){return int((q>>(3*p))&7);}
int code(int a,int b){return 8*std::min(a,b)+std::max(a,b);}
int pop(int mask){return __builtin_popcount(unsigned(mask));}
struct Bill{
    U unary=0,binary=0,products=0,ratings=0,probes=0,menu=0,filtered=0,draws=0,visits=0;
    U attempts=0,accepted=0,caps=0,evals=0,decisions=0,table=0,peak=0;
    void export_to(U* out)const{
        U z[]={unary,binary,products,ratings,probes,menu,filtered,draws,visits,attempts,
               accepted,caps,evals,decisions,table,peak};
        std::copy_n(z,16,out);
    }
};
struct Plan {
    int order[7]{},left[8]{},right[8]{};
    U size=0;
    bool ok=true;
    Plan(const std::array<int,8>& structure,const std::array<int,8>& d) {
        auto edge=structure;
        int remaining=254;
        for(int j=0;j<7;j++) {
            int pick=0;
            U best=~U(0);
            for(int k=1;k<=7;k++) if(remaining&(1<<k)) {
                if(pop(edge[k])>2) continue;
                U cost=d[k];
                for(int r=1;r<=7;r++) if(edge[k]&(1<<r)) cost*=d[r];
                if(cost<best) {best=cost;pick=k;}
            }
            if(!pick) {ok=false;return;}
            size+=best;
            int nei=edge[pick];
            if(nei) {
                int a=__builtin_ctz(unsigned(nei));
                left[pick]=a;
                edge[a]&=~(1<<pick);
                nei&=nei-1;
                if(nei) {
                    int b=__builtin_ctz(unsigned(nei));
                    right[pick]=b;
                    edge[b]&=~(1<<pick);
                    edge[a]|=1<<b;edge[b]|=1<<a;
                }
            }
            order[j]=pick;
            remaining^=1<<pick;
        }
    }
};
struct Law {
    const Table& t;
    int law;
    Set dom[8];
    std::array<int,8> d{},edges{};
    std::vector<double> pair[64],weight[8];
    std::vector<State> particles;
    std::vector<double> cumulative;
    int order[7]{},left[8]{},right[8]{};
    double mass=1;

    bool exact=true;
    Bill &bill;
    Law(const Table& tab,int m,Bill& cost):t(tab),law(m),bill(cost) {}
    void alloc(int a,int b){
        auto &v=pair[code(a,b)];
        if(v.empty()) {
            v.assign(d[a]*d[b],1.);
            bill.table+=v.size();
        }
    }
    int ix(int a,int i,int b,int j)const{
        return a<b ? i*d[b]+j : j*d[a]+i;
    }
    double get(int a,int i,int b,int j)const{
        return pair[code(a,b)][ix(a,i,b,j)];
    }
    // When a pair factor is broad, broadcast one response column across
    // all allowed columns of its partner. No inter-lane dependence.
    template<int Mode> bool fill(const Probe& q,int a,int b,std::vector<double>& link) {
        const int n=d[b];
        B loc[6][W],prop[6][W],hold[6][W],shift[6][W];
        bool any=false;
        for(int k=0;k<6;k++) for(int j=0;j<n;j++) shift[k][j]=B(t.d[dom[b][j]][k]);
        for(int i=0;i<d[a];i++) {
            auto *data=link.data()+n*i;
            if(std::none_of(data,data+n,[](double x){return x!=0.;})) continue;
            bill.binary+=n;
            for(int k=0;k<6;k++) {
                std::fill_n(loc[k],n,B(2*k));
                std::fill_n(hold[k],n,B(0));
            }
            for(int v:q.x) {
                if(!v && Mode!=2) continue;
                for(int k=0;k<6;k++) {
                    const B du=v?B(t.d[dom[a][i]][k]):B(0);
                    for(int j=0;j<n;j++) {
                        B delta=v==b?shift[k][j]:du;
                        B r=loc[k][j]+((Mode==2 && hold[k][j])?0:delta);
                        prop[k][j]=r==255?12:(r==13?0:r);
                    }
                }
                for(int k=0;k<6;k++) {
                    const B *a1=prop[(k+1)%6],*a2=prop[(k+2)%6],*a3=prop[(k+3)%6];
                    const B *a4=prop[(k+4)%6],*a5=prop[(k+5)%6];
                    for(int j=0;j<n;j++) {
                        const B r=prop[k][j];
                        const B z=(r==a1[j])|(r==a2[j])|(r==a3[j])|(r==a4[j])|(r==a5[j]);
                        if(Mode==2) hold[k][j]=z&(1-hold[k][j]);
                        loc[k][j]=(Mode==1 && z)?loc[k][j]:r;
                    }
                }
            }
            const unsigned mask=(15<<q.p)|((15<<q.p)>>13);
            for(int j=0;j<n;j++) {
                int s=0;
                for(int k=0;k<6;k++) s+=(mask>>loc[k][j])&1;
                if(s!=q.y) data[j]=0;
                else if(data[j]) any=true;
            }
        }
        return any;
    }
    void build(const std::vector<Probe>& paid,G &rng) {
        State v;v.m=law;
        for(int k=1;k<=7;k++) {
            std::vector<const Probe*> us;
            for(const auto& p:paid) if(p.a==k && p.b==0) us.push_back(&p);
            for(int i=0;i<W;i++){
                v.col[k]=i;
                bool ok=true;
                for(const auto *p:us){
                    bill.unary++;
                    if(bin(read(t,v,*p),p->p)!=p->y) {ok=false;break;}
                }
                if(ok) dom[k].push_back(i);
            }
            d[k]=int(dom[k].size());weight[k].assign(d[k],1.);
            if(!d[k]) {mass=0;return;}
        }
        for(const auto& q:paid) if(q.b) {
            int a=std::min(q.a,q.b),b=std::max(q.a,q.b);
            alloc(a,b);
            edges[a]|=1<<b;edges[b]|=1<<a;
            auto &link=pair[code(a,b)];
            if(d[b]>=160) {
                bool supported=law==0?fill<0>(q,a,b,link):law==1?fill<1>(q,a,b,link):fill<2>(q,a,b,link);
                if(!supported) {mass=0;return;}
                continue;
            }
            bool ok=false;
            for(int i=0;i<d[a];i++) {
                v.col[a]=dom[a][i];
                for(int j=0;j<d[b];j++){
                    int offset=ix(a,i,b,j);
                    if(!link[offset]) continue;
                    v.col[b]=dom[b][j];bill.binary++;
                    if(bin(read(t,v,q),q.p)!=q.y) link[offset]=0;
                    else ok=true;
                }
            }
            if(!ok) {mass=0;return;}
        }
        Plan plan(edges,d);
        if(!plan.ok || plan.size>16000000) { approximate(rng);return; }
        bill.products+=plan.size;
        for(int j=0;j<7;j++) {
            int k=order[j]=plan.order[j];
            int a=left[k]=plan.left[k],b=right[k]=plan.right[k];
            if(!a) {
                mass*=std::accumulate(weight[k].begin(),weight[k].end(),0.);
            } else if(!b) {
                for(int u=0;u<d[a];u++) {
                    double z=0;
                    for(int f=0;f<d[k];f++) z+=weight[k][f]*get(k,f,a,u);
                    weight[a][u]*=z;
                }
            } else {
                alloc(a,b);
                auto &out=pair[code(a,b)];
                for(int u=0;u<d[a];u++) for(int w=0;w<d[b];w++) {
                    double z=0;
                    for(int f=0;f<d[k];f++) z+=weight[k][f]*get(k,f,a,u)*get(k,f,b,w);
                    out[ix(a,u,b,w)]*=z;
                }
            }
        }
    }
    void approximate(G &rng);
    State draw(G& rng)const{
        State v;v.m=law;
        ++bill.draws;
        if(!exact) {
            double u=std::generate_canonical<double,32>(rng)*cumulative.back();
            size_t i=std::upper_bound(cumulative.begin(),cumulative.end(),u)-cumulative.begin();
            return particles[std::min(i,particles.size()-1)];
        }
        int label[8]{};
        double cdf[W]{};
        for(int j=6;j>=0;j--) {
            int k=order[j],a=left[k],b=right[k];
            double z=0;
            for(int l=0;l<d[k];l++) {
                double w=weight[k][l];
                if(a) w*=get(k,l,a,label[a]);
                if(b) w*=get(k,l,b,label[b]);
                z+=w;cdf[l]=z;
            }
            bill.visits+=d[k];
            double u=std::generate_canonical<double,32>(rng)*z;
            int f=std::upper_bound(cdf,cdf+d[k],u)-cdf;
            if(f>=d[k]) throw std::runtime_error("backward draw");
            label[k]=f;v.col[k]=dom[k][f];
        }
        return v;
    }
};

// Arbitrary paired tapes can create high induced width. Construct bitsets,
// sample sequential completions with reciprocal proposal weights, and
// enumerate scarce feasible solutions up to an explicit node budget.
struct Dense {
    Law& q;
    G& rng;
    std::vector<U> compat[8][8];
    U options[8][8][12]{};
    int sizes[8][8]{},values[8]{},blocks[8]{};
    U visited=0;
    bool finished=true;
    Dense(Law &law,G &g):q(law),rng(g){
        for(int i=1;i<=7;i++) {
            sizes[0][i]=q.d[i];
            blocks[i]=(q.d[i]+63)/64;
            for(int x=0;x<q.d[i];x++) options[0][i][x/64]|=U(1)<<(x%64);
        }
        for(int a=1;a<=7;a++)for(int b=1;b<a;b++) if(q.edges[a]&(1<<b)) {
            auto &u=compat[a][b],&v=compat[b][a];
            u.resize(q.d[a]*blocks[b]);v.resize(q.d[b]*blocks[a]);
            for(int i=0;i<q.d[a];i++) for(int j=0;j<q.d[b];j++) if(q.get(a,i,b,j)>0) {
                u[i*blocks[b]+j/64]|=U(1)<<(j%64);
                v[j*blocks[a]+i/64]|=U(1)<<(i%64);
            }
        }
    }
    int pivot(int depth,int remaining)const {
        int v=-1;
        double best=1.e10;
        for(int a=1;a<=7;a++) if(remaining&(1<<a)) {
            double branch=sizes[depth][a]/(1.+.3*pop(q.edges[a]&remaining));
            if(branch<best) {v=a;best=branch;}
        }
        return v;
    }
    bool add(int d,int rest,int a,int which){
        values[a]=which;
        for(int b=1;b<=7;b++) if(rest&(1<<b)) {
            const auto *x=options[d][b];
            auto *out=options[d+1][b];
            if(q.edges[a]&(1<<b)) {
                const auto *v=compat[a][b].data()+which*blocks[b];
                int count=0;
                for(int j=0;j<blocks[b];j++) {
                    out[j]=x[j]&v[j];
                    count+=__builtin_popcountll(out[j]);
                }
                if(!count) return false;
                sizes[d+1][b]=count;
            } else {
                sizes[d+1][b]=sizes[d][b];
                std::copy_n(x,blocks[b],out);
            }
        }
        return true;
    }
    int select(int d,int a) {
        int k=rng()%sizes[d][a];
        for(int j=0;j<blocks[a];j++){
            U z=options[d][a][j];
            int size=__builtin_popcountll(z);
            if(size<=k) {k-=size;continue;}
            while(k-->0) z&=z-1;
            return j*64+__builtin_ctzll(z);
        }
        throw std::runtime_error("empty draw");
    }
    void store(double w){
        State v;v.m=q.law;
        for(int a=1;a<=7;a++) v.col[a]=q.dom[a][values[a]];
        q.particles.push_back(v);q.mass+=w;q.cumulative.push_back(q.mass);
    }
    void traverse(int depth,int remaining) {
        if(!remaining) {store(1.);return;}
        int a=pivot(depth,remaining);
        int left=remaining^(1<<a);
        for(int j=0;j<blocks[a];j++) {
            U z=options[depth][a][j];
            while(z) {
                int i=64*j+__builtin_ctzll(z); z&=z-1;
                if(++visited>750000 || q.particles.size()>=16384) {finished=false;return;}
                if(add(depth,left,a,i)) traverse(depth+1,left);
                if(!finished) return;
            }
        }
    }
    void infer() {
        constexpr int tries=8192;
        for(int z=0;z<tries;z++) {
            int r=254;double weight=1.;
            for(int depth=0;depth<7;depth++) {
                int a=pivot(depth,r);
                r^=1<<a;
                weight*=sizes[depth][a];
                if(!add(depth,r,a,select(depth,a))) break;
                if(!r) store(weight);
            }
        }
        q.bill.attempts+=tries;q.bill.accepted+=q.particles.size();
        q.mass/=tries;
        if(q.particles.size()>=128) return;
        auto candidates=q.particles;
        auto weights=q.cumulative;
        double estimate=q.mass;
        q.mass=0;q.particles.clear();q.cumulative.clear();
        traverse(0,254);
        q.bill.visits+=visited;
        if(finished) return;
        q.bill.caps++;
        if(!candidates.empty()) {
            q.mass=estimate;
            q.particles.swap(candidates);
            q.cumulative.swap(weights);
        }
    }
};
void Law::approximate(G& rng){
    exact=false;mass=0;
    Dense job(*this,rng);
    job.infer();
}
struct Study {
    Table table;
    Bill bill;
    Law law[3];
    std::vector<Probe> paid;
    G rng;
    int unchanged=0;
    double total=0;
    Study(int n,const B* x,const B* y):law{{table,0,bill},{table,1,bill},{table,2,bill}},rng(34847263u+n) {
        for(int i=0;i<n;i++){
            Probe p;p.setup(x+6*i,x[6*i+5],y[i]);
            if(p.a) paid.push_back(p);
            else {
                State v;unchanged++;
                if(bin(read(table,v,p),p.p)!=p.y) throw std::runtime_error("zero");
            }
        }
        for(auto &r:law) {r.build(paid,rng);total+=r.mass;}
    }
    State draw() {
        if(total<=0) throw std::runtime_error("empty");
        double u=std::generate_canonical<double,32>(rng)*total;
        for(auto &r:law) {
            if(u<r.mass) return r.draw(rng);
            u-=r.mass;
        }
        throw std::runtime_error("numerics");
    }
    void ask(B* answer,U* summary) {
        std::vector<State> sample;
        constexpr int S=384;
        double contribution[S+1]{};
        for(int i=1;i<=S;i++) contribution[i]=-(double(i)/S)*std::log2(double(i)/S);
        for(int i=0;i<S;i++) sample.push_back(draw());
        double best=-1;
        auto consider=[&](const B *x) {
            Probe p;p.setup(x,0,0);
            int hist[13][7]{};
            for(auto &z:sample){
                U q=read(table,z,p);
                for(int j=0;j<13;j++,q>>=3) hist[j][q&7]++;
            }
            bill.menu+=13;bill.probes++;bill.ratings+=S;
            for(int j=0;j<13;j++) {
                double val=0;
                for(auto c:hist[j]) val+=contribution[c];
                bool used=false;
                for(const auto &r:paid) {
                    if(r.p==j && !std::memcmp(p.x,r.x,5)) {used=true;break;}
                }
                if(used) {bill.filtered++;continue;}
                if(val>best+1.e-12) {
                    std::copy_n(x,5,answer);answer[5]=j;
                    std::copy_n(hist[j],7,summary);
                    best=val;
                }
            }
        };
        int repeats[8]{};
        for(auto &q:paid) if(!q.b) repeats[q.a]++;
        bool start=paid.size()<14;
        for(int a=1;a<=7;a++) if(!start || repeats[a]<2) {
            for(int pattern=1;pattern<32;pattern+=2){
                B x[5]{};
                for(int j=0;j<5;j++) if(pattern>>j&1) x[j]=a;
                consider(x);
            }
        }
        if(!start) for(int a=1;a<=7;a++) for(int b=1;b<a;b++){
            bool allowed=true;
            for(auto &r:law) if(r.mass) {
                auto graph=r.edges;
                graph[a]|=1<<b;graph[b]|=1<<a;
                Plan next(graph,r.d);
                if(!next.ok || next.size>3500000) allowed=false;
            }
            if(!allowed) continue;
            for(int j=0;j<24;j++) {
                B x[5]{};
                do {
                    bool l=false,w=false;
                    for(int i=0;i<5;i++){
                        int z=rng()%3; x[i]=z==1?a:z==2?b:0;
                        l|=z==1;w|=z==2;
                    }
                    if(l && w) break;
                }while(true);
                consider(x);
            }
        }
        if(best<0) throw std::runtime_error("empty menu");
    }
};
struct Goal {
    B token[11]{};
    int n=0,p=0;
    int count[7]{};
    int predict(const Table& t,const State& s)const{
        U outcome=s.m==0? simulate<0>(t,s,token,n):s.m==1?simulate<1>(t,s,token,n):simulate<2>(t,s,token,n);
        return bin(outcome,p);
    }
};
struct Pick {
    Study& s;
    G gen{47236571u};
    static constexpr int M=768, L=1024;
    Goal live[L];
    State medoid{},projected{};
    int score_m=0,score_p=0,offset=0;
    int mass_m=0,mass_p=0;
    int head(const State& v) {
        int how[7]={s.unchanged,0,0,0,0,0,0};
        for(auto &q:s.paid) {
            int u=bin(read(s.table,v,q),q.p);
            how[(q.y+7-u)%7]++;
        }
        int h=0;
        for(int i=1;i<7;i++) if(how[(i+7-offset)%7]>how[(h+7-offset)%7]) h=i;
        return (h-offset+7)%7;
    }
    int rate(const State& v,int start,int end) {
        if(head(v)) return -1;
        int total=0;
        for(int i=start;i<end;i++) {
            auto &g=live[i];
            total+=g.count[g.predict(s.table,v)];
        }
        s.bill.evals+=end-start;
        return total;
    }
    Pick(Study& q,int d):s(q),offset(d) {
        for(int i=0;i<L;i++) {
            Goal& v=live[i];
            v.n=i%2?8:11;v.p=gen()%13;
            for(int j=0;j<v.n;j++) v.token[j]=gen()%8;
        }
        std::vector<State> pool;
        std::vector<B> forecasts(L*M);
        for(int i=0;i<M;i++){
            State item=s.draw();
            pool.push_back(item);
            for(int j=0;j<L;j++) {
                auto& v=live[j];
                int t=v.predict(s.table,item);
                forecasts[L*i+j]=t;
                v.count[t]++;
            }
        }
        s.bill.evals+=L*M;
        for(int i=0;i<M;i++) {
            int z=0;
            for(int j=0;j<L;j++) z+=live[j].count[forecasts[i*L+j]];
            if(z>score_m) {medoid=pool[i];score_m=z;}
        }
        projected=medoid;score_p=score_m;
        if(score_m==L*M) return;
        // Conditional empirical projection on the same fresh distribution.
        // Keep a chosen graph only when its deterministic paid head is unchanged.
        constexpr int split=512;
        State best=medoid;
        int top=rate(best,0,split);
        for(int m=0;m<3;m++) {
            State idle;
            idle.m=m;
            int v=rate(idle,0,split);
            if(v>top) {top=v;best=idle;}
        }
        for(int pass=0;pass<3;pass++) {
            bool changed=false;
            for(int k=1;k<=7;k++){
                auto candidate=best;
                int original=candidate.col[k];
                for(int i=0;i<6;i++) {
                    int f=1;for(int j=0;j<i;j++) f*=3;
                    int z=original-(original/f%3)*f;
                    for(int a=0;a<3;a++){
                        candidate.col[k]=z+a*f;
                        int q=rate(candidate,0,split);s.bill.decisions++;
                        if(q>top){best=candidate;top=q;changed=true;}
                    }
                }
                for(int j=0;j<16;j++){
                    candidate.col[k]=pool[gen()%M].col[k];
                    int q=rate(candidate,0,split);s.bill.decisions++;
                    if(q>top){best=candidate;top=q;changed=true;}
                }
            }
            if(!changed) break;
        }
        mass_m=rate(medoid,split,L);
        mass_p=rate(best,split,L);
        if(mass_p>mass_m && top+mass_p>score_m){projected=best;score_p=top+mass_p;}
    }
};
}
extern "C" int suggest(int n,const B *x,const B *y,B *result,U *c,double *mass) {
    try {
        Study s(n,x,y);
        for(int i=0;i<3;i++) mass[i]=s.law[i].mass;
        s.ask(result,c+16);
        s.bill.export_to(c);
    } catch(...) {return 1;}
    return 0;
}

extern "C" int infer(int n,const B* x,const B* y,int offset,int* result,U* stats,double* mass) {
    try {
        Study s(n,x,y);
        for(int i=0;i<3;i++) {
            mass[i]=s.law[i].mass;
            stats[16+i]=s.law[i].exact;
        }
        if(s.total<=0) {s.bill.export_to(stats);return 2;}
        Pick picked(s,offset);
        int b=0;
        for(auto& a:{picked.medoid,picked.projected}){
            result[b++]=a.m;
            for(int k=1;k<=7;k++) for(int z:s.table.d[a.col[k]]) result[b++]=z;
        }
        stats[19]=picked.score_m; stats[20]=picked.score_p;
        stats[21]=picked.mass_m;stats[22]=picked.mass_p;
        s.bill.export_to(stats);
    }catch(...){return 1;}
    return 0;
}
