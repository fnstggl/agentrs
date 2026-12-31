// Conditional moves, recombination, replica exchange and predictive projection.
// All calls are CPU serial. No instance metadata or external state.
#include <array>
#include <algorithm>
#include <numeric>
#include <cstdint>
#include <cmath>
#include <vector>
#include <limits>
using namespace std;
namespace {
using U=uint64_t;
constexpr U unit=0x0101010101ULL, low=unit*15, high=unit*127;
constexpr int K=24,Levels=24;
constexpr double sigma2=.64;
struct RNG{
    U state=0x67298ea91a467835ULL;
    unsigned next(){
        state^=state<<13; state^=state>>7; state^=state<<17;
        return unsigned(state>>32);
    }
    int pick(int n){return int((U(next())*n)>>32);}
    int other(int n,int j){return (j+1+pick(n-1))%n;}
    double u(){return (next()+.5)/4294967296.;}
    bool pass(double benefit){return benefit>=0||u()<exp(benefit);}
};
struct Shape{
    unsigned char p[5],a[5];
    U cond,lit,two,three;
    void fill(){
        cond=lit=two=three=0;
        for(int j=0;j<5;j++){
            int r=8*j;
            cond|=U(1)<<(r+p[j]);
            lit|=U(2*a[j])<<r;
            if(a[j]<=2)two|=U(255)<<r;
            if(a[j]==1)three|=U(255)<<r;
        }
    }
    void randomize(RNG& g){
        for(int j=0;j<5;j++) {p[j]=j;a[j]=g.pick(3)+1;}
        for(int j=4;j;j--)swap(p[j],p[g.pick(j+1)]);
        fill();
    }
};
struct Graph{
    int m=0;
    Shape rows[8]{};
    int taps[5]{};
    void init(int law,RNG& rng){
        m=law;
        for(auto& q:rows)q.randomize(rng);
        for(int j=0;j<5;j++)taps[j]=rng.other(5,j);
    }
    void write(int *out)const{
        fill_n(out,86,0);out[0]=m;
        if(m==1){
            for(int j=0;j<5;j++)out[1+j]=rows[0].p[j];
        }
        if(m>1)for(int p=0;p<8;p++)for(int j=0;j<5;j++){
            out[1+10*p+j]=rows[p].p[j];
            out[6+10*p+j]=rows[p].a[j];
        }
        if(m==3)for(int j=0;j<5;j++)out[81+j]=taps[j];
    }
};
struct Cmd{
    int p;
    U x,mask;
    void set(int w){
        p=w>>10;
        x=unit*((w>>5)&31);
        mask=0;
        for(int j=0;j<5;j++)if(w>>j&1)mask|=U(255)<<(j*8);
    }
};
template<int M> inline int tick(const Graph& a,const Cmd& w,U& u,U& v){
    const Shape& q=a.rows[M<2?0:w.p];
    U hit=((((q.cond&w.x)+high)>>7)&unit)*255;
    if constexpr(M==1)u=hit&(8*unit);
    else{
        U h=u;
        if constexpr(M==3){
            U old=0;
            for(int j=0;j<5;j++)old|=((v>>(8*a.taps[j]))&15)<<(8*j);
            h=((u+old+unit)>>1)&low;
            v=u;
        }
        u=(((h+(h&q.two)+(h&q.three)+2*unit)>>2)&low)+(hit&q.lit);
    }
    return int((((u&w.mask)*unit)>>32)&255);
}
struct Stats{
    double zy=0; int z=0,zz=0;
    void add(int n,double y){zy+=n*y;z+=n;zz+=n*n;}
    void push(const Stats& b){zy+=b.zy;z+=b.z;zz+=b.zz;}
    void sub(const Stats& b){zy-=b.zy;z-=b.z;zz-=b.zz;}
};
struct Data{
    int n;
    Cmd x[192];
    double y[192],sy=0,yy=0;
    unsigned mask[9]{};
    int sign;
    Data(int size,const int* w,const double* labels):n(size){
        double mean=accumulate(labels,labels+11,0.)/11;
        sign=labels[11]>mean?1:-1;
        for(int i=0;i<6*n;i++){
            x[i].set(w[i]); mask[x[i].p]|=1U<<(i/6);mask[8]|=1U<<(i/6);
            y[i]=sign*labels[i];sy+=y[i];yy+=y[i]*y[i];
        }
    }
    pair<double,double> ols(const Stats& z)const{
        double cnt=n*6;
        double v=z.zz-z.z*z.z/cnt;
        double slope=v>0?(z.zy-z.z*sy/cnt)/v:0.;
        return {slope,(sy-slope*z.z)/cnt};
    }
    double loss(const Stats& z)const{
        const double cnt=6*n;
        double g=clamp(ols(z).first,.85,1.15);
        double b=(sy-g*z.z)/cnt;
        if(abs(b)>2.){
            b=copysign(2.,b);
            g=clamp((z.zy-z.z*b)/max(z.zz,1),.85,1.15);
        }
        return yy+g*(g*z.zz-2*z.zy)+b*(b*cnt+2*(g*z.z-sy));
    }
    template<int M> Stats order(const Graph& a,int i)const{
        Stats h;U u=0,v=0;
        for(int t=i*6;t<i*6+6;t++)h.add(tick<M>(a,x[t],u,v),y[t]);
        return h;
    }
};
struct Entry{
    Graph a{};
    Stats sum{};
    double c=1e100;
};
struct State:Entry{
    Stats each[32]{};
};
struct Log{
    int64_t evals=0,orders=0,accepted=0,resampled=0,heated=0,cycles=0,projected=0,riskcells=0;
    void exportto(double* d){
        int i=0;
        for(auto x:{evals,orders,accepted,resampled,heated,cycles,projected,riskcells})d[i++]=x;
    }
};
template<int M> struct Walk{
    const Data& d; RNG& g; Log& log;
    Entry champion;
    State chain[K]{};
    Stats scratch[32];
    double temp[K];
    explicit Walk(const Data& obs,RNG& rng,Log& cost):d(obs),g(rng),log(cost){}
    Entry test(const State& prev,const Graph& a,int loc){
        Stats z=prev.sum;
        unsigned affected=d.mask[loc];
        log.evals++;log.orders+=__builtin_popcount(affected);
        while(affected){
            int i=__builtin_ctz(affected);affected&=affected-1;
            scratch[i]=d.order<M>(a,i);
            z.sub(prev.each[i]);z.push(scratch[i]);
        }
        Entry next{a,z,d.loss(z)};
        if(next.c<champion.c-1.e-8)champion=next;
        return next;
    }
    void commit(State& prev,const Entry& e,int loc){
        static_cast<Entry&>(prev)=e;
        for(unsigned k=d.mask[loc];k;k&=k-1)prev.each[__builtin_ctz(k)]=scratch[__builtin_ctz(k)];
        log.accepted++;
    }
    void reset(State& s,const Graph& a){
        s=State{};commit(s,test(s,a,8),8);
    }
    void proposal(State& s,double beta,const Graph* donor=nullptr){
        Graph b=s.a;
        int p=g.pick(8),j=g.pick(5),k=g.other(5,j);
        auto& r=b.rows[p]; int move=g.pick(100);
        if(donor){
            if(M==3 && move<10){
                copy_n(donor->taps,5,b.taps);p=8;
            }else r=donor->rows[p];
        }else if(M==3 && move<12){
            int a;do a=g.other(5,j);while(a==b.taps[j]);
            b.taps[j]=a;p=8;
        }else{
            if(move<48)r.a[j]=g.other(3,r.a[j]-1)+1;
            else if(move<96){
                swap(r.p[j],r.p[k]);
                if(move>=87)swap(r.a[j],r.a[k]);
                else if(move>=69){r.a[j]=1+g.pick(3);r.a[k]=1+g.pick(3);}
            }else r.randomize(g);
            r.fill();
        }
        auto q=test(s,b,p);
        if(g.pass((s.c-q.c)*beta))commit(s,q,p);
    }
    void pairmove(State& s,double beta){
        int j=g.pick(5),k=g.other(5,j),p=g.pick(8);
        Graph b=s.a; auto& r=b.rows[p];
        bool older=M==3&&g.pick(10)==0;
        if(older)p=8;
        int count=older?4:18;
        double loss[18]{},weights[18]{};
        auto make=[&](int h){
            if(older)b.taps[j]=h+(h>=j);
            else{
                r.p[j]=s.a.rows[p].p[h<9?j:k];r.p[k]=s.a.rows[p].p[h<9?k:j];
                r.a[j]=1+(h%9)/3;r.a[k]=1+h%3;r.fill();
            }
        };
        double low=s.c;
        for(int i=0;i<count;i++){make(i);loss[i]=test(s,b,p).c;low=min(low,loss[i]);}
        double total=0.;
        for(int i=0;i<count;i++)weights[i]=(total+=exp((low-loss[i])*beta));
        int selected=int(upper_bound(weights,weights+count,g.u()*total)-weights);
        make(min(selected,count-1));commit(s,test(s,b,p),p);
    }
    void cool(const Graph* init){
        Entry local[K];
        for(int k=0;k<K;k++){
            Graph a;a.init(M,g);
            if(init&&k<3)copy_n(init->rows,8,a.rows);
            reset(chain[k],a);local[k]=chain[k];
        }
        const double maximum=15.*d.n/16.;
        for(int t=0;t<Levels;t++){
            double heat=maximum*pow(1.15/maximum,t/double(Levels-1));
            for(int k=0;k<K;k++){
                auto& s=chain[k];double beta=.5/(sigma2*heat);
                for(int i=0;i<240;i++){
                    if(i%53==0)pairmove(s,beta);
                    else if(i%16==0){
                        int a=g.other(K,k),b=g.other(K,k);
                        proposal(s,beta,&local[local[a].c<local[b].c?a:b].a);
                    }else proposal(s,beta);
                    if(s.c<local[k].c-1e-8)local[k]=s;
                }
            }
            if(t%3==2&&t<Levels-3){
                array<int,K> ord; iota(ord.begin(),ord.end(),0);
                stable_sort(ord.begin(),ord.end(),[&](int a,int b){return local[a].c<local[b].c;});
                for(int k=0;k<4;k++){
                    int i=ord[K-1-k];
                    auto u=local[ord[k]].a;
                    for(int p=0;p<8;p++)if(g.pick(4)==0)u.rows[p]=local[i].a.rows[p];
                    reset(chain[i],u);log.resampled++;
                }
            }
        }
        for(int k=0;k<K;k++)reset(chain[k],k==0?champion.a:local[k].a);
    }
    void posterior(vector<Entry>& bag){
        double upper=5.*d.n/16.;
        for(int k=0;k<K;k++)temp[k]=.5/(sigma2*pow(upper,k/double(K-1)));
        const int epochs=d.n==16?192:84;
        for(int step=0;step<epochs;step++){
            for(int k=0;k<K;k++){
                auto& s=chain[k];
                for(int i=0;i<70;i++){
                    if(i%43==0)pairmove(s,temp[k]);
                    else proposal(s,temp[k]);
                }
            }
            for(int k=step%2;k<K-1;k+=2){
                auto& a=chain[k];auto& b=chain[k+1];log.cycles++;
                if(g.pass((a.c-b.c)*(temp[k]-temp[k+1]))){
                    swap(a,b);log.heated++;
                }
            }
            for(int k=0;k<K;k+=2){
                int q=g.other(K,k),p=g.pick(8);
                State& a=chain[k];State& b=chain[q];
                Graph x=a.a,y=b.a;
                if(M==3&&g.pick(9)==0){swap(x.taps,y.taps);p=8;}
                else swap(x.rows[p],y.rows[p]);
                auto ra=test(a,x,p);
                auto rb=test(b,y,p);
                log.cycles++;
                if(g.pass(temp[k]*(a.c-ra.c)+temp[q]*(b.c-rb.c))){
                    commit(b,rb,p);
                    commit(a,test(a,x,p),p);
                    log.heated++;
                }
            }
            if(step>=epochs/3){
                bag.push_back(chain[0]);
                bag.push_back(chain[1]);
            }
        }
    }
};
struct Risk{
    static constexpr int W=48,T=14,N=W*T;
    Cmd words[N];
    array<array<float,257>,N> grid{};
    const Data& d;
    Log& log;
    explicit Risk(const Data& z,Log& l):d(z),log(l){
        RNG h;h.state=0xac29334044171ab5ULL;
        for(auto& c:words)c.set(h.pick(8192));
    }
    template<int M> void predict(const Graph& a,int* v){
        for(int w=0;w<W;w++){
            U u=0,last=0;
            for(int t=w*T;t<w*T+T;t++)v[t]=tick<M>(a,words[t],u,last);
        }
        log.riskcells+=N;
    }
    template<int M> double risk(const Entry& e){
        int z[N]; predict<M>(e.a,z);
        auto [g,b]=d.ols(e.sum);
        double r=0;
        for(int i=0;i<N;i++){
            double q=clamp(4.*(g*z[i]+b+8),.0,255.999);
            int j=int(q);
            r+=grid[i][j]+(q-j)*(grid[i][j+1]-grid[i][j]);
        }
        return r/N;
    }
    template<int M> Entry choose(const vector<Entry>& bag,const Entry& best,Entry& medoid){
        int z[N];

        for(const auto& e:bag){
            auto [g,b]=d.ols(e.sum);
            predict<M>(e.a,z);
            double mass=exp(-max(0.,e.c-best.c-50.)*.04);

            for(int i=0;i<N;i++){
                double q=clamp(4*(g*z[i]+b+8),-64.,320.);
                int lo=max(0,int(q)-32),hi=min(256,int(q)+32);
                for(int j=lo;j<=hi;j++)grid[i][j]+=float(mass*max(0.,1-abs(j-q)/32.));
            }
        }
        medoid=best;
        double high=risk<M>(best);
        for(auto& e:bag){
            double v=risk<M>(e);
            if(v>high+1.e-8){high=v;medoid=e;}
        }
        Entry pick=medoid;
        for(int rep=0;rep<2;rep++){
            for(int p=0;p<(M==3?9:8);p++){
                int count=p==8?20:105;
                auto fixed=pick;
                for(int i=0;i<count;i++){
                    Graph a=fixed.a;
                    if(p==8){
                        int j=i/4;a.taps[j]=i%4+(i%4>=j);
                    }else{
                        auto& r=a.rows[p];
                        if(i<15)r.a[i/3]=1+i%3;
                        else{
                            int j=(i-15)/18;
                            int k=(j+1+((i-15)/9)%2)%5;
                            swap(r.p[j],r.p[k]);
                            int b=(i-15)%9;
                            r.a[j]=1+b/3;
                            r.a[k]=1+b%3;
                        }
                        r.fill();
                    }
                    Stats s;
                    for(int h=0;h<d.n;h++)s.push(d.order<M>(a,h));
                    log.projected++;log.orders+=d.n;
                    Entry e{a,s,d.loss(s)};
                    if(e.c>best.c+90.)continue;
                    double v=risk<M>(e);
                    if(v>high+1.e-8){high=v;pick=e;}
                }
            }
        }
        return pick;
    }
};
}
extern "C" int alt(int n,const int* x,const double* y,int* output,double* info){
    if(n!=16&&n!=32)return 0;
    for(int i=0;i<n*6;i++)if(x[i]<0||x[i]>=8192||!isfinite(y[i])||abs(y[i])>1.e8)return 0;
    Data d(n,x,y);
    RNG g;Log log;
    Entry route;
    Graph a;a.m=1;
    auto& r=a.rows[0];
    array<int,5> order{0,1,2,3,4};
    do{
        copy(order.begin(),order.end(),r.p);r.fill();Stats s;
        for(int i=0;i<n;i++)s.push(d.order<1>(a,i));
        double c=d.loss(s);
        log.evals++;log.orders+=d.n;
        if(c<route.c)route={a,s,c};
    }while(next_permutation(order.begin(),order.end()));
    info[8]=route.c;info[9]=d.sign;
    Entry pick=route,best=route,medoid=route;
    if(route.c>1.75*6*n){
        Walk<2> fade(d,g,log);
        fade.cool(nullptr);
        Walk<3> trail(d,g,log);
        trail.cool(&fade.champion.a);
        vector<Entry> pool[2];
        fade.posterior(pool[0]);trail.posterior(pool[1]);
        info[10]=fade.champion.c;info[11]=trail.champion.c;
        bool use3=trail.champion.c+6.<fade.champion.c;
        best=use3?trail.champion:fade.champion;
        if(route.c-42.<best.c)pick=best=medoid=route;
        else{
            auto& bag=pool[use3];
            info[12]=bag.size();
            Risk risk(d,log);
            pick=use3?risk.choose<3>(bag,best,medoid):risk.choose<2>(bag,best,medoid);
        }
    }
    pick.a.write(output);best.a.write(output+86);medoid.a.write(output+172);
    info[13]=best.c;info[14]=medoid.c;info[15]=pick.c;
    log.exportto(info);
    return 1;
}

// Re-expose packed arithmetic on explicit legal fixtures for cross-checks.
extern "C" int alt_trace(const int* packed,int n,const int* words,int* output){
    if(n<1||n>32)return 0;
    Graph a{};
    a.m=packed[0];
    if(a.m<0||a.m>3)return 0;
    for(int p=0;p<8;p++){
        for(int j=0;j<5;j++){
            int c=!a.m?j:a.m==1?packed[1+j]:packed[1+10*p+j];
            int v=a.m<2?1:packed[6+10*p+j];
            if(c<0||c>4||v<1||v>3)return 0;
            a.rows[p].p[j]=c;a.rows[p].a[j]=v;
            int r=a.m==3?packed[81+j]:0;
            if(r<0||r>4)return 0;
            a.taps[j]=r;
        }
        a.rows[p].fill();
    }
    for(int i=0;i<n;i++){
        U u=0,v=0;
        for(int j=0;j<6;j++){
            int w=*words++;
            if(w<0||w>=8192)return 0;
            Cmd c;c.set(w);
            *output++=a.m==3?tick<3>(a,c,u,v):a.m==2?tick<2>(a,c,u,v):tick<1>(a,c,u,v);
        }
    }
    return 1;
}
