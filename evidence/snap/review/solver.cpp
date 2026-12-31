// Marginal geometry inference. Every likelihood sums over all legal color
// partitions, both polarities and both focus rules before moving a site.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>
using namespace std;
namespace {
using U=uint64_t;
using I=uint8_t;
using Sites=array<int,8>;
using Rng=mt19937_64;
constexpr int N=256,C=35,V=140;
const double lambda=log(19.);
double u01(Rng&r){return ((r()>>11)+.5)*0x1.0p-53;}
struct Geo{
    Sites h{};
};
struct Layout{
    Geo g;
    int credit=0,mask=0,divider=0,flip=0;
    int bit(int q,int winner)const{
        return flip^(divider?int(q%16>=divider):((mask>>winner)&1));
    }
};
struct PairTable{
    // Encoded metric = 256*D^2 + site. Stable tie break before lookup.
    int d[N][N];
    U blocked[N][4]{},home[4]{};
    array<int,C> labels;
    array<array<int,4>,C> ones;
    double power[129],ln[N+1];
    PairTable(){
        for(int x=0;x<N;x++)for(int o=0;o<N;o++){
            int i=x%16-o%16,j=x/16-o/16,r=i*i+j*j;
            d[x][o]=r*N+o;
            if(r<9)blocked[x][o/64]|=1ULL<<(o%64);
            if(x==0&&r<16)home[o/64]|=1ULL<<(o%64);
        }
        int k=0;
        for(int b=2;b<N;b+=2)if(__builtin_popcount(b)==4){
            int m=0;
            labels[k]=b;
            for(int j=1;j<8;j++)if(b>>j&1)ones[k][m++]=j;
            k++;
        }
        for(int j=0;j<=128;j++)power[j]=exp(-lambda*j);
        for(int j=1;j<=N;j++)ln[j]=log(double(j));
    }
    bool legal(const Sites&h,int j,int o,int end)const{
        if((d[0][o]>>8)<16)return false;
        for(int i=1;i<end;i++)if(i!=j&&(d[o][h[i]]>>8)<9)return false;
        return true;
    }
    // Probability of an ordered tuple under successive uniform rejection.
    double prior(const Geo&g)const{
        U no[4];copy_n(home,4,no);
        double p=0;
        for(int j=1;j<8;j++){
            int n=N;
            for(int k=0;k<4;k++){
                n-=__builtin_popcountll(no[k]);
                no[k]|=blocked[g.h[j]][k];
            }
            p-=ln[n];
        }
        return p;
    }
    int closest(int q,const Sites&sites)const{
        const int*row=d[q];
        int b=0;
        for(int j=1;j<8;j++)if(row[sites[j]]<row[sites[b]])b=j;
        return b;
    }
};
struct Tape{
    int n=0,pos=0;
    array<int,128> x,y;
    void append(int*a,int*b){
        for(int t=0;t<4;t++){
            x[n]=a[t];y[n]=b[t];pos+=y[n++];
        }
    }
};
struct Particle{Geo g;double prior=0,marginal=0;};
struct Samples{
    vector<Layout> draws;
    Layout peak;
    array<double,4> laws{};
};
struct Fit{
    PairTable tab;
    Tape t;
    U* bill;
    Rng rng;
    vector<Particle> particles;
    double logz=0,ess_min=1;
    Fit(int count,U*stats,unsigned seed):bill(stats),rng(seed),particles(count){
        for(auto&p:particles){
            suffix(p.g,1);
            p.prior=tab.prior(p.g);
        }
    }
    void suffix(Geo&g,int start){
        for(int i=start;i<8;i++){
            do{g.h[i]=int(rng()&255);bill[0]++;}while(!tab.legal(g.h,i,g.h[i],i));
        }
    }
    double likelihood(const Geo&g,double*weights=nullptr){
        // With all colors zero the mismatch count is the number of ones.
        // Each selected handle adds zeros minus ones among its winners.
        int change[2][8]{};
        for(int i=0;i<t.n;i+=4){
            int prev=0;
            for(int j=i;j<i+4;j++){
                int q=t.x[j],k=tab.closest(q,g.h);
                int diff=1-2*t.y[j];
                change[0][k]+=diff;
                auto row=tab.d[q];
                if(row[g.h[k]]<row[g.h[prev]]-4096)prev=k;
                change[1][prev]+=diff;
            }
        }
        double total=0;
        for(int z=0;z<2;z++){
            auto r=change[z];
            for(auto &p:tab.ones){
                int n=t.pos+r[p[0]]+r[p[1]]+r[p[2]]+r[p[3]];
                double a=tab.power[n],b=tab.power[t.n-n];
                total+=a+b;
                if(weights){*weights++=a;*weights++=b;}
            }
        }
        bill[1]++;bill[2]+=t.n;bill[3]+=V;
        return log(total/V);
    }
    bool propose(Geo&g,bool&from_prior){
        int k=int(rng()%7)+1;
        int move=rng()%100;
        auto&h=g.h;
        from_prior=false;
        if(move<21){
            // Legal replacement conditioned on all other locations.
            int o;
            do{o=int(rng()&255);bill[0]++;}while(!tab.legal(h,k,o,8));
            if(o==h[k])return false;
            h[k]=o;
            return true;
        }
        if(move<27){
            // Refresh order as well as positions.
            int j=1+(k+(rng()%6))%7;
            swap(h[k],h[j]);
            return true;
        }
        if(move<34){
            suffix(g,k);
            from_prior=true;
            return true;
        }
        int radius=move<66?1:move<85?2:4;
        int dx=int(rng()%(2*radius+1))-radius,dy=int(rng()%(2*radius+1))-radius;
        if(!(dx|dy))return false;
        int other=move>=95?1+(k+(rng()%6))%7:0;
        for(int j:{k,other})if(j){
            int x=h[j]%16+dx,y=h[j]/16+dy;
            if(x<0||x>=16||y<0||y>=16)return false;
            h[j]=x+16*y;
        }
        return tab.legal(h,k,h[k],8)&&(!other||tab.legal(h,other,h[other],8));
    }
    void mix(double beta,int sweeps){
        for(auto&p:particles)for(int j=0;j<sweeps;j++){
            bill[4]++;
            bool independent;
            Geo g=p.g;
            if(!propose(g,independent)){bill[5]++;continue;}
            double prior=tab.prior(g),mass=likelihood(g);
            double gap=beta*(mass-p.marginal)+(independent?0.:prior-p.prior);
            if(gap>=0||log(u01(rng))<gap){
                bill[6]++;
                p={g,prior,mass};
            }
        }
    }
    void resample(vector<double>&delta){
        int n=int(delta.size());
        const double best=*max_element(delta.begin(),delta.end());
        double sum=0,ss=0;
        for(double&v:delta){
            double a=exp(v-best);
            ss+=a*a;
            v=sum+=a;
        }
        logz+=best+log(sum/n);
        ess_min=min(ess_min,sum*sum/(n*ss));
        vector<Particle> fresh;
        fresh.reserve(n);
        int k=0;
        double jitter=u01(rng);
        for(int i=0;i<n;i++){
            double goal=(i+jitter)*sum/n;
            while(k<n-1&&delta[k]<goal)k++;
            fresh.push_back(particles[k]);
        }
        particles.swap(fresh);
        bill[7]+=n;
    }
    // Fresh fitting uses fractional powers of the entire marginalized
    // likelihood. The interactive policy instead conditions on each order.
    void infer(){
        vector<double> d(particles.size());
        for(auto&v:particles)v.marginal=likelihood(v.g);
        double before=0;
        for(double beta:{.03,.065,.109,.164,.234,.325,.434,.564,.71,.86,1.}){
            for(size_t i=0;i<d.size();i++)d[i]=particles[i].marginal*(beta-before);
            resample(d);
            mix(beta,18);
            before=beta;
        }
    }
    void ingest(int*x,int*y){
        t.append(x,y);
        vector<double> d;
        for(auto&v:particles){
            double h=likelihood(v.g);
            d.push_back(h-v.marginal);
            v.marginal=h;
        }
        resample(d);
        if(t.n>=8)mix(1.,10);
    }
    Samples sample(int n,bool buy){
        Samples s;
        vector<Layout> simple;
        vector<double> mass;
        double lead=logz+log(.4);
        for(int b=4;b<=12;b++)for(int flip=0;flip<2;flip++){
            int misses=0;
            for(int i=0;i<t.n;i++)misses+=((t.x[i]%16>=b)^flip)!=t.y[i];
            simple.push_back({{},0,0,b,flip});
            double a=log(b==8?.2:.2/16.)-lambda*misses;
            mass.push_back(a);
            lead=max(lead,a);
            bill[8]+=t.n;
        }
        double total=0;
        for(double&v:mass)total+=v=exp(v-lead);
        double geometry=.4*exp(logz-lead);
        total+=geometry;
        double simple_best=-1;
        for(size_t i=0;i<mass.size();i++){
            mass[i]/=total;
            if(mass[i]>simple_best)s.peak=simple[i],simple_best=mass[i];
            s.laws[simple[i].divider==8?0:1]+=mass[i];
        }
        geometry/=total;
        vector<array<double,V>> weights(particles.size());
        double high[2]={-1.,-1.};
        Layout best[2];
        auto decode=[&](int i,int h){
            return Layout{particles[i].g,h>=70?16:0,tab.labels[h/2%C],0,h%2};
        };
        for(int i=0;i<int(particles.size());i++){
            auto&a=weights[i];
            double denom=exp(likelihood(particles[i].g,a.data()))*V;
            for(int k=0;k<V;k++){
                int j=k/70;
                if(a[k]>high[j])high[j]=a[k],best[j]=decode(i,k);
                a[k]/=denom;
                s.laws[2+j]+=a[k]*geometry/particles.size();
            }
        }
        int primary=int(max_element(s.laws.begin(),s.laws.end())-s.laws.begin());
        if(primary>=2)s.peak=best[primary-2];
        // A small exploration allocation keeps potentially hidden geometry
        // represented when simple thresholds have almost all the mass.
        int count=clamp(int(round(n*geometry)),buy?8:0,n);
        if(count<n){
            int b=0;
            double u=mass[0],offset=u01(rng);
            for(int i=0;i<n-count;i++){
                double v=(i+offset)*(1-geometry)/(n-count);
                while(b+1<int(mass.size())&&u<v)u+=mass[++b];
                s.draws.push_back(simple[b]);
            }
        }
        double jitter=u01(rng);
        for(int j=0;j<count;j++){
            int i=min(int(particles.size())-1,int((j+jitter)*particles.size()/count));
            auto&a=weights[i];
            double v=u01(rng);
            int k=0;
            while(k<V-1&&v>a[k])v-=a[k++];
            s.draws.push_back(decode(i,k));
        }
        return s;
    }
};
void emit(const Layout&m,int*out){
    out[0]=m.divider;
    out[1]=m.credit;
    out[2]=m.mask;
    for(int j=0;j<8;j++)out[3+j]=m.g.h[j];
}
template<int length>
vector<int> tasks(int count,Rng&rng){
    vector<int> out;
    for(int k=0;k<count;k++){
        int q=0;
        for(int j=0;j<length;j++){
            if(k<count/2||j==0)q=rng()%256;
            else q=clamp(q%16+int(rng()%7)-3,0,15)+16*clamp(q/16+int(rng()%7)-3,0,15);
            out.push_back(q);
        }
    }
    return out;
}
struct Map{
    // Cache the closest handle index only inside the optimizer.
    I best[256]{};
    int origin[8]{};
    int credit=0;
    int dividing=0;
    void prepare(const PairTable&tab,const Layout&v){
        dividing=v.divider;credit=256*v.credit;
        for(int k=0;k<8;k++)origin[k]=v.g.h[k];
        if(dividing)return;
        for(int x=0;x<256;x++){
            int b=0;
            for(int i=1;i<8;i++)if(origin[i]>=0&&tab.d[x][origin[i]]<tab.d[x][origin[b]])b=i;
            best[x]=b;
        }
    }
    inline int next(const PairTable&tab,int q,int previous)const{
        if(dividing)return q%16>=dividing;
        int b=best[q];
        if(credit==0)return b;
        const int*row=tab.d[q];
        return row[origin[previous]]-credit<row[origin[b]]?previous:b;
    }
};
struct Projection:Fit{
    static constexpr int draws=384,paths=192,ticks=12*paths;
    vector<int> inputs;
    array<int,ticks> votes{};
    using Fit::Fit;
    int support(const Layout&v,const Map&s){
        int w=0;
        for(int i=0;i<ticks;i++){
            if(i%12==0)w=0;
            int q=inputs[i];
            w=s.next(tab,q,w);
            votes[i]+=2*v.bit(q,w)-1;
        }
        bill[9]+=ticks;
        return 0;
    }
    // A signed label d is feasible if the paid majority rule yields the
    // implied polarity d[0]. At equality the home color must remain zero.
    int evaluate(Layout&v,bool optimize){
        Map s;
        s.prepare(tab,v);
        int observed[8]{},weight[8]{},w=0;
        for(int i=0;i<t.n;i++){
            if(i%4==0)w=0;
            w=s.next(tab,t.x[i],w);
            observed[w]+=2*t.y[i]-1;
        }
        for(int i=0;i<ticks;i++){
            if(i%12==0)w=0;
            w=s.next(tab,inputs[i],w);
            weight[w]+=votes[i];
        }
        bill[10]++;bill[11]+=t.n+ticks;
        if(v.divider||!optimize){
            int color=v.divider?2:v.mask;
            int agreement=0,score=0;
            for(int i=0;i<8;i++){
                int z=2*(color>>i&1)-1;
                agreement+=z*observed[i];score+=z*weight[i];
            }
            v.flip=int(agreement<0);
            return v.flip?-score:score;
        }
        int winner=0,best=0,margin=0;
        for(int i=0;i<8;i++){
            winner|=int(weight[i]>0)<<i;
            best+=abs(weight[i]);margin+=observed[i]*(weight[i]>0?1:-1);
        }
        bill[12]++;
        if(margin<(winner&1)){
            // Enumerate signed masks by Gray code if the unrestricted
            // solution violates the fitted readout.
            best=-2000000000;
            int m=0;
            int u=-accumulate(observed,observed+8,0);
            int a=-accumulate(weight,weight+8,0);
            for(int j=0;j<256;j++){
                if(j){
                    int i=__builtin_ctz(j);
                    m^=1<<i;
                    int dir=(m>>i&1)?2:-2;
                    u+=dir*observed[i];a+=dir*weight[i];
                }
                if(u>=(m&1)&&a>best){winner=m;best=a;}
            }
            bill[13]+=256;
        }
        v.flip=winner&1;
        v.mask=winner^(v.flip?255:0);
        return best;
    }
    void fit(int*out,double*report){
        infer();
        auto bank=sample(draws,false);
        copy(bank.laws.begin(),bank.laws.end(),report);
        report[4]=logz;
        report[5]=ess_min;
        inputs=tasks<12>(paths,rng);
        for(auto&m:bank.draws){
            Map s;s.prepare(tab,m);support(m,s);
        }
        auto peak=bank.peak;
        auto medoid=peak;
        int med=evaluate(medoid,false);
        auto quality=[](int z){return .5+.5*z/(ticks*draws);};
        report[6]=quality(med);
        Layout winner=medoid;
        int best=med;
        auto accept=[&](Layout v){
            int score=evaluate(v,true);
            if(score>best){best=score;winner=v;}
            return pair<int,Layout>{score,v};
        };
        for(int b=1;b<=15;b++){Layout s;s.divider=b;accept(s);}
        vector<pair<int,Layout>> fitted;
        for(auto v:bank.draws){
            int actual=evaluate(v,false);
            if(actual>med)med=actual,medoid=v;
            if(!v.divider)fitted.push_back(accept(v));
        }
        if(med>best)best=med,winner=medoid;
        stable_sort(fitted.begin(),fitted.end(),[](auto&a,auto&b){return a.first>b.first;});
        vector<array<int,8>> used;
        for(auto &seed:fitted){
            auto original=seed.second.g.h;
            sort(original.begin(),original.end());
            if(find(used.begin(),used.end(),original)!=used.end())continue;
            used.push_back(original);
            auto incumbent=seed;
            auto improve=[&](const Layout&trial){
                auto proposal=accept(trial);
                if(proposal.first>incumbent.first)incumbent=proposal;
            };
            for(int round=0;round<3;round++){
                int before=incumbent.first;
                auto test_credits=[&](){
                    Layout trial=incumbent.second;
                    for(int c=0;c<=16;c++)if(c!=incumbent.second.credit){
                        trial.credit=c;
                        improve(trial);
                    }
                };
                test_credits();
                for(int i=0;i<7;i++){
                    int j=1+((i+round*2)%7);
                    Layout trial=incumbent.second;
                    for(int p=-1;p<256;p++){
                        if(p>=0&&find(trial.g.h.begin(),trial.g.h.end(),p)!=trial.g.h.end())continue;
                        trial.g.h[j]=p;
                        improve(trial);
                    }
                }
                test_credits();
                if(incumbent.first==before)break;
            }
            if(used.size()==4)break;
        }
        bill[14]=used.size();
        report[7]=quality(med);report[8]=quality(best);
        report[9]=quality(accumulate(votes.begin(),votes.end(),0,[](int a,int b){return a+abs(b);}));
        emit(winner,out);emit(peak,out+11);emit(medoid,out+22);
    }
};
}
extern "C" void reconstruct(int count,int*x,int*y,U*bill,int*out,double*info){
    Projection fit(2048,bill,288414+count);
    for(int k=0;k<count;k++)fit.t.append(x+4*k,y+4*k);
    fit.fit(out,info);
}

namespace {
using Word=array<int,4>;
struct Policy:Fit{
    using Fit::Fit;
    static constexpr int H=128,L=12*16;
    struct Profile{
        Map map;
        Layout label;
        array<int,L> signed_prediction{};
    };
    array<Profile,H> bank;
    double initial=0;
    void prepare(const Samples&source){
        auto x=tasks<12>(16,rng);
        array<int,L> totals{};
        for(int h=0;h<H;h++){
            auto&w=bank[h];
            w.label=source.draws[h];
            w.map.prepare(tab,w.label);
            int handle=0;
            for(int j=0;j<L;j++){
                if(j%12==0)handle=0;
                handle=w.map.next(tab,x[j],handle);
                int value=2*w.label.bit(x[j],handle)-1;
                w.signed_prediction[j]=value;
                totals[j]+=value;
            }
        }
        initial=0;
        for(int t:totals)initial+=abs(t);
        initial*=.5/(H*L);
        bill[9]+=L*H;
    }
    // Exact four-bit noise channel on the empirical bank. The columns
    // encode signed votes for independent synthetic longer forecasts.
    double score(const Word&x,double*report=nullptr){
        int sums[16][L]{},frequency[16]{},ones[4]{};
        for(auto&w:bank){
            int prev=0,reply=0;
            for(int j=0;j<4;j++){
                prev=w.map.next(tab,x[j],prev);
                int v=w.label.bit(x[j],prev);
                reply+=v<<j;
                ones[j]+=v;
            }
            frequency[reply]++;
            for(int j=0;j<L;j++)sums[reply][j]+=w.signed_prediction[j];
        }
        auto butterfly=[](int&a,int&b){
            int c=19*a+b;
            b=a+19*b;a=c;
        };
        for(int stride:{1,2,4,8})for(int k=0;k<16;k++)if(!(k&stride)){
            butterfly(frequency[k],frequency[k+stride]);
            for(int j=0;j<L;j++)butterfly(sums[k][j],sums[k+stride][j]);
        }
        double entropy=0;
        U ballots=0;
        for(int a=0;a<16;a++){
            double p=frequency[a]/(160000.*H);
            entropy-=p*log2(p);
            for(int i:sums[a])ballots+=abs(i);
        }
        double benefit=.5*ballots/(L*160000.*H)-initial;
        double information=entropy+4*(.05*log2(.05)+.95*log2(.95));
        bill[10]++;bill[11]+=4*H;bill[12]+=4*8*(1+L);
        if(report){
            for(int k=0;k<4;k++)report[k]=.05+.9*ones[k]/H;
            report[4]=.5+initial;report[5]=benefit;report[6]=information;
        }
        return benefit+.004*information;
    }
    void choose(int*out,double*stats){
        auto source=sample(H,true);
        prepare(source);
        Word best{};
        double price=-1;
        auto offer=[&](const Word&q){
            double v=score(q);
            if(v>price){best=q;price=v;}
        };
        auto starts=tasks<4>(192,rng);
        for(int j=0;j<192;j++){
            Word q;
            copy_n(starts.data()+4*j,4,q.begin());offer(q);
        }
        array<int,4> sequence{0,1,2,3};
        for(int j=4;j>1;j--)swap(sequence[j-1],sequence[rng()%j]);
        for(int k:sequence){
            Word q=best;
            for(int z=0;z<256;z++){q[k]=z;offer(q);}
        }
        score(best,stats);
        copy(best.begin(),best.end(),out);
        copy(source.laws.begin(),source.laws.end(),stats+7);
        stats[11]=ess_min;
    }
};
}
extern "C" void* instantiate(U*bill){return new Policy(1024,bill,780547);}
extern "C" void observe(void*memory,int*x,int*y){static_cast<Policy*>(memory)->ingest(x,y);}
extern "C" void design(void*memory,int*word,double *stats){static_cast<Policy*>(memory)->choose(word,stats);}
extern "C" void dispose(void*memory){delete static_cast<Policy*>(memory);}
