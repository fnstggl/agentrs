// Conditional posterior inference for a three-cell queue.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace {
using U=std::uint64_t;
using B=unsigned char;
using I=signed char;
using Word=std::array<B,12>;
using Loads=std::array<I,14>;
using Triple=std::array<I,3>;
constexpr int A=1<<16, Z=256, K=A*Z;
constexpr int options[4]={-2,-1,1,2};
enum Bill {polls, control_updates,terms, factors, subproducts, assignments, retained,
           cdf_lookups, conditional_weights, simulated_ticks, proposals, rewrites,
           calibration_ticks, loss_ticks, adjusted_digits, neighbors,
           unary_terms, mixture_terms, candidate_orders, branches, future_checks,
           fresh_trajectories, selected_states, selection_tests, priced_decisions, BILL};
struct Rng {
    U seed;
    unsigned next(){
        seed^=seed>>12;seed^=seed<<25;seed^=seed>>27;
        return (seed*0x2545F4914F6CDD1DULL)>>32;
    }
    int pick(int n){return int((U(next())*n)>>32);}
    double draw(){return (double(next())+.5)*0x1p-32;}
};
struct Model {
    int law=0;  // 0 Hold, 1 Undo, 2 static
    int key=0;
    int sign=1;
    Loads g{};  // effective signed gains (orientation absorbed)
};
struct Paid{
    int n;
    const int *x,*y;
    U *bill;
    int level[28]{};
    double fixed[28]{};
    Paid(int length,const int *tok,const int *ans,U *meter):
           n(length),x(tok),y(ans),bill(meter){
        for(int i=0;i<n*12;++i){
            int vote=(x[i]%2?1:-1)*y[i];
            for(int k=0;k<14;++k){
                int z=x[i]/2==k&&k?-vote:vote;
                level[2*k]+=z;level[2*k+1]-=z;
            }
        }
        for(int j=0;j<28;++j)
            fixed[j]=std::ldexp(std::pow(3.,(12*n+level[j])/2),-n*12)*(j<2?2.*K:K/13.);
        bill[polls]+=12*n;bill[control_updates]+=28*n*12;
    }
};
Model control(int k){
    Model m;
    m.law=2;m.sign=1-2*(k%2);m.key=k/2;
    for(int i=0;i<14;++i)m.g[i]=5*m.sign*(m.key&&i==m.key?-1:1);
    return m;
}
Model decode(int h,int a,int z){
    Model m;
    m.law=h/2;m.sign=1-2*(h%2);
    m.g[1]=2*m.sign;
    int digits=a+z*A;
    for(int j=0;j<12;++j)m.g[j+2]=options[(digits>>(2*j))&3];
    return m;
}
struct Term {
    int c=0,n=0;
    int loc[3]{},s[3]{};
    int value(const Model &m)const{
        int q=m.sign*c;
        for(int i=0;i<n;++i)q+=m.g[loc[i]+2]*s[i];
        return q;
    }
};
struct Design{
    std::vector<Term> eq;
    std::array<std::vector<int>,12> incident;
    Design(const Paid &d,int mode){
        for(int i=0;i<d.n;++i){
            int memory[3]{};
            for(int j=12*i;j<12*i+12;++j){
                int token=d.x[j],side=(token&1)?1:-1;
                int weights[14]{};
                for(int k=0;k<3;++k){
                    int t=memory[k];
                    weights[t/2]+=(k?1:2)*(t%2?1:-1)*side*d.y[j];
                }
                Term term;
                term.c=2*weights[1];
                for(int k=2;k<14;++k)if(weights[k]){
                    incident[k-2].push_back(eq.size());
                    term.loc[term.n]=k-2;
                    term.s[term.n++]=weights[k];
                }
                if(term.c||term.n)eq.push_back(term);
                if(d.y[j]>0){memory[2]=memory[1];memory[1]=memory[0];memory[0]=token;}
                else if(mode){memory[0]=memory[1];memory[1]=memory[2];memory[2]=0;}
            }
        }
        d.bill[terms]+=eq.size();
    }
};
struct Census {
    U *bill;
    // For every prefix index: one scalar, 4*4 unary terms and 6*16 pair terms.
    std::vector<double> tab;
    std::vector<int> digits;
    double base[Z];
    int map[4][4]{};
    explicit Census(U *work):bill(work),tab(113*A),digits(8*A){
        int b=17;
        for(int i=0;i<4;++i)for(int j=i+1;j<4;++j){map[i][j]=b;b+=16;}
        for(int i=0;i<8;++i)for(int a=0;a<A;++a)
            digits[i*A+a]=options[(a>>(2*i))&3];
    }
    double *column(int k){return tab.data()+k*A;}
    void update(int k,int bias,const Term &t,int n){
        double *c=column(k);
        int *u=digits.data()+(n?t.loc[0]:0)*A;
        int *v=digits.data()+(n>=2?t.loc[1]:0)*A;
        int *w=digits.data()+(n>=3?t.loc[2]:0)*A;
        int r=t.s[0],s=t.s[1],q=t.s[2];
        if(n==0){
            double factor=(10+bias)/10.;
            for(int j=0;j<A;++j)c[j]*=factor;
        }else if(n==1){
            for(int j=0;j<A;++j)c[j]*=(10+bias+r*u[j])/10.;
        }else if(n==2){
            for(int j=0;j<A;++j)c[j]*=(10+bias+r*u[j]+s*v[j])/10.;
        }else{
            for(int j=0;j<A;++j)c[j]*=(10+bias+r*u[j]+s*v[j]+q*w[j])/10.;
        }
        bill[subproducts]+=A;
    }
    void prepare(const Design &d,int sign){
        std::fill(tab.begin(),tab.end(),1.);
        std::fill_n(base,Z,1.);
        for(const auto &t:d.eq){
            ++bill[factors];
            int n=0;
            while(n<t.n&&t.loc[n]<8)++n;
            int b=t.c*sign;
            if(n==t.n)update(0,b,t,n);
            else if(n+1==t.n){
                int u=t.loc[n]-8;
                for(int i=0;i<4;++i)update(1+4*u+i,b+options[i]*t.s[n],t,n);
            }else if(n+2==t.n){
                int u=t.loc[n]-8,v=t.loc[n+1]-8;
                for(int i=0;i<4;++i)for(int j=0;j<4;++j)
                    update(map[u][v]+4*i+j,b+options[i]*t.s[n]+options[j]*t.s[n+1],t,n);
            }else{
                for(int z=0;z<Z;++z){
                    int q=b;
                    for(int i=0;i<3;++i)q+=t.s[i]*options[(z>>(2*(t.loc[i]-8)))&3];
                    base[z]*=(10+q)/10.;
                }
                bill[subproducts]+=Z;
            }
        }
    }
    struct Slab{
        const double *p[11];
        double value;
        double at(int i)const{
            return (value*p[0][i])*(p[1][i]*p[2][i])*(p[3][i]*p[4][i])*
                   (p[5][i]*p[6][i])*(p[7][i]*p[8][i])*(p[9][i]*p[10][i]);
        }
    };
    Slab terms_for(int z){
        Slab s;
        s.value=base[z];
        int loc[4]{};
        s.p[0]=column(0);
        for(int j=0;j<4;++j){
            loc[j]=(z>>(2*j))&3;
            s.p[1+j]=column(1+j*4+loc[j]);
        }
        int q=5;
        for(int i=0;i<4;++i)for(int j=i+1;j<4;++j)
            s.p[q++]=column(map[i][j]+4*loc[i]+loc[j]);
        return s;
    }
    // Enumerate every assignment. Store only marginal masses and the peak.
    void run(double *sums,double *maxes,int *which,double suffix[4][4]){
        Slab slabs[Z];
        for(int z=0;z<Z;++z)slabs[z]=terms_for(z);
        constexpr int D=128;
        for(int q=0;q<A;q+=D)for(int z=0;z<Z;++z){
            const auto &s=slabs[z];
            double local[D];
            for(int j=0;j<D;++j)local[j]=s.at(q+j);
            double sum=0;
            for(int j=0;j<D;++j){
                int idx=q+j;
                double v=local[j];
                sum+=v;sums[idx]+=v;
                if(v>maxes[idx]){maxes[idx]=v;which[idx]=z;}
            }
            for(int i=0;i<4;++i)suffix[i][(z>>(2*i))&3]+=sum;
        }
        bill[assignments]+=K;
    }
};
struct Posterior {
    double mass[5]{},orientation[2]{},gain[12][4]{},total=0,peak_weight=0;
    Model peak;
    std::vector<Model> draws;
    void top(const Model &q,double v){
        if(v>peak_weight){peak_weight=v;peak=q;}
    }
    void count(const Paid &d,int samples){
        Rng rng{U(7663711+d.n*273)};
        Census f(d.bill);
        std::vector<double> strata(A*4),best(A);
        std::vector<int> peaks(A);
        Design hold(d,0),undo(d,1);
        for(int h=0;h<4;++h){
            f.prepare(h<2?hold:undo,h%2?-1:1);
            double *w=strata.data()+h*A;
            std::fill(best.begin(),best.end(),0.);
            double table[4][4]{};
            f.run(w,best.data(),peaks.data(),table);
            for(int i=0;i<4;++i)for(int j=0;j<4;++j)gain[8+i][j]+=table[i][j];
            double subtotal=0;
            for(int i=0;i<A;++i){
                if(best[i]>peak_weight)top(decode(h,i,peaks[i]),best[i]);
                for(int j=0;j<8;++j)gain[j][(i>>(j*2))&3]+=w[i];
                subtotal+=w[i];
            }
            mass[3+h/2]+=subtotal;orientation[h%2]+=subtotal;total+=subtotal;
        }
        for(int j=0;j<28;++j){
            top(control(j),d.fixed[j]);
            mass[std::min(2,j)]+=d.fixed[j];orientation[j%2]+=d.fixed[j];total+=d.fixed[j];
        }
        int current=-1,id=0;
        double c=strata.front();
        double row[Z];
        Census::Slab slabs[Z];
        for(int t=0;t<samples;++t){
            double x=total*(t+rng.draw())/samples;
            while(x>=c&&id<4*A+27){
                ++d.bill[cdf_lookups];
                ++id;c+=id<4*A?strata[id]:d.fixed[id-4*A];
            }
            if(id>=4*A){draws.push_back(control(id-4*A));continue;}
            int h=id/A,a=id%A;
            if(h!=current){
                f.prepare(h<2?hold:undo,h%2?-1:1);
                for(int z=0;z<Z;++z)slabs[z]=f.terms_for(z);
                current=h;
            }
            double sum=0;
            for(int z=0;z<Z;++z){sum+=slabs[z].at(a);row[z]=sum;}
            d.bill[conditional_weights]+=Z;
            int z=std::min<int>(255,std::upper_bound(row,row+Z,rng.draw()*sum)-row);
            draws.push_back(decode(h,a,z));
        }
        d.bill[retained]+=samples;
        double dynamic=mass[3]+mass[4];
        for(auto &g:gain)for(double &v:g)v/=dynamic;
        for(double &v:mass)v/=total;
        for(double &v:orientation)v/=total;
        peak_weight/=total;
    }
};
// Policies for one-type orders. Conditional on law, the effective signed
// gains are independent, with the known magnitude at type one carrying sign.
constexpr int patterns=17;
Word script(int key,int id){
    constexpr int masks[patterns]={0xfff,0xaaa,0xccc,0xe38,0xf0f,0xfc0,0xe7c,0xb2e,0x934,
                                  0xfbf,0xaab,0x880,0xc63,0xfce,0xef8,0xd9c,0x93c};
    Word w;
    for(int t=0;t<12;++t)w[t]=2*key+((masks[id]>>(11-t))&1);
    return w;
}
struct Pure{
    // Likelihood ratio per observation, independently for each effective gain.
    double weight[2][14][4]{};
    int uses[14]{};
    double mode[2]{},total=0;
    Pure(const Paid &d){
        for(auto &l:weight)for(auto &t:l)for(auto &z:t)z=1.;
        for(auto &l:weight)l[1][1]=l[1][2]=0.;
        for(int i=0;i<d.n;++i){
            int k=d.x[12*i]>>1;
            ++uses[k];
            for(int m=0;m<2;++m){
                int a=0,b=0,c=0;
                for(int j=12*i;j<(i+1)*12;++j){
                    int side=d.x[j]%2?1:-1;
                    if(k){
                        int corr=(2*a+b+c)*d.y[j]*side;
                        for(int r=0;r<4;++r)weight[m][k][r]*=(10+options[r]*corr)/10.;
                        d.bill[unary_terms]+=4;
                    }
                    if(d.y[j]>0){c=b;b=a;a=side;}
                    else if(m){a=b;b=c;c=0;}
                }
            }
        }
        for(int m=0;m<2;++m){
            double v=1.;
            for(int i=1;i<14;++i){
                double t=std::accumulate(weight[m][i],weight[m][i]+4,0.);
                for(auto &q:weight[m][i])q/=t;
                v*=t/(i==1?2.:4.);
            }
            mode[m]=v;total+=v;
        }
        for(double v:d.fixed)total+=v/(2.*K);
        for(auto &v:mode)v/=total;
    }
    void mixture(const Paid &d,int k,double (&mass)[10])const{
        for(int m=0;m<2;++m)for(int r=0;r<4;++r)mass[4*m+r]=mode[m]*weight[m][k][r];
        for(int j=0;j<28;++j)mass[8+int(((j/2)==k)^(j&1))]+=d.fixed[j]/(2.*K*total);
    }
};
struct Response {
    // Full distribution over the twelve observations, bit t indicates acceptance.
    double p[10][4096],entropy[10]{};
    void generate(int id,U *meter){
        auto w=script(0,id);
        for(int m=0;m<10;++m){
            signed char a[4096]{},b[4096]{},c[4096]{};
            auto row=p[m];
            row[0]=1.;
            for(int t=0;t<12;++t){
                int side=w[t]?1:-1,n=1<<t;
                for(int j=0;j<n;++j){
                    int z=m<8?(2*a[j]+b[j]+c[j])*options[m%4]:m==8?5:-5;
                    double prob=(10+side*z)/20.;
                    row[j+n]=row[j]*prob;row[j]*=(1-prob);
                    a[j+n]=side;b[j+n]=a[j];c[j+n]=b[j];
                    if(m>=4&&m<8){a[j]=b[j];b[j]=c[j];c[j]=0;}
                }
            }
            for(int j=0;j<4096;++j)entropy[m]-=row[j]*std::log2(row[j]);
            meter[branches]+=4095;
        }
    }
    static double median_loss(double a,double b,double c,double d,double e,double f){
        // Integral of the smaller mass on the two sides of each adjacent interval.
        double x=a+b+c,y=d+e+f;
        return 3*std::min(a,b+c+y)+std::min(a+b,c+y)+2*std::min(x,y)
               +std::min(x+d,e+f)+3*std::min(x+d+e,f);
    }
    void evaluate(const double (&m)[10],double *q,U *meter)const{
        double mi=0,delta=median_loss(m[9],m[0]+m[4],m[1]+m[5],m[2]+m[6],m[3]+m[7],m[8]);
        double hold=m[0]+m[1]+m[2]+m[3],undo=m[4]+m[5]+m[6]+m[7];
        double fewer=std::min(hold,undo);
        for(int k=0;k<10;++k)mi-=m[k]*entropy[k];
        for(int j=0;j<4096;++j){
            double a=m[0]*p[0][j],b=m[1]*p[1][j],c=m[2]*p[2][j],d=m[3]*p[3][j];
            double u=m[4]*p[4][j],v=m[5]*p[5][j],w=m[6]*p[6][j],x=m[7]*p[7][j];
            double y=m[8]*p[8][j],z=m[9]*p[9][j];
            double t=a+b+c+d+u+v+w+x+y+z;
            mi-=t*std::log2(t);
            delta-=median_loss(z,a+u,b+v,c+w,d+x,y);
            fewer-=std::min(a+b+c+d,u+v+w+x);
        }
        q[0]=mi;q[1]=delta;q[2]=fewer;q[3]=mi+.35*delta+2*fewer;
        meter[mixture_terms]+=4096*10;meter[future_checks]+=4096;++meter[candidate_orders];
    }
};
void buy(const Paid &d,int *out,double *stats,double *trace){
    Pure prior(d);
    int choice=0;double top=-1;
    Response r;
    for(int id=0;id<patterns;++id){
        r.generate(id,d.bill);
        for(int i=1;i<=13;++i){
            int ix=id*13+i-1;
            double *q=trace+4*ix;
            if(d.n<15&&prior.uses[i]){q[3]=-1;continue;}
            double m[10]{};
            prior.mixture(d,i,m);
            r.evaluate(m,q,d.bill);
            if(q[3]>top+1.e-12){top=q[3];choice=ix;}
        }
    }
    auto w=script(1+choice%13,choice/13);
    std::copy(w.begin(),w.end(),out);
    out[12]=choice;
    std::copy_n(trace+4*choice,4,stats);
    stats[4]=prior.mode[0];stats[5]=prior.mode[1];
    double weights[10]{};
    prior.mixture(d,1+choice%13,weights);
    std::copy_n(weights,10,stats+6);
}
// Synthetic posterior-predictive experience for a single fitted graph.
struct Spec {
    int key=-1;
    Loads g{};
    Triple denied{2,3,4},granted{1,2,3},coeff{2,1,1};
};
Spec canonical(const Model &m){
    Spec s;
    if(m.law==2)s.key=m.key;
    else{s.g=m.g;if(m.law)s.denied={3,4,0};}
    return s;
}
struct Tape {
    // Marker 28 denotes no stored load. A real zero load retains its place.
    B x;
    I y,target;
};
using Input=std::vector<Tape>;
constexpr int width=24;
Input simulate(const Posterior &p,U *work){
    Rng g{517841601};
    std::vector<int> index(p.draws.size());
    std::iota(index.begin(),index.end(),0);
    for(int j=index.size();j>1;--j)std::swap(index[j-1],index[g.pick(j)]);
    Input stream;
    stream.reserve(width*index.size());
    for(int id:index){
        const auto &m=p.draws[id];
        int a=0,b=0,c=0;
        for(int j=0;j<width;++j){
            int x=g.pick(28),d=x%2?1:-1;
            int z=m.law==2?m.g[x/2]:2*a+b+c;
            int y=g.draw()<(10+d*z)/20.?1:-1;
            stream.push_back({B(x),I(y),I(z)});
            if(y>0){c=b;b=a;a=d*m.g[x/2];}
            else if(m.law==1){a=b;b=c;c=0;}
        }
    }
    work[fresh_trajectories]+=index.size();
    work[simulated_ticks]+=stream.size();
    return stream;
}
struct Memory {
    int z[5]{};
    void update(const Spec &s,int raw,int y){
        z[1]=raw;
        const auto &r=y>0?s.granted:s.denied;
        int a=z[r[0]],b=z[r[1]],c=z[r[2]];
        z[2]=a;z[3]=b;z[4]=c;
    }
    int ask(const Spec &s,int x)const{
        if(s.key>=0)return s.key&&s.key==x/2?-5:5;
        return z[2]*s.coeff[0]+z[3]*s.coeff[1]+z[4]*s.coeff[2];
    }
};
int head(const Spec &s,const Paid &d){
    int powers[19]{};
    for(int w=0;w<d.n;++w){
        Memory m;
        for(int j=w*12;j<(w+1)*12;++j){
            int x=d.x[j],p=x%2?1:-1;
            int a=m.ask(s,x)*p*d.y[j];
            ++powers[10+a];--powers[10-a];
            m.update(s,p*s.g[x/2],d.y[j]);
        }
    }
    d.bill[calibration_ticks]+=d.n*12;
    long double z=0;
    for(int p:{2,3,5,7,11,13,17}){
        int s=0;
        for(int i=p;i<=18;i+=p)for(int j=i;j%p==0;j/=p)s+=powers[i];
        z+=s*std::log((long double)p);
    }
    return z<0?-1:1;
}
int loss(const Spec &s,const Input &x,int start,int length,int sign,U *work){
    int score=0;
    for(int i=start;i<start+length;i+=width){
        Memory m;
        for(int j=i;j<i+width;++j){
            const auto &u=x[j];
            score+=std::abs(u.target-sign*m.ask(s,u.x));
            m.update(s,(u.x%2?1:-1)*s.g[u.x/2],u.y);
        }
    }
    work[loss_ticks]+=length;
    return score;
}
struct Incident {int t,c;};
// Fixed-source programs are linear in the loads conditional on replies.
// Optimize the integer absolute-error objective by exact one-site sweeps.
int polish(Spec &s,const Input &stream,int n,U *work,int phase){
    std::vector<Incident> link[14];
    std::vector<int> residual(n);
    for(auto &a:link)a.reserve(n/3);
    for(int i=0;i<n;i+=width){
        Memory mem;
        for(int t=i;t<i+width;++t){
            auto o=stream[t];
            int ids[3]{},values[3]{},nz=0,v=-o.target;
            for(int k=0;k<3;++k){
                int tok=mem.z[k+2],c=s.coeff[k];
                if(!tok||!c)continue;
                int r=std::abs(tok)-1,weight=tok<0?-c:c;
                int j=0;while(j<nz&&ids[j]!=r)++j;
                if(j==nz)ids[nz++]=r;
                values[j]+=weight;
            }
            for(int j=0;j<nz;++j){
                v+=values[j]*s.g[ids[j]];
                if(values[j])link[ids[j]].push_back({t,values[j]});
            }
            residual[t]=v;
            mem.update(s,(o.x%2?1:-1)*(1+o.x/2),o.y);
        }
    }
    work[rewrites]+=n;
    for(int round=0;round<4;++round){
        int changed=0;
        for(int j=0;j<14;++j){
            int i=(phase+5*j+3*round)%14;
            int prev=s.g[i],cost[5]{};
            for(auto h:link[i]){
                int e=residual[h.t]-h.c*prev;
                for(int k=0;k<5;++k)cost[k]+=std::abs(e+(k-2)*h.c);
            }
            ++work[adjusted_digits];work[neighbors]+=5*link[i].size();
            int best=prev;
            for(int k:{0,1,-1,2,-2})if(cost[k+2]<cost[best+2])best=k;
            if(best!=prev){
                for(auto h:link[i])residual[h.t]+=(best-prev)*h.c;
                s.g[i]=best;++changed;
            }
        }
        if(!changed)break;
    }
    int score=0;
    for(int v:residual)score+=std::abs(v);
    return score;
}
struct Fit {
    Spec s;
    int sign,cost,held=0;
};
void encode(const Spec &s,int *p){
    p[0]=s.key;std::copy_n(s.g.begin(),14,p+1);
    std::copy_n(s.denied.begin(),3,p+15);
    std::copy_n(s.granted.begin(),3,p+18);
    std::copy_n(s.coeff.begin(),3,p+21);
}
constexpr int train=2048*width,test=6144*width,samples=(train+test)/width;
struct Selection {
    const Paid &d;
    const Input &stream;
    std::vector<Fit> bank;
    void add(Spec s,bool refit){
        ++d.bill[proposals];
        int cost=refit?polish(s,stream,train,d.bill,bank.size()):-1;
        int h=head(s,d);
        if(!refit||h<0)cost=loss(s,stream,0,train,h,d.bill);
        bank.push_back({s,h,cost,0});
    }
    void refine(Spec s){
        for(int j=0;j<6;++j)for(int v=0;v<5;++v){
            auto z=s;
            auto &u=j<3?z.denied[j]:z.granted[j-3];
            if(u!=v){u=v;add(z,false);}
        }
        for(int a=-4;a<=4;++a)for(int b=-4;b<=4;++b)for(int c=-4;c<=4;++c){
            if(std::abs(a)+std::abs(b)+std::abs(c)>4)continue;
            int delta=std::abs(a-s.coeff[0])+std::abs(b-s.coeff[1])+std::abs(c-s.coeff[2]);
            if(!delta||delta>2)continue;
            auto z=s;
            z.coeff={I(a),I(b),I(c)};add(z,false);
        }
    }
    void seeds(const Loads &median,const Loads &average,int rule,const Model &peak){
        Spec s;
        if(rule==1)s.denied={3,4,0};
        auto first=bank.size();
        for(auto read:std::array<Triple,12>{{
            {2,1,1},{2,1,0},{2,0,1},{1,1,1},{1,1,0},{1,0,0},
            {2,0,0},{3,0,0},{3,1,0},{3,0,1},{1,2,1},{2,-1,1}}}){
            s.coeff=read;s.g=median;
            add(s,true);
        }
        s.coeff={2,1,1};
        s.g=average;add(s,true);
        if(peak.law<2){s.g=peak.g;add(s,true);}
        auto less=[](const Fit &a,const Fit &b){return a.cost<b.cost;};
        for(int round=0;round<2;++round){
            auto winner=*std::min_element(bank.begin()+first,bank.end(),less);
            auto start=bank.size();
            refine(winner.s);
            std::stable_sort(bank.begin()+start,bank.end(),less);
            for(int i=0;i<4;++i)add(bank[start+i].s,true);
        }
    }
    Fit run(const Posterior &p,double *stats){
        add(canonical(p.peak),false);
        add(Spec{},false);
        for(int k=0;k<14;++k){Spec q;q.key=k;add(q,false);}
        Loads median{},average{};
        double mean_h=0;
        int active=0;
        for(const auto &m:p.draws)if(m.law<2){mean_h+=m.sign;++active;}
        mean_h/=std::max(1,active);
        median[1]=mean_h<0?-2:2;
        average[1]=std::lround(2*mean_h);
        for(int i=0;i<12;++i){
            double mean=0,cdf=0;
            for(int j=0;j<4;++j){
                mean+=p.gain[i][j]*options[j];
                if(cdf<.5)median[i+2]=options[j];
                cdf+=p.gain[i][j];
            }
            average[i+2]=std::lround(mean);
        }
        if(active){
            seeds(median,average,0,p.peak);
            seeds(median,average,1,p.peak);
        }
        std::stable_sort(bank.begin()+16,bank.end(),[](const Fit &a,const Fit &b){return a.cost<b.cost;});
        Fit best;
        best.held=100000000;
        for(int j=0;j<std::min(48,int(bank.size()));++j){
            auto &f=bank[j];
            f.held=loss(f.s,stream,train,test,f.sign,d.bill);
            ++d.bill[selection_tests];
            if(f.held<best.held)best=f;
            if(j==0)stats[8]=1.-f.held/(16.*test);
            if(j==1)stats[9]=1.-f.held/(16.*test);
        }
        stats[10]=1.-best.cost/(16.*train);stats[11]=1.-best.held/(16.*test);
        d.bill[selected_states]=bank.size();
        return best;
    }
};
}
extern "C" int backlog(int n,const int *x,const int *y,int buyer,U *bill,int *out,double *stats,
                       double *trace){
    Paid d(n,x,y,bill);
    ++bill[priced_decisions];
    if(buyer)buy(d,out,stats,trace);
    else{
        Posterior post;
        post.count(d,samples);
        auto stream=simulate(post,bill);
        Selection selection{d,stream,{}};
        auto best=selection.run(post,stats);
        encode(best.s,out);
        encode(canonical(post.peak),out+24);
        out[48]=best.sign;out[49]=post.peak.sign;
        std::copy_n(post.mass,5,stats);
        std::copy_n(post.orientation,2,stats+5);
        stats[7]=post.peak_weight;
        for(int i=0;i<12;++i)std::copy_n(post.gain[i],4,trace+4*i);
    }
    return BILL;
}
