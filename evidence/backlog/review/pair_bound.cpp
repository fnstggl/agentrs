#include <array>
#include <vector>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <iomanip>
#include <cassert>
#include <cstdint>
#include <string>
#include <random>
#include <numeric>
using namespace std;
constexpr int B=14;
constexpr int digit[]={-2,-1,1,2};
using Counts=array<double,4>;
using Beta=array<int,B>;
struct Tape {int pattern[32][12]{};};
using Paid=array<Counts,B>;
struct Fate {
    double mass=0, p[14][4]{};
};
int type(int w){return !w||w==1?0:1+(w-2)%13;}
void field(double &a,double &b,double &c,bool mode,int outcome,int load){
    if(outcome>0){c=b;b=a;a=load;}
    else if(mode){a=b;b=c;c=0;}
}
template<class R>
Tape purchase(R &g,const Beta &beta,bool undo,int n){
    Tape t{};
    for(int j=0;j<n;++j){
        double a=0,b=0,c=0;
        int k=type(j),d=j==1?-1:1;
        for(int i=0;i<12;++i){
            int y=uniform_int_distribution<int>(0,19)(g)<10+d*(2*a+b+c)?1:-1;
            field(a,b,c,undo,y,d*beta[k]);t.pattern[j][i]=y;
        }
    }
    return t;
}
Fate law(const Tape &t,bool mode,int n){
    Fate f{};
    f.mass=1;
    for(int i=1;i<14;++i){
        double sum=0;
        for(int j=0;j<4;++j){
            if(i==1&&abs(digit[j])==1)continue;
            double w=1;
            for(int k=i+1;k<n;k+=13){
                double a=0,b=0,c=0;
                for(int y:t.pattern[k]){
                    w*=(10+y*(2*a+b+c))/10.;
                    field(a,b,c,mode,y,digit[j]);
                }
            }
            sum+=w;f.p[i][j]=w;
        }
        for(double &v:f.p[i])v/=sum;
        f.mass*=sum/(i==1?2:4);
    }
    return f;
}
struct Exposure {
    int type[14]{};
    int truth=0,obs=0;
};
int med(const double *p){
    double z=0;
    for(int i=0;i<4;++i){z+=p[i];if(z>=.5)return digit[i];}
    return 2;
}
struct Prediction {
    int key=-1,sign=1;
    Beta b{};
    bool undo=false;
};
Prediction cold(const Tape &t,int n=32){
    auto h=law(t,false,n),u=law(t,true,n);
    // Independent type prior. Constants have unit mass, signed Stripe 1/26.
    double fixed[28];
    fill_n(fixed,28,1./26.);
    fixed[0]=fixed[1]=1.;
    for(int j=0;j<n;++j){
        int i=type(j),d=j==1?-1:1;
        int sum=accumulate(t.pattern[j],t.pattern[j]+12,0)*d;
        double f=ldexp(pow(3.,(12+sum)/2),-12);
        double g=ldexp(pow(3.,(12-sum)/2),-12);
        for(int k=0;k<14;++k){
            bool minus=k&&k==i;
            fixed[2*k]*=minus?g:f;
            fixed[2*k+1]*=minus?f:g;
        }
    }
    int winner=max_element(fixed,fixed+28)-fixed;
    Prediction p;
    double stripe=accumulate(fixed+2,fixed+28,0.);
    if(max({fixed[0],fixed[1],stripe})>max(h.mass,u.mass)){
        p.key=winner/2;
        int agreement=0;
        for(int j=0;j<n;++j){
            int side=(j==1?-1:1)*(p.key&&p.key==type(j)?-1:1);
            agreement+=side*accumulate(t.pattern[j],t.pattern[j]+12,0);
        }
        p.sign=agreement<0?-1:1;return p;
    }
    p.undo=u.mass>h.mass;
    const auto &q=p.undo?u:h;
    for(int i=1;i<=13;++i)p.b[i]=med(q.p[i]);
    int powers[19]{};
    for(int j=0;j<n;++j){
        double a=0,b=0,c=0;
        int d=j==1?-1:1;
        for(int y:t.pattern[j]){
            int z=y*d*(2*a+b+c);
            ++powers[10+z];--powers[10-z];
            field(a,b,c,p.undo,y,d*p.b[type(j)]);
        }
    }
    long double ratio=0;bool nonzero=false;
    for(int prime:{2,3,5,7,11,13,17}){
        int e=0;
        for(int i=prime;i<=18;i+=prime)
            for(int k=i;k%prime==0;k/=prime)e+=powers[i];
        nonzero|=e!=0;ratio+=e*log((long double)prime);
    }
    assert(!nonzero||abs(ratio)>1.e-10L);
    p.sign=ratio<0?-1:1;
    return p;
}
struct Prefix {
    int tick;
    Exposure step[24];
    int pred=0;
    template<class R>void draw(R &g,bool undo,const Beta &b,const Prediction &cold){
        tick=uniform_int_distribution<int>(0,23)(g);
        int history[3]{};
        double a=0,r=0,c=0;
        for(int t=0;t<=tick;++t){
            auto &z=step[t];
            for(int i=0;i<3;++i)if(history[i])
                z.type[abs(history[i])]+=(i?1:2)*(history[i]<0?-1:1);
            for(int i=1;i<14;++i)z.truth+=z.type[i]*b[i];
            int x=uniform_int_distribution<int>(0,27)(g);
            int k=x/2,d=x%2?1:-1;
            if(t==tick){
                int v=cold.key<0?2*a+r+c:cold.key&&cold.key==k?-5:5;
                pred=cold.sign*v;
                break;
            }
            int y=uniform_int_distribution<int>(0,19)(g)<10+z.truth*d?1:-1;
            z.obs=y*d;
            if(y==1){history[2]=history[1];history[1]=history[0];history[0]=d*k;}
            else if(undo){history[0]=history[1];history[1]=history[2];history[2]=0;}
            field(a,r,c,cold.undo,y,d*cold.b[k]);
        }
    }
};
struct Measure {
    // Unnormalized masses by signed level; sign relation by shared magnitude.
    double same[9]{},opposite[9]{}, first[9]{},second[9]{},sum=0;
    void add(double w,int a,int b){
        sum+=w;first[abs(a)]+=w;second[abs(b)]+=w;
        int r=abs(a)<abs(b)?abs(a):abs(b);
        if(a*b>=0)same[r]+=w;else opposite[r]+=w;
    }
    pair<double,double> minimum()const{
        double support[9]{},lf[9]{},ls[9]{};
        for(int k=0;k<9;++k){
            for(int i=0;i<9;++i){
                lf[k]+=first[i]*abs(i-k);ls[k]+=second[i]*abs(i-k);
                support[k]+=min(k,i)*same[i];
            }
            double another=0;
            for(int i=0;i<9;++i)another+=min(k,i)*opposite[i];
            support[k]=2*min(support[k],another);
        }
        double relaxed=1e100,shared=1e100;
        for(int a=0;a<9;++a)for(int b=0;b<9;++b){
            double v=lf[a]+ls[b];
            relaxed=min(relaxed,v);
            shared=min(shared,v+support[min(a,b)]);
        }
        return {relaxed/(32*sum),shared/(32*sum)};
    }
};
struct Grant {
    int active[6]{},slots[14]{},m=0;
    int diff[6][4096]{};
    double weight[4096];
    void learn(const Prefix (&f)[2],const Beta &b,const Fate &p){
        for(int j=2;j<14;++j)if(f[0].step[f[0].tick].type[j]||f[1].step[f[1].tick].type[j]){
            active[m]=j;slots[j]=++m;
        }
        int n=1<<(2*m);
        fill_n(weight,n,1.);
        for(int l=0;l<m;++l){
            int k=active[l];
            for(int i=0;i<n;++i){
                int z=(i>>(2*l))&3;
                weight[i]*=p.p[k][z];
                diff[l][i]=digit[z]-b[k];
            }
        }
        for(const auto &h:f)for(int t=0;t<h.tick;++t){
            auto &e=h.step[t];
            int ncoef=0;
            int k[3]{},v[3]{};
            for(int j=0;j<m;++j)if(e.type[active[j]]){
                k[ncoef]=j;
                v[ncoef++]=e.type[active[j]];
            }
            if(!ncoef)continue;
            auto q=diff[k[0]],r=diff[k[1]],s=diff[k[2]];
            for(int i=0;i<n;++i){
                int z=e.truth+v[0]*q[i]+v[1]*r[i]+v[2]*s[i];
                weight[i]*=10+e.obs*z;
            }
        }
    }
    Measure distribution(const Prefix (&f)[2]){
        int n=1<<(2*m);
        auto &a=f[0].step[f[0].tick],&b=f[1].step[f[1].tick];
        Measure out;
        for(int i=0;i<n;++i){
            int u=a.truth,v=b.truth;
            for(int j=0;j<m;++j){
                u+=diff[j][i]*a.type[active[j]];
                v+=diff[j][i]*b.type[active[j]];
            }
            out.add(weight[i],u,v);
        }
        return out;
    }
};
struct Running{
    double sum=0,square=0;
    void operator+=(double v){sum+=v;square+=v*v;}
};
void run(int mode,int n){
    mt19937_64 rng(769553072+mode);
    Running scores[5];
    int wrong=0;
    double grants=0;
    for(int j=0;j<n;++j){
        Beta b{};
        b[1]=uniform_int_distribution<int>(0,1)(rng)?2:-2;
        for(int k=2;k<14;++k)b[k]=digit[uniform_int_distribution<int>(0,3)(rng)];
        Tape t=purchase(rng,b,mode,32);
        auto p=law(t,mode,16);
        auto q=cold(t);wrong+=q.key>=0||q.undo!=bool(mode);
        Prefix fresh[2];
        double real=0;
        for(auto &h:fresh){
            h.draw(rng,mode,b,q);
            real+=abs(h.pred-h.step[h.tick].truth)/32.;
        }
        Grant g;
        g.learn(fresh,b,p);
        auto bound=g.distribution(fresh).minimum();
        grants+=1<<(2*g.m);
        scores[0]+=1-bound.first;scores[1]+=1-bound.second;scores[2]+=1-real;
        scores[3]+=bound.first-real;scores[4]+=bound.second-real;
    }
    cout<<mode<<" "<<n<<" "<<wrong<<" "<<(uint64_t)grants;
    for(auto &s:scores)cout<<" "<<s.sum<<" "<<s.square;
    cout<<endl;
}

#ifndef PAIR_TEST
int main(int argc,char **argv){
    cout<<setprecision(17);
    int n=argc==2?stoi(argv[1]):262144;
    run(0,n);run(1,n);return 0;
}
#endif
