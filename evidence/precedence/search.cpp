// Public permutation fitting. Each byte is the successor set of one item.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>

namespace {
using Mask=std::uint64_t;
using Map=std::array<int,30>;
constexpr Mask rows=0x010101010101ULL;
constexpr int code(int a,int b){return 5*a+b-(b>a);}
constexpr int from(int v){return v/5;}
constexpr int dest(int v){return v%5+int(v%5>=from(v));}
struct Action {
    int a,b;
    Mask before,bit,keep;
    int first;
    Action()=default;
    Action(int i):a(from(i)),b(dest(i)),before(Mask(1)<<(8*b+a)),
        bit(Mask(1)<<(8*a)),keep(~(rows<<a)),first(1<<b){}
};
struct Input{
    const int *x,*y;
    int n;
    Action items[30];
    Input(const int *x,const int *y,int n):x(x),y(y),n(n){
        for(int i=0;i<30;i++)items[i]=Action(i);
    }
    template<bool edit> int errors(const Map &p,int *bits=nullptr)const{
        int errors=0;
        Action actions[30];
        for(int k=0;k<30;++k)actions[k]=items[p[k]];
        for(int t=0;t<24*n;t+=24){
            Mask s=0;
            for(int i=t;i<t+24;++i){
                const Action &q=actions[x[i]];
                bool conflict=(s&q.before)!=0;
                errors+=y[i]^int(conflict);
                if(bits)bits[i]=conflict;
                if(conflict){
                    if(!edit)continue;
                    s&=q.keep;
                }
                Mask right=((s>>(8*q.b))&63)|q.first;
                Mask update=((s>>q.a)&rows)|q.bit;
                s|=right*update;
            }
        }
        return errors;
    }
    int cost(const Map &p,int m)const{
        int v=m==2?errors<false>(p):errors<true>(p);
        return std::min(v,24*n-v);
    }
};
struct Rng {
    std::mt19937 r;
    explicit Rng(int seed):r(seed){}
    int pick(int n){return r()%n;}
    double uniform(){return (r()+.5)/4294967296.;}
    Map fresh(){
        Map r;
        std::iota(r.begin(),r.end(),0);
        for(int i=29;i>0;--i)std::swap(r[i],r[pick(i+1)]);
        return r;
    }
    void edit(Map &q,int type){
        int i=pick(30),j=(i+pick(29)+1)%30;
        if(type==0){
            // Exchange the two appearances of a whole ordering assertion.
            for(int &v:q)v=code(dest(v),from(v));
        }else if(type<6){
            int a=pick(6),b=(a+pick(5)+1)%6;
            for(int &v:q){
                int s=from(v),t=dest(v);
                if(type<4){
                    if(s!=a&&s!=b)v=code(s,t==a?b:t==b?a:t);
                }else if(t!=a&&t!=b)v=code(s==a?b:s==b?a:s,t);
            }
        }else if(type<14){
            int a=from(q[i]),b=dest(q[i]);
            int rev=code(b,a);
            j=int(std::find(q.begin(),q.end(),rev)-q.begin());
            std::swap(q[i],q[j]);
        }else{
            std::swap(q[i],q[j]);
            if(type<20)std::swap(q[j],q[pick(30)]);
        }
    }
};
void write(int *out,int m,const Map &p,int e,int accepted){
    out[0]=m;
    std::copy(p.begin(),p.end(),out+1);
    out[31]=e;
    out[32]=accepted;
}
}

extern "C" int simulate(int n,const int *x,const int *y,const int *p,int mode,int *out){
    Input dev(x,y,n);
    Map q;
    std::copy(p,p+30,q.begin());
    return mode==2?dev.errors<false>(q,out):dev.errors<true>(q,out);
}

// Each restart can begin at a proposed layout or at a fresh draw.
// scheme -1 shares a fixed library between the policies.
// scheme 0 uses fresh random permutations. Positive schemes optimize.
extern "C" void fit_layout(int n,const int *x,const int *y,int seed,int scheme,
        int restarts,int steps,const int *proposals,int *output){
    Input dev(x,y,n);
    for(int m=2;m<=3;m++){
        Rng r(seed+(scheme==-1?0:719*m));
        for(int rep=0;rep<restarts;rep++){
            Map p=r.fresh();
            if(proposals)std::copy_n(proposals+30*((m-2)*restarts+rep),30,p.begin());
            int accepted=0;
            int best=dev.cost(p,m);
            int current=best;
            Map answer=p;
            for(int k=1;k<steps;k++){
                Map trial=p;
                if(scheme<=0)trial=r.fresh();
                else r.edit(trial,scheme==1?99:r.pick(100));
                int value=dev.cost(trial,m);
                if(value<best){best=value;answer=trial;}
                if(scheme<=0)continue;
                double ratio=double(k)/steps;
                double temperature=(scheme==1?3.2:4.5)*std::sqrt(n/16.)*std::exp(-3.6*ratio);
                if(value<=current||r.uniform()<std::exp((current-value)/temperature)){
                    current=value;
                    p=trial;
                    accepted++;
                }
            }
            write(output+33*((m-2)*restarts+rep),m,answer,best,accepted);
        }
    }
}
