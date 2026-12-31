// External trajectory reconstruction. No experiment code dependencies.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>
using namespace std;
namespace {
constexpr int D=86;
using Graph=array<int,D>;
using Row=array<int,5>;
struct Screen {
    Row current{}, older{};
    inline int step(const int* spec,int w) {
        Row next;
        int law=spec[0], preset=law==1 ? 0 : w/1024;
        const int *fields=spec+1+10*preset;
        int result=0;
        for(int j=0;j<5;j++){
            int slot=law ? fields[j] : j;
            int signal=w>>(5+slot)&1;
            int height=signal*8;
            if(law>=2){
                int rate=fields[5+j], prior=current[j];
                if(law==3)prior=(prior+older[spec[81+j]]+1)>>1;
                height=2*rate*signal+(4*prior-rate*prior+2)/4;
            }
            next[j]=height;
            if(w>>j&1) result+=height;
        }
        older=current;
        current=next;
        return result;
    }
};
struct Draw {
    uint64_t state;
    uint32_t bit(){
        state^=state<<13;
        state^=state>>7;
        state^=state<<17;
        return uint32_t(state>>32);
    }
    int number(int m){return int((uint64_t(bit())*m)>>32);}
};
struct Counts{
    int total=0,squares=0;
    double inner=0.;
    void delta(const Counts& after,const Counts& before){
        total+=after.total-before.total;
        squares+=after.squares-before.squares;
        inner+=after.inner-before.inner;
    }
};
struct Evidence {
    const int* w;
    const double* y;
    int n;
    array<vector<int>,9> rows;
    double cy=0.,squared=0.;
    Evidence(int n_,const int* a,const double* b):w(a),y(b),n(n_){
        for(int i=0;i<n;i++){
            int mask=256;
            for(int j=0;j<6;j++){
                int t=6*i+j;
                cy+=y[t];squared+=y[t]*y[t];mask|=1<<(w[t]>>10);
            }
            for(int p=0;p<9;p++)if(mask>>p&1)rows[p].push_back(i);
        }
    }
    Counts get(const Graph& a,int i) const {
        Counts c;
        Screen r;
        for(int t=6*i;t<6*i+6;t++){
            int z=r.step(a.data(),w[t]);
            c.total+=z;c.squares+=z*z;c.inner+=z*y[t];
        }
        return c;
    }
    double objective(Counts c) const {
        double m=6*n+.35;
        double zz=c.squares-c.total*double(c.total)/m;
        double xy=c.inner-c.total*cy/m;
        double slope=xy/max(zz,1.e-10);
        double first=max(.85,min(slope,1.15)),second=min(-.85,max(-1.15,slope));
        auto term=[&](double f){return f*(zz*f-2*xy);};
        return squared-cy*cy/m+min(term(first),term(second));
    }
};
int amend(Graph& a,int operation,int type) {
    int size=(a[0]==2?2:5);
    int t=operation%size;
    operation/=size;
    int k=operation%4;
    operation/=4;
    int j=operation%5;
    k+=k>=j;
    int p=operation/5;
    int u=1+10*p;
    if(type!=1)swap(a[u+j],a[u+k]);
    if(type==0)return p;
    if(t<2){
        int &r=a[u+5+j];
        r+=(t+1);if(r>3)r-=3;
        return p;
    }
    int &r=a[81+j];
    for(int h=0;h<t-1;h++){
        r=(r+1)%5;
        if(r==j)r=(r+1)%5;
    }
    return 8;
}
}
extern "C" void many(int count,int n,int length,const int* bank,const int* x,int* z){
    for(int i=0;i<count;i++)for(int b=0;b<n;b++){
        Screen c;
        for(int t=0;t<length;t++)*z++=c.step(bank+i*D,x[b*length+t]);
    }
}
extern "C" void readback(int n,const int* x,const double* y,const int* start,
                          const double* advice,int* paths,int* endpoints,double* values){
    Evidence tape(n,x,y);
    int size=(start[0]==2?320:800);
    for(int k=0;k<12;k++){
        Draw rng{0x59a91f02eb7d3142ULL+1748*k+91*n};
        Graph active,opt;
        copy_n(start,D,active.begin());opt=active;
        array<Counts,32> cache,trial;
        Counts paid;
        for(int i=0;i<n;i++){
            cache[i]=tape.get(active,i);
            paid.delta(cache[i],Counts{});
        }
        int best=0,work=n,accepted=0;
        double loss=tape.objective(paid), low=loss;
        for(int t=1;t<=1600;t++){
            int j=rng.number(size);
            int weight=rng.bit()>>31;
            for(int i=0;i<15;i++){
                int v=rng.number(size);
                if(weight && advice[v]>advice[j])j=v;
            }
            int style=rng.bit()>>30;
            Graph q=active;
            int idx=amend(q,j,style);
            Counts next=paid;
            for(int i:tape.rows[idx]){
                trial[i]=tape.get(q,i);
                next.delta(trial[i],cache[i]);
                work++;
            }
            double nl=tape.objective(next);
            double h=(4.5*n/16)*exp(-3.5*t/1600)+.1;
            double random=ldexp(rng.bit()+.5,-32);
            int take=nl<=loss || random<exp((loss-nl)/h);
            if(take){
                accepted++;loss=nl;paid=next;active=q;
                for(int i:tape.rows[idx])cache[i]=trial[i];
                if(loss<low){low=loss;best=t;opt=active;}
            }
            *paths++=(j<<4)|(style<<2)|(weight<<1)|take;
        }
        endpoints=copy(opt.begin(),opt.end(),endpoints);
        *values++=low;*values++=best;*values++=1601;*values++=accepted;*values++=work;
    }
}
