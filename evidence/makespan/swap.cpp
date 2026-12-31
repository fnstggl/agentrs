// Calendar inference on noisy terminal prices. All incoming rows are paid.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>

namespace {
using Assignment = std::array<int32_t,24>;
struct Block {
    int n;
    int channel[10], value[10];
    int count(const Assignment& a, int mode) const {
        int available[8]={};
        int high=0;
        for(int t=0;t<n;t++) {
            int pair=a[channel[t]], j=pair/8, k=pair%8, d=value[t];
            int first=available[j], second=available[k];
            if(mode==1) {
                first=second=std::max(first,second)+2*d;
            } else {
                first+=d;
                second=std::max(first,second)+d;
            }
            available[j]=first;
            available[k]=second;
            high=std::max(high,second);
        }
        return high;
    }
};

struct Form {
    Block block[32];
    int n, mode;
    double y[32], penalty;
    uint32_t active[24];
    int64_t *cost;

    bool load(int size, int type, const int32_t *x, const double *t) {
        if(size<3 || size>32 || (type!=1 && type!=2)) return false;
        n=size;
        mode=type;
        std::fill(active,active+24,0);
        double sum=0;
        for(int i=0;i<n;i++) {
            auto& b=block[i];
            b.n=x[11*i];
            if(b.n<0 || b.n>10 || !std::isfinite(t[i])) return false;
            for(int j=0;j<b.n;j++) {
                int token=x[11*i+1+j];
                if(token<0 || token>=192) return false;
                int ch=b.channel[j]=token/8;
                b.value[j]=1+token%8;
                active[ch]|=uint32_t(1)<<i;
            }
            y[i]=t[i]*(t[0]<0?-1:1);
            sum+=y[i];
        }
        penalty=1;
        for(int i=0;i<n;i++) {
            y[i]-=sum/n;
            penalty+=y[i]*y[i];
        }
        return true;
    }
};

struct State {
    Assignment a;
    int counts[32];
    int sum=0,sq=0;
    double dot=0,loss=0;
    void evaluate(const Form& f,uint32_t subset) {
        // Form the scalar sums anew to avoid a history-dependent drift in ties.
        while(subset) {
            int i=__builtin_ctz(subset);
            subset&=subset-1;
            counts[i]=f.block[i].count(a,f.mode);
            f.cost[3]++;
        }
        f.cost[2]++;
        sum=0; sq=0; dot=0;
        for(int i=0;i<f.n;i++) {
            sum+=counts[i];
            sq+=counts[i]*counts[i];
            dot+=f.y[i]*counts[i];
        }
        double var=1.+sq-double(sum)*sum/f.n;
        loss=f.penalty-(dot+1)*(dot+1)/var;
    }
    void change(const Form& f,int i,int j,int replace) {
        if(i!=j) std::swap(a[i],a[j]);
        else a[i]=replace;
        evaluate(f,f.active[i]|f.active[j]);
    }
    void record(const Form& f,int32_t *out,double *val) const {
        std::copy(a.begin(),a.end(),out);
        std::copy(counts,counts+f.n,out+24);
        *val=loss;
    }
};
}

extern "C" int ms_search(int n,int mode,const int32_t *rows,const double *price,
        int chains,int steps,int passes,uint64_t seed,int32_t *programs,double *values,int64_t *cost) {
    if(chains<1 || chains>128 || steps<512 || steps>65536 || passes<0 || passes>8) return 1;
    Form f{};
    f.cost=cost;
    if(!f.load(n,mode,rows,price)) return 2;
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> left(0,23),right(0,22),machine(0,7),offset(0,6),method(0,9);
    auto pair=[](int i,int v) {return i*8+v+(v>=i);};
    std::uniform_real_distribution<double> chance(0.,1.);
    double factor=std::pow(.05/600.,1./(steps-1));
    for(int j=0;j<chains;j++) {
        State cur{};
        for(int i=0;i<24;i++) {
            int a=machine(rng), v=offset(rng);
            cur.a[i]=pair(a,v);
        }
        cur.evaluate(f,(n==32)?~uint32_t(0):(uint32_t(1)<<n)-1);
        State best=cur;
        auto save=[&](int stage) {
            int idx=j*4+stage;
            best.record(f,programs+idx*56,values+idx);
        };
        save(0);
        double T=600;
        for(int r=0;r<steps;r++,T*=factor) {
            int a=left(rng),b=right(rng),pick=method(rng),i=machine(rng),v=offset(rng);
            double u=chance(rng);
            b+=b>=a;
            int src=cur.a[a]/8,dst=cur.a[a]%8;
            int proposed=pair(i,v);
            if(pick>=4 && pick<=6) {
                if(i%2) proposed=pair(src,v);
                else proposed=8*(v+(v>=dst))+dst;
            }
            if(pick<7) b=a;
            else proposed=cur.a[b];
            cost[0]++;
            if(cur.a[a]==proposed) cost[1]++;
            else {
                State next=cur;
                next.change(f,a,b,proposed);
                if(next.loss<cur.loss || u<std::exp((cur.loss-next.loss)/T)) {
                    cur=next;
                    cost[4]++;
                    if(cur.loss<best.loss) best=cur;
                }
            }
            if(r==511) save(1);
        }
        save(2);
        for(int p=0;p<passes;p++) {
            State choice=best;
            for(int a=0;a<24;a++) for(int z=0;z<64;z++) {
                if(z/8==z%8 || best.a[a]==z) continue;
                State next=best;
                next.change(f,a,a,z);
                cost[5]++;
                if(next.loss<choice.loss) choice=next;
            }
            if(choice.loss>=best.loss-1.e-9) break;
            best=choice;
            cost[6]++;
        }
        save(3);
    }
    return 0;
}
