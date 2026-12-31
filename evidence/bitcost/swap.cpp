// Exchange inference on noisy block prices. All incoming rows are paid.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>

namespace {
using Assignment = std::array<int32_t,36>;
struct Block {
    int n;
    int channel[10], value[10];
    uint64_t contains;
    int count(const Assignment& a, int mode) const {
        int last[6]={}, before[6]={};
        int z=n;
        for(int t=0;t<n;t++) {
            int g=a[channel[t]], x=value[t];
            int d=x-last[g];
            if(mode==2) d+=before[g]-last[g];
            unsigned m=static_cast<unsigned>(std::abs(d));
            if(m) z+=2*(32-__builtin_clz(m));
            before[g]=last[g];
            last[g]=x;
        }
        return z;
    }
};

struct Form {
    Block block[32];
    int n, mode;
    double y[32], penalty;
    uint32_t active[36];
    int64_t *cost;

    bool load(int size, int type, const int32_t *x, const double *t) {
        if(size<4 || size>32 || (type!=1 && type!=2)) return false;
        n=size;
        mode=type;
        std::fill(active,active+36,0);
        double sum=0;
        for(int i=0;i<n;i++) {
            auto& b=block[i];
            b.n=x[11*i];
            b.contains=0;
            if(b.n<0 || b.n>10 || !std::isfinite(t[i])) return false;
            for(int j=0;j<b.n;j++) {
                int token=x[11*i+1+j];
                if(token<0 || token>=576) return false;
                int ch=b.channel[j]=token/16;
                b.value[j]=token%16;
                b.contains|=uint64_t(1)<<ch;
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
    void change(const Form& f,int i,int j) {
        std::swap(a[i],a[j]);
        evaluate(f,f.active[i]|f.active[j]);
    }
    void record(const Form& f,int32_t *out,double *val) const {
        std::copy(a.begin(),a.end(),out);
        std::copy(counts,counts+f.n,out+36);
        *val=loss;
    }
};
}

extern "C" int bc_search(int n,int mode,const int32_t *rows,const double *price,
        int chains,int steps,int passes,uint64_t seed,int32_t *programs,double *values,int64_t *cost) {
    if(chains<1 || chains>128 || steps<512 || steps>65536 || passes<0 || passes>8) return 1;
    Form f{};
    f.cost=cost;
    if(!f.load(n,mode,rows,price)) return 2;
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> left(0,35),right(0,34);
    std::uniform_real_distribution<double> chance(0.,1.);
    double factor=std::pow(.08/160.,1./(steps-1));
    for(int j=0;j<chains;j++) {
        State cur{};
        for(int i=0;i<36;i++) cur.a[i]=i/6;
        std::shuffle(cur.a.begin(),cur.a.end(),rng);
        cur.evaluate(f,(n==32)?~uint32_t(0):(uint32_t(1)<<n)-1);
        State best=cur;
        auto save=[&](int stage) {
            int idx=j*4+stage;
            best.record(f,programs+idx*68,values+idx);
        };
        save(0);
        double T=160;
        for(int r=0;r<steps;r++,T*=factor) {
            int a=left(rng),b=right(rng);
            b+=b>=a;
            cost[0]++;
            if(cur.a[a]==cur.a[b]) cost[1]++;
            else {
                State next=cur;
                next.change(f,a,b);
                double u=chance(rng);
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
            for(int a=0;a<36;a++) for(int b=a+1;b<36;b++) {
                if(best.a[a]==best.a[b]) continue;
                State next=best;
                next.change(f,a,b);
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
