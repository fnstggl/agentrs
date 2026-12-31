// Independent scalar bookkeeping for simultaneous recorded price profiles.
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
namespace {
struct Tape {
    int n,slot[24],value[24];
    Tape()=default;
    void set(const int* row) {
        n=row[0];
        for(int j=0;j<n;++j) slot[j]=row[1+j]>>4,value[j]=row[1+j]&15;
    }
    template<class Map> int price(const Map& group,bool second) const{
        int last[6]={},velocity[6]={};
        int count=0;
        for(int j=0;j<n;++j){
            int c=group[slot[j]];
            int d=value[j]-last[c];
            int r=d-(second?velocity[c]:0);
            int x=r>=0?1+2*r:-2*r;
            count+=1+2*((x>=2)+(x>=4)+(x>=8)+(x>=16)+(x>=32));
            last[c]=value[j];
            velocity[c]=d;
        }
        return count;
    }
};
struct Proposal {
    std::array<int,36> labels{};
    std::array<int,32> predictions{};
    double val=0;
};
}
extern "C" void price_batch(const uint8_t* rows,int cases,const int *words,int size,int mode,
                            int *output) {
    for(int j=0;j<size;j++) {
        Tape w;
        w.set(words+25*j);
        for(int i=0;i<cases;++i) output[j*cases+i]=w.price(rows+36*i,mode==2);
    }
}
extern "C" void anneal(const int *words,const double *prices,int n,int mode,
         int starts,int steps,int limit,int *states,double *error,int64_t *work) {
    std::mt19937_64 g(556219+n);
    Tape blocks[32];
    double y[32],avg=0;
    for(int i=0;i<n;i++){
        blocks[i].set(words+25*i);
        y[i]=(prices[0]<0?-1:1)*prices[i];
        avg+=y[i];
    }
    double yy=1;
    for(int i=0;i<n;++i){
        y[i]-=avg/n;
        yy+=y[i]*y[i];
    }
    // Store the changed-row lists by pair, independently of the fitted assignment.
    int affected[36][36][32],used[36][36]={};
    for(int p=0;p<36;p++) for(int q=0;q<36;q++) for(int i=0;i<n;++i){
        const Tape&w=blocks[i];
        bool hit=p==q;
        for(int j=0;j<w.n;++j) hit|=w.slot[j]==p||w.slot[j]==q;
        if(hit) affected[p][q][used[p][q]++]=i;
    }
    auto tested=[&](Proposal v,int p,int q) {
        std::swap(v.labels[p],v.labels[q]);
        work[2]++;
        work[3]+=used[p][q];
        for(int j=0;j<used[p][q];++j) {
            int i=affected[p][q][j];
            v.predictions[i]=blocks[i].price(v.labels,mode==2);
        }
        int sum=0,sq=0;
        double xy=0.;
        for(int i=0;i<n;++i){
            int value=v.predictions[i];
            xy+=value*y[i];
            sum+=value;
            sq+=value*value;
        }
        v.val=yy-((xy+1)*(xy+1))/(1.+sq-double(sum)*sum/n);
        return v;
    };
    int pos=0;
    auto emit=[&](const Proposal& p){
        std::copy(p.labels.begin(),p.labels.end(),states+pos*68);
        std::copy(p.predictions.begin(),p.predictions.end(),states+pos*68+36);
        error[pos++]=p.val;
    };
    std::uniform_int_distribution<int> lhs(0,35),rhs(0,34);
    std::uniform_real_distribution<double> coin(0,1);
    double rate=std::pow(.08/160.,1./(steps-1));
    for(int a=0;a<starts;a++){
        Proposal base;
        for(int j=0;j<36;j++) base.labels[j]=j/6;
        std::shuffle(base.labels.begin(),base.labels.end(),g);
        Proposal x=tested(base,0,0),best=x;
        emit(x);
        double temp=160;
        for(int i=0;i<steps;++i){
            int p=lhs(g),q=rhs(g);
            if(q>=p) ++q;
            ++work[0];
            if(x.labels[p]!=x.labels[q]){
                Proposal z=tested(x,p,q);
                double u=coin(g);
                if(u<std::exp(std::min(0.,(x.val-z.val)/temp))){
                    ++work[4];
                    x=z;
                    if(best.val>x.val) best=x;
                }
            }else ++work[1];
            temp*=rate;
            if(i==511) emit(best);
        }
        emit(best);
        for(int j=0;j<limit;++j){
            Proposal next=best;
            for(int p=0;p<35;p++)for(int q=p+1;q<36;++q){
                if(best.labels[p]==best.labels[q]) continue;
                ++work[5];
                Proposal z=tested(best,p,q);
                if(z.val<next.val) next=z;
            }
            if(next.val>=best.val-1.e-9) break;
            ++work[6];
            best=next;
        }
        emit(best);
    }
}
