// Public assignment audit. Endpoint order encodes first*8+second.
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
namespace {
struct Jobs {
    int n,job[20],duration[20];
    void init(const int *row){
        n=*row;
        for(int i=0;i<n;i++){
            job[i]=row[i+1]>>3;
            duration[i]=(row[i+1]&7)+1;
        }
    }
    template<class Map> int total(const Map& map,bool handoff) const {
        int available[8]={};
        for(int i=0;i<n;++i){
            int x=map[job[i]],a=x>>3,b=x&7,h=duration[i];
            if(handoff){
                available[a]+=h;
                available[b]=h+std::max(available[a],available[b]);
            }else{
                available[b]=2*h+std::max(available[a],available[b]);
                available[a]=available[b];
            }
        }
        return *std::max_element(available,available+8);
    }
};
struct Point {
    std::array<int,24> labels{};
    std::array<int,32> span{};
    double loss=0;
};
}

extern "C" void predict_all(const uint8_t* rows,int cases,const int *jobs,int size,int mode,
                            int *output) {
    for(int j=0;j<size;j++){
        Jobs w;
        w.init(jobs+21*j);
        for(int i=0;i<cases;++i) output[j*cases+i]=w.total(rows+24*i,mode==2);
    }
}

extern "C" void replay(const int *orders,const double *prices,int n,int mode,
         int starts,int steps,int limit,int *states,double *error,int64_t *work){
    std::mt19937_64 random(911239+n);
    Jobs blocks[32];
    double y[32],avg=0;
    for(int i=0;i<n;++i){
        blocks[i].init(orders+21*i);
        y[i]=(prices[0]<0?-1:1)*prices[i];
        avg+=y[i];
    }
    double yy=1;
    for(int i=0;i<n;++i){
        y[i]-=avg/n;
        yy+=y[i]*y[i];
    }
    // Each ordered type pair has a history-independent affected list.
    int ids[24][24][32],len[24][24]={};
    for(int u=0;u<24;u++) for(int v=0;v<24;v++) for(int j=0;j<n;j++){
        const auto &w=blocks[j];
        for(int k=0;k<w.n;k++) if(w.job[k]==u||w.job[k]==v) {
            ids[u][v][len[u][v]++]=j;
            break;
        }
    }
    auto score=[&](Point p,int u,int v) {
        ++work[2];
        int count=(u<0)?n:len[u][v];
        work[3]+=count;
        for(int j=0;j<count;j++){
            int t=(u<0)?j:ids[u][v][j];
            p.span[t]=blocks[t].total(p.labels,mode==2);
        }
        int sum=0,ss=0;
        double cov=0.;
        for(int j=0;j<n;j++){
            int value=p.span[j];
            cov+=y[j]*value;
            ss+=value*value;
            sum+=value;
        }
        p.loss=yy-(cov+1)*(cov+1)/(1.+ss-double(sum)*sum/n);
        return p;
    };
    int pos=0;
    auto emit=[&](const Point& p){
        std::copy(p.labels.begin(),p.labels.end(),states+pos*56);
        std::copy(p.span.begin(),p.span.end(),states+pos*56+24);
        error[pos++]=p.loss;
    };
    auto sample=[&](int size){
        return std::uniform_int_distribution<int>(0,size-1)(random);
    };
    auto other=[](int machine,int index){
        return index<machine?index:index+1;
    };
    double rate=std::pow(.05/600.,1./(steps-1));
    for(int chain=0;chain<starts;chain++){
        Point base;
        for(int& k:base.labels){
            int a=sample(8);
            k=8*a+other(a,sample(7));
        }
        Point x=score(base,-1,-1),best=x;
        emit(best);
        double temp=600;
        for(int i=0;i<steps;i++,temp*=rate){
            int j=sample(24),second=other(j,sample(23));
            int variant=sample(10),a=sample(8),b=sample(7);
            double flip=std::uniform_real_distribution<double>(0,1)(random);
            int old=x.labels[j],p=old>>3,q=old&7;
            Point proposed=x;
            if(variant<4) proposed.labels[j]=8*a+other(a,b);
            else if(variant<7) proposed.labels[j]=(a&1)?8*p+other(p,b):8*other(q,b)+q;
            else std::swap(proposed.labels[j],proposed.labels[second]);
            ++work[0];
            if(old==proposed.labels[j]) ++work[1];
            else {
                proposed=score(proposed,j,variant<7?j:second);
                if(flip<std::exp(std::min(0.,(x.loss-proposed.loss)/temp))){
                    x=proposed;
                    ++work[4];
                    if(best.loss>x.loss) best=x;
                }
            }
            if(i==511) emit(best);
        }
        emit(best);
        for(int pass=0;pass<limit;pass++){
            Point beststep=best;
            for(int j=0;j<24;j++) for(int a=0;a<8;a++) for(int b=0;b<8;b++){
                if(a==b||best.labels[j]==a*8+b) continue;
                ++work[5];
                Point z=best;
                z.labels[j]=8*a+b;
                z=score(z,j,j);
                if(z.loss<beststep.loss) beststep=z;
            }
            if(beststep.loss>=best.loss-1.e-9) break;
            ++work[6];
            best=beststep;
        }
        emit(best);
    }
}
