// Reuse the bit-parallel 8-frame evaluator and the same exchange move.
#include "search.cpp"

static inline int id(const Decode& p,int i,int mode){
    return p[i]+(mode==2 && i<12 ? 30 : 0);
}

static inline double prior(const Decode& p,int mode,const double* single,const double* pair){
    int edge[30];
    double score=0;
    for(int i=0;i<30;i++){
        edge[i]=id(p,i,mode);
        score+=single[edge[i]];
    }
    for(int k=0;k<24;k+=6) for(int j=0;j<6;j+=2){
        int a=60*edge[k+j], b=60*edge[k+(j+5)%6];
        int c=edge[k+6+j], d=edge[k+7+j];
        score+=.5*(pair[a+c]+pair[a+d]+pair[b+c]+pair[b+d]);
    }
    return score;
}

extern "C" void guide(const int *x,const int *y,const double *single,const double *pair,
                     int n,int mode,int chains,int period,int seed,double reward,
                     int *picks,int *work,double *priors){
    Examples data;
    for(int i=0;i<8*n;i++) data.add(i,x[i],y[i]^y[0]);
    int words=(n+7)/8;
    Random rnd{uint64_t(seed)*0x94d049bb133111ebULL};
    for(int j=0;j<chains;j++){
        Decode p{};
        std::iota(p.begin(),p.end(),0);
        rnd.permute(p);
        double heat=std::sqrt(n/16.)*(1.6+.40*(j%5));
        double ratio=std::pow(.05/heat,1./period);
        double wt=j%8 ? reward : 0; // reserve unassisted chains
        int loss=data.loss(mode,p,words);
        double affinity=prior(p,mode,single,pair);
        int best=loss,changes=0,accept=0;
        double high=affinity;
        Decode answer=p;
        for(int t=1;t<period;t++){
            int a=rnd.pick(30),b=rnd.pick(29);
            if(b>=a)b++;
            std::swap(p[a],p[b]);
            int value=data.loss(mode,p,words);
            double score=prior(p,mode,single,pair);
            double delta=value-loss-wt*(score-affinity);
            if(value<best || (value==best && score>high)){
                best=value;high=score;answer=p;changes++;
            }
            if(delta<=0 || rnd.next()<4294967296.*std::exp(-delta/heat)){
                accept++;
                loss=value;
                affinity=score;
            }else std::swap(p[a],p[b]);
            heat*=ratio;
        }
        std::copy(answer.begin(),answer.end(),picks+30*j);
        work[3*j]=best;
        work[3*j+1]=changes;
        work[3*j+2]=accept;
        priors[j]=high;
    }
}
