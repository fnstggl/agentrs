// Propose layouts by warm starts from predicted two-key consequences.
#include "search.cpp"

namespace {
int effect(int x,int y,int mode){
    bool f=dest(x)==from(y),b=dest(y)==from(x);
    return f&&b?mode:int(f||b);
}
struct Score {
    // Offset the pair-independent term. Every valid layout has the same
    // number of the two kinds of connection.
    double value[30][30][4]{};
    explicit Score(const double* prob){
        for(int i=0;i<30;i++)for(int j=0;j<30;j++){
            const double *p=prob+4*(30*i+j),*q=prob+4*(30*j+i);
            for(int k=1;k<4;k++)
                value[i][j][k]=.5*(std::log(p[k]/p[0])+std::log(q[k]/q[0]));
        }
    }
    double total(const Map &p,int mode)const{
        double v=0;
        for(int i=0;i<30;i++)for(int j=0;j<i;j++)
            v+=value[i][j][effect(p[i],p[j],mode)];
        return v;
    }
    double change(const Map &p,int i,int j,int mode)const{
        double v=0;
        for(int k=0;k<30;k++)if(k!=i&&k!=j){
            int a=effect(p[i],p[k],mode),b=effect(p[j],p[k],mode);
            v+=value[i][k][b]-value[i][k][a]+value[j][k][a]-value[j][k][b];
        }
        return v;
    }
};
}
extern "C" int propose(const double* prob,int seed,int starts,int steps,int *output,double *log){
    Score score(prob);
    for(int m=2;m<=3;m++){
        Rng r(seed+(m-2)*81);
        for(int h=0;h<starts;h++){
            Map p=r.fresh(),best=p;
            double current=score.total(p,m),peak=current;
            *log++=current;
            for(int t=0;t<steps;t++){
                int i=r.pick(30),j=(i+1+r.pick(29))%30;
                double change=score.change(p,i,j,m);
                double temp=2.8*std::exp(-4.*t/steps);
                double u=r.uniform();
                if(change>=0||u<std::exp(change/temp)){
                    std::swap(p[i],p[j]);
                    current+=change;
                    if(current>peak+1.e-9){
                        peak=current;
                        best=p;
                    }
                }
            }
            if(std::abs(score.total(best,m)-peak)>1.e-6)return 1;
            *log++=peak;
            std::copy(best.begin(),best.end(),output);
            output+=30;
        }
    }
    return 0;
}
