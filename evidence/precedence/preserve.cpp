// Matched swaps. The same proposal indices and uniforms under either objective.
#include "guide.cpp"
extern "C" int keep(int n,const int *x,const int *y,const double *prob,
    const int *initial,int starts,int steps,double weight,int *out,double *costs){
    Input dev(x,y,n);
    Score score(prob);
    for(int m=2;m<=3;++m)for(int j=0;j<starts;++j){
        Map p;
        std::copy_n(initial,30,p.begin());
        initial+=30;
        int paid=dev.cost(p,m),accepted=0;
        double relation=score.total(p,m);
        *costs++=paid;
        *costs++=relation;
        double current=paid-weight*relation;
        double best=current;
        Map winner=p;
        Rng r(142739+103*m+j);
        for(int t=1;t<steps;t++){
            int a=r.pick(30),b=(a+r.pick(29)+1)%30;
            double delta=score.change(p,a,b,m);
            double u=r.uniform();
            std::swap(p[a],p[b]);
            int v=dev.cost(p,m);
            double next=v-weight*(relation+delta);
            double temp=3.2*std::sqrt(n/16.)*std::exp(-3.6*t/steps);
            if(next<=current||u<std::exp((current-next)/temp)){
                current=next;
                relation+=delta;
                ++accepted;
                if(current<best-1.e-9){
                    winner=p;
                    best=current;
                }
            }else std::swap(p[a],p[b]);
        }
        int loss=dev.cost(winner,m);
        double quality=score.total(winner,m);
        if(std::abs(loss-weight*quality-best)>1.e-6)return 1;
        write(out,m,winner,loss,accepted);
        out+=33;
        *costs++=quality;
    }
    return 0;
}
