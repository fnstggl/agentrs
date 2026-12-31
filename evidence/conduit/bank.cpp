// Expose conventional complete proposals before any learned preferences are applied.
#include "review/design.cpp"

extern "C" void sample_bank(int n,const int *x,const int *y,int mode,int type,int *out,
                            int *errors,int *nwin,long long *counters,int *path) {
    using namespace routes;
    Puzzle p(n,x,y);
    p.rng.s^=0x166133ULL*n;
    // Same timing assumption for free and conditional construction.
    p.pos.clear();p.neg.clear();
    p.staged=mode==2;
    p.c.mode=mode;
    for(int i=0;i<8*n;i++){
        if(p.staged && i%8==0)continue;
        Pair t{p.staged?U(x[i-1]):0u,U(x[i])};
        if(y[i]^p.flip)p.pos.push_back(t);
        else if(count(t.bits())>=5 && count(t.b)>=(p.staged?3:5) &&
                (!p.staged||count(t.a)>=2))p.neg.push_back(t);
    }
    reverse(p.neg.begin(),p.neg.end());
    p.c.negatives=p.neg.size();
    if(type!=0)p.extract();
    Solve s(p);
    if(type==2){
        s.search(384,24000);
        if(p.c.errors>0)s.search(160,64000);
    }else s.search(64,8192);
    *nwin=s.center();
    for(int i=0;i<int(s.finals.size());i++){
        s.assignment(s.finals[i].b,out+30*i);
        errors[i]=s.finals[i].err;
    }
    for(int j=0;j<int(p.known.size());j++){
        path[2*j]=p.known[j].a;
        path[2*j+1]=p.known[j].b;
    }
    __builtin_memcpy(counters,&p.c,sizeof(p.c));
}
