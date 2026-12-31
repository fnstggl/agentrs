// Same frozen reference library. Carry ordinary squared losses of both signs.
#include "search.cpp"
extern "C" void create(int *p){
    Search r{mt19937(12007)};
    for(int j=0;j<2048;j++)for(int i:r.fresh())*p++=i;
}
extern "C" void extend(int n,const int *x,const int *y,const int *p,int *acc){
    Tape t{n,x,y};
    for(int i=0;i<2048;i++){
        Ref a;
        copy_n(p+i*8,8,a.begin());
        for(int k=0;k<2;k++){
            int norms=0;
            unsigned mask[10]{};
            for(int j=0;j<8;j++){
                mask[pairmap.left[a[j]]]|=1U<<j;
                mask[pairmap.right[a[j]]]|=1U<<j;
            }
            int dot=0;
            for(int off=0;off<t.n*12;off+=12){
                unsigned old=0,up=~0U,dn=0;
                int s=0;
                for(int j=off;j<off+12;j++){
                    unsigned m=mask[t.x[j]];
                    if(k){
                        const unsigned z=m|dn;
                        const unsigned eq=(((m&up)+up)^up)|m;
                        const unsigned hit=up&eq,miss=dn|~(up|eq);
                        s+=int(hit>>7&1)-int(miss>>7&1);
                        up=(hit<<1)|~(z|(miss<<1));
                        dn=(miss<<1)&z;
                    }else{
                        unsigned z=old|m;
                        old=z&~(z-((old<<1)|1));
                        s=__builtin_popcount(old);
                    }
                    norms+=s*s+t.y[j]*t.y[j];
                    dot+=s*t.y[j];
                }
            }
            int *b=acc+2*(k*2048+i);
            b[0]+=norms-2*dot;
            b[1]+=norms+2*dot;
        }
    }
}
