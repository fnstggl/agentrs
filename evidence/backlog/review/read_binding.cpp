// Reuse the independent signed handoff and normal-equation reader.
#include "read_queue.cpp"
extern "C" void covariates(int count,int width,int n,const int *arcs,const int *x,const int *y,
                            const double *seed,double *out){
    const int pool[]={-2,-1,1,2};
    const int rules=width==2?6:18;
    for(int i=0;i<count;i++,x+=12*n,y+=12*n){
        for(int h=0;h<rules;h++,seed+=33){
            Row r[384]{};
            build(width,arcs+h*width,n,x,y,r);
            Fit g{};
            for(int j=1;j<14;j++)g[j]=int(seed[j]);
            int length[14]={},mixed[14]={};
            double u[14][4]={};
            for(int t=0;t<n*12;t++){
                const auto& row=r[t];
                const int joint=row.score(g);
                int active=0;
                for(int j=0;j<row.n;j++)active+=row.c[row.id[j]]!=0;
                for(int j=0;j<row.n;j++){
                    int type=row.id[j];
                    int f=row.c[type];
                    if(!f)continue;
                    int base=joint-f*g[type];
                    length[type]+=f*f;
                    mixed[type]+=active>1;
                    for(int b=0;b<4;b++)u[type][b]+=fee[8+row.sign*row.y*(base+f*pool[b])];
                }
            }
            for(int k=1;k<=13;k++){
                double den=0;
                for(int b=0;b<4;b++){
                    u[k][b]=(k==1 && abs(pool[b])==1)?0:exp(u[k][b]);
                    den+=u[k][b];
                }
                for(auto v:u[k])*out++=v/den;
                *out++=g[k]*.5;
                *out++=sqrt(.01*length[k]);
                *out++=mixed[k]*.05;
                *out++=k==1;
            }
        }
    }
}
extern "C" void credits(int count,const int *arcs,const int *x,const int *y,double *out) {
    for(int i=0;i<count;i++,x+=96,y+=96){
        for(int h=0;h<6;h++){
            Row r[96]{};
            build(2,arcs+h*2,8,x,y,r);
            for(auto& row:r)for(int j=1;j<14;j++)*out++=row.c[j]*row.sign;
        }
    }
}
