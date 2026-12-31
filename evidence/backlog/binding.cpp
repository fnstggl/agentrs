// Reuse only the public prefix executor and discrete log table.
#include "offers.cpp"

namespace {
void covariates(int m,int n,const int*x,const int*y,int j,const double*seed,double*out){
    Rule r=routing(j,m),state{};
    Gain gains;
    copy_n(seed,14,gains.begin());
    constexpr int choices[]={-2,-1,1,2};
    double raw[14][4]{};
    int information[14]{},mixture[14]{};
    for(int t=0;t<n*12;t++){
        if(t%12==0)state={};
        int d=(x[t]&1)?1:-1;
        int co[14]={};
        for(int l=0;l<m;l++)if(state[l])
            co[abs(state[l])]+=(state[l]>0?1:-1)*(l?1:2);
        int v=value(state,gains);
        int active=0;
        for(int k=1;k<14;k++)active+=co[k]!=0;
        for(int k=1;k<14;k++)if(co[k]){
            information[k]+=co[k]*co[k];
            mixture[k]+=active>1;
            for(int b=0;b<4;b++){
                int f=v+(choices[b]-gains[k])*co[k];
                raw[k][b]+=rates.a[8+d*y[t]*f];
            }
        }
        advance(state,d*(x[t]/2),y[t],r,m);
    }
    for(int k=1;k<14;k++){
        double z=0;
        for(int b=0;b<4;b++){
            out[b]=(k==1&&(b==1||b==2))?0:exp(raw[k][b]);
            z+=out[b];
        }
        for(int b=0;b<4;b++)out[b]/=z;
        out[4]=.5*gains[k];
        out[5]=sqrt(information[k]*.01);
        out[6]=mixture[k]*.05;
        out[7]=k==1;
        out+=8;
    }
}
}
extern "C" void evidence(int m,int n,int B,const int*x,const int*y,const double*seed,double*out){
    for(int i=0;i<B;i++){
        for(int j=0;j<(m==2?6:18);j++,out+=13*8,seed+=33)
            covariates(m,n,x,y,j,seed,out);
        x+=n*12;y+=n*12;
    }
}
// One row is the linear forecast before that time's response.
extern "C" void design(int B,const int*x,const int*y,double*out){
    for(int i=0;i<B;i++,x+=96,y+=96){
        for(int j=0;j<6;j++){
            Rule r=routing(j,2),s{};
            for(int t=0;t<96;t++,out+=13){
                if(t%12==0)s={};
                int d=(x[t]&1)?1:-1;
                for(int l=0;l<2;l++)if(s[l])
                    out[abs(s[l])-1]+=d*(s[l]>0?1:-1)*(l?1:2);
                advance(s,d*(x[t]/2),y[t],r,2);
            }
        }
    }
}
