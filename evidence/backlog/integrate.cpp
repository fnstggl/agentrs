// Log evidence with all other signed loads fixed at their original fit.
// Exact marginalization on one-type purchases. Interactions on mixed
// purchases use the sum of single-coordinate likelihood corrections.
#include "offers.cpp"
namespace {
double integrated(int m,int n,const int*x,const int*y,int j,const double*row){
    Rule r=routing(j,m),s{};
    Gain gains;
    copy_n(row,14,gains.begin());
    double answer=0,delta[14][4]{};
    constexpr int choice[]={-2,-1,1,2};
    for(int t=0;t<12*n;t++){
        if(t%12==0)s={};
        int d=(x[t]&1)?1:-1;
        int v=value(s,gains);
        int dir=d*y[t];
        double score=rates.a[8+dir*v];
        answer+=score;
        for(int i=0;i<m;i++)if(s[i]){
            int k=abs(s[i]);
            bool prior=false;
            int co=0;
            for(int a=0;a<m;a++)if(abs(s[a])==k){
                prior|=a<i;
                co+=(s[a]>0?1:-1)*(a?1:2);
            }
            if(prior||!co)continue;
            for(int b=0;b<4;b++)
                delta[k][b]+=rates.a[8+dir*(v+co*(choice[b]-gains[k]))]-score;
        }
        advance(s,d*(x[t]/2),y[t],r,m);
    }
    for(int k=1;k<14;k++){
        auto &q=delta[k];
        double a;
        double high=k==1?max(q[0],q[3]):*max_element(q,q+4);
        for(double &v:q)v-=high;
        if(k==1)a=(exp(q[0])+exp(q[3]))/2;
        else a=(exp(q[0])+exp(q[1])+exp(q[2])+exp(q[3]))/4;
        answer+=high+log(a);
    }
    return answer;
}
}
extern "C" void combine(int m,int n,int B,const int*x,const int*y,const double*bank,double*out){
    for(int i=0;i<B;i++,x+=n*12,y+=n*12)
        for(int j=0;j<(m==2?6:18);j++,bank+=33)
            *out++=integrated(m,n,x,y,j,bank);
}
