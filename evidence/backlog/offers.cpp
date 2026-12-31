// A candidate assigns each denied write to zero, its own slot or the next older one.
// All inference below uses only already observed (request, response) pairs.
#include <algorithm>
#include <array>
#include <cmath>
using namespace std;
namespace {
using Gain=array<int,14>;
using Rule=array<int,3>;
struct Logs {
    double a[17];
    Logs(){for(int i=-8;i<=8;++i)a[8+i]=log(1+.1*i);}
} const rates;
using D=array<double,14>;
struct Moments {
    D c[14]{},rhs{};
    void observe(const Rule &s,int label){
        for(int i=0;i<3;i++)if(s[i]){
            int a=abs(s[i]);
            int f=(s[i]>0?1:-1)*(i?1:2);
            rhs[a]+=f*label;
            for(int j=0;j<3;j++)if(s[j])
                c[a][abs(s[j])]+=f*(s[j]>0?1:-1)*(j?1:2);
        }
    }
};
Gain project(const Moments &a,const Moments &b){
    // Cholesky of positive definite normal matrix, ignoring type zero.
    D l[14],v{};
    for(int i=1;i<14;i++){
        double r=10*(a.rhs[i]+b.rhs[i]);
        for(int j=1;j<=i;j++){
            double s=a.c[i][j]+b.c[i][j];
            for(int k=1;k<j;k++)s-=l[i][k]*l[j][k];
            if(j<i){
                l[i][j]=s/l[j][j];
                r-=l[i][j]*v[j];
            }else l[i][i]=sqrt(s+(i==1?25.:40.));
        }
        v[i]=r/l[i][i];
    }
    Gain g{};
    for(int i=13;i>=1;i--){
        for(int j=i+1;j<14;j++)v[i]-=v[j]*l[j][i];
        v[i]/=l[i][i];
        g[i]=clamp(int(round(v[i])),-2,2);
    }
    return g;
}
Rule routing(int j,int m){
    Rule r{};
    for(int i=m-1;i>=0;i--){
        int count=i==m-1?2:3;
        int k=j%count;
        r[i]=k==0?0:i+k;
        j/=count;
    }
    return r;
}
inline void advance(Rule &s,int a,int y,Rule r,int m){
    int src[4]={0,s[0],s[1],s[2]};
    if(y==1)s={a,src[1],m==3?src[2]:0};
    else s={src[r[0]],src[r[1]],src[r[2]]};
}
inline int value(const Rule &s,const Gain &g){
    int total=0;
    for(int i=0;i<3;i++)total+=(i?1:2)*(s[i]>0?g[s[i]]:-g[-s[i]]);
    return total;
}
void derive(int m,int n,const int *x,const int *y,int k,double *out){
    Rule r=routing(k,m);
    Rule path[384];
    Moments a[2],zero{};
    int accepted=0,conflicts=0,repeated=0;
    for(int i=0;i<n;i++){
        Rule state{};
        for(int t=12*i;t<12*i+12;t++){
            path[t]=state;
            int d=(x[t]&1)?1:-1;
            a[i%2].observe(state,d*y[t]);
            accepted+=y[t]==1;
            if(t%12)repeated+=(x[t]/2==x[t-1]/2);
            if(state[0]&&state[0]==-state[1])conflicts++;
            advance(state,d*(x[t]/2),y[t],r,m);
        }
    }
    Gain all=project(a[0],a[1]),half[2]={project(a[1],zero),project(a[0],zero)};
    int energy=0,tot=0,fall=0,impact=0,first=0;
    double pos=0,neg=0,other=0,persist=0;
    for(int t=0;t<12*n;t++){
        int v=value(path[t],all);
        int d=((x[t]&1)?1:-1)*y[t];
        double q=rates.a[8+d*v];
        pos+=q;
        neg+=rates.a[8-d*v];
        other+=rates.a[8+d*value(path[t],half[t/12%2])];
        energy+=v*v;
        tot+=abs(v);
        if(t%12 && y[t-1]<0){
            fall++;
            persist+=q;
            int u=value(path[t-1],all);
            impact+=abs(v-u);
            first+=u!=v;
        }
    }
    int norm=0,count=0,stable=0;
    for(int i=0;i<14;i++){
        out[i]=all[i];
        norm+=all[i]*all[i];
        count+=all[i]!=0;
        stable+=half[0][i]*half[1][i];
    }
    double denom=12*n,deny=max(fall,1);
    int clear=0,stay=0;
    for(int i=0;i<m;i++){clear+=r[i]==0;stay+=r[i]==i+1;}
    double f[]={max(pos,neg)/denom,other/denom,persist/deny,tot/denom,energy/denom,
                impact/deny,first/deny,norm/13.,count/13.,stable/13.,conflicts/denom,
                accepted/denom,fall/denom,double(n),repeated/denom,
                double(stay)/m,double(clear)/m,r[0]==1?1.:0.,neg>pos?-1.:1.};
    copy_n(f,19,out+14);
}
}
extern "C" void propose(int m,int n,int size,const int *x,const int *y,double *out){
    for(int i=0;i<size;i++){
        for(int k=0;k<(m==3?18:6);k++){
            derive(m,n,x,y,k,out);
            out+=33;
        }
        x+=12*n;y+=12*n;
    }
}
// Evaluate frozen proposals only on subsequent purchases. The current outcome
// is consumed after computing all inputs for that time's prediction.
extern "C" void credit(int size,const int *x,const int *y,const double *offers,
                       double *out){
    for(int i=0;i<size;i++){
        for(int k=0;k<6;k++){
            Rule r=routing(k,2);
            Gain gains;
            copy_n(offers,14,gains.begin());
            int h=int(offers[32]);
            double ll=0;
            for(int j=0;j<96;j+=12){
                Rule state{};
                for(int t=j;t<j+12;t++){
                    int d=(x[t]&1)?1:-1;
                    int forecast=value(state,gains)*d*h;
                    ll+=rates.a[8+y[t]*forecast];
                    advance(state,d*(x[t]/2),y[t],r,2);
                }
            }
            *out++=ll/96;
            offers+=33;
        }
        x+=96;y+=96;
    }
}
