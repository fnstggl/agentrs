#include <array>
#include <vector>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <random>
#include <numeric>
using namespace std;
constexpr int B=14;
constexpr int digit[]={-2,-1,1,2};
using Counts=array<double,4>;
using Beta=array<int,B>;
struct Tape {int pattern[32][12]{};};
using Paid=array<Counts,B>;
struct Fate {
    double mass=0, p[14][4]{};
};
int type(int w){return !w||w==1?0:1+(w-2)%13;}
void field(double &a,double &b,double &c,bool mode,int outcome,int load){
    if(outcome>0){c=b;b=a;a=load;}
    else if(mode){a=b;b=c;c=0;}
}
template<class R>
Tape purchase(R &g,const Beta &beta,bool undo,int n){
    Tape t{};
    for(int j=0;j<n;++j){
        double a=0,b=0,c=0;
        int k=type(j),d=j==1?-1:1;
        for(int i=0;i<12;++i){
            int y=uniform_int_distribution<int>(0,19)(g)<10+d*(2*a+b+c)?1:-1;
            field(a,b,c,undo,y,d*beta[k]);t.pattern[j][i]=y;
        }
    }
    return t;
}
Fate law(const Tape &t,bool mode,int n){
    Fate f{};
    f.mass=1;
    for(int i=1;i<14;++i){
        double sum=0;
        for(int j=0;j<4;++j){
            if(i==1&&abs(digit[j])==1)continue;
            double w=1;
            for(int k=i+1;k<n;k+=13){
                double a=0,b=0,c=0;
                for(int y:t.pattern[k]){
                    w*=(10+y*(2*a+b+c))/10.;
                    field(a,b,c,mode,y,digit[j]);
                }
            }
            sum+=w;f.p[i][j]=w;
        }
        for(double &v:f.p[i])v/=sum;
        f.mass*=sum/(i==1?2:4);
    }
    return f;
}
struct Exposure {
    int type[14]{};
    int truth=0,obs=0;
};
struct Result {
    double signed16=0,mag16=0,direct=0;
};
int median(const double *p){
    double q=0;
    for(int i=0;i<4;++i){q+=p[i];if(q>=.5)return digit[i];}return 2;
}
template<class R>
Result inspect(R &g,bool undo){
    Beta beta{};
    beta[1]=uniform_int_distribution<int>(0,1)(g)?2:-2;
    for(int k=2;k<14;++k)beta[k]=digit[uniform_int_distribution<int>(0,3)(g)];
    auto tape=purchase(g,beta,undo,32);
    Fate p=law(tape,undo,16);
    auto h=law(tape,0,32),u=law(tape,1,32);
    auto pick=h.mass>u.mass?h:u;bool choose=h.mass<=u.mass;
    Beta estimate{};
    for(int i=1;i<14;++i) estimate[i]=median(pick.p[i]);
    double a=0,b=0,c=0;
    int ha[3]{};
    Exposure seen[24];
    Result result;
    for(int i=0;i<24;++i){
        int x=uniform_int_distribution<int>(0,27)(g),d=(x%2)*2-1;
        auto &station=seen[i];
        for(int j=0;j<3;++j){
            int s=ha[j];
            station.type[abs(s)]+=(s<0?-1:1)*(j==0?2:1);
        }
        for(int k=0;k<14;++k)station.truth+=station.type[k]*beta[k];
        result.direct+=abs(station.truth-2*a-b-c);
        int y=uniform_int_distribution<int>(0,19)(g)<10+d*station.truth?1:-1;
        station.obs=y*d;
        field(a,b,c,choose,y,d*estimate[x/2]);
        if(y>0){ha[2]=ha[1];ha[1]=ha[0];ha[0]=d*(x/2);}
        else if(undo){ha[0]=ha[1];ha[1]=ha[2];ha[2]=0;}
        int unknown[3]{},m=0;
        for(int k=2;k<14;++k)if(station.type[k])unknown[m++]=k;
        if(!m)continue;
        int count=1<<(2*m);
        int delta[3][64]{};
        double w[64],mass[17]{},mag[9]{},total=0;
        fill_n(w,count,1.);
        for(int j=0;j<m;++j){
            int k=unknown[j];
            for(int l=0;l<count;++l){
                int idx=(l>>(2*j))&3;
                delta[j][l]=digit[idx]-beta[k];
                w[l]*=p.p[k][idx];
            }
        }
        for(int t=0;t<i;++t){
            auto &e=seen[t];
            int v[3]{};
            for(int r=0;r<m;++r)v[r]=e.type[unknown[r]];
            if(!v[0]&&!v[1]&&!v[2])continue;
            for(int l=0;l<count;++l){
                int diff=v[0]*delta[0][l]+v[1]*delta[1][l]+v[2]*delta[2][l];
                w[l]*=10+e.obs*(e.truth+diff);
            }
        }
        for(int l=0;l<count;++l){
            int z=station.truth;
            for(int j=0;j<m;++j)z+=station.type[unknown[j]]*delta[j][l];
            mass[8+z]+=w[l];mag[abs(z)]+=w[l];total+=w[l];
        }
        double s=0;
        for(auto v:mass){s+=v;result.signed16+=min(s,total-s)/total;}
        s=0;
        for(auto v:mag){s+=v;result.mag16+=min(s,total-s)/total;}
    }
    return result;
}
int main(){
    mt19937_64 r{597098294};
    for(bool mode:{false,true}){
        const int n=10000;
        double s=0,m=0,v=0;
        for(int j=0;j<n;++j){
            auto z=inspect(r,mode);
            s+=z.signed16;m+=z.mag16;v+=z.direct;
        }
        cout<<mode<<' '<<1-s/(384*n)<<' '<<1-m/(384*n)<<' '<<1-v/(384*n)<<endl;
    }
}
