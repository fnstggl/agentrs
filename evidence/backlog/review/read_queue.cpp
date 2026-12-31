// Reconstruct each row's signed coefficients, then fit the three folds.
// The Python caller enumerates arcs and passes only public purchase data.
#include <algorithm>
#include <cmath>
#include <array>
using namespace std;
using Fit=array<int,14>;
using Cell=array<int,3>;
const auto fee=[] {
    array<double,17> a{};
    for(int i=0;i<17;i++)a[i]=log(1.+(i-8)*.1);
    return a;
}();
struct Row {
    int y,sign,c[14]{},id[3]{},n=0;
    bool after,conflict;
    void add(int token,int mult) {
        int key=abs(token);
        if(!key)return;
        if(c[key]==0) {
            int i=0;
            while(i<n && id[i]!=key)++i;
            if(i==n)id[n++]=key;
        }
        c[key]+=token>0?mult:-mult;
    }
    int score(const Fit& g) const {
        int sum=0;
        for(int j=0;j<n;j++)sum+=c[id[j]]*g[id[j]];
        return sum;
    }
};
void build(int width,const int *w,int orders,const int *x,const int *y,Row *r) {
    for(int i=0;i<12*orders;i+=12){
        Cell mem{};
        for(int j=i;j<i+12;j++){
            auto& a=r[j];
            a.y=y[j]; a.sign=(x[j]&1)?1:-1;
            a.after=j>i && y[j-1]<0;
            a.conflict=mem[0]!=0 && mem[0]+mem[1]==0;
            for(int slot=0;slot<width;slot++)a.add(mem[slot],slot?1:2);
            Cell old=mem;
            for(int slot=0;slot<width;slot++){
                if(y[j]<0)mem[slot]=w[slot]?old[w[slot]-2]:0;
                else mem[slot]=slot?old[slot-1]:(x[j]/2)*a.sign;
            }
        }
    }
}
struct System {
    int h[14][15]{};
    void record(const Row& x){
        for(int i=0;i<x.n;i++) {
            int j=x.id[i];
            h[j][14]+=10*x.sign*x.y*x.c[j];
            for(int u=0;u<x.n;u++)h[j][x.id[u]]+=x.c[j]*x.c[x.id[u]];
        }
    }
};
Fit solve(const System& m,int *count) {
    double a[14][15]={};
    for(int i=1;i<=13;i++) {
        for(int j=i;j<=14;j++)a[i][j]=m.h[i][j];
        a[i][i]+=i==1?25:40;
    }
    // Symmetric Schur complements. Use the original Cholesky rounding
    // convention only at a discrete half boundary.
    for(int i=1;i<=13;i++){
        for(int j=i+1;j<=13;j++)if(a[i][j]!=0){
            double v=a[i][j]/a[i][i];
            for(int k=j;k<=14;k++)a[j][k]-=v*a[i][k];
        }
    }
    double sol[14]={};
    bool near=false;
    for(int i=13;i>0;i--){
        double rhs=a[i][14];
        for(int j=i+1;j<=13;j++)rhs-=a[i][j]*sol[j];
        sol[i]=rhs/a[i][i];
        near|=abs(abs(sol[i])-.5)<1.e-9 || abs(abs(sol[i])-1.5)<1.e-9;
    }
    if(near){
        ++*count;
        double check[14];copy_n(sol,14,check);
        // Factor the transposed triangular system one column at a time.
        double u[14][15]={};
        for(int i=1;i<=13;i++){
            for(int j=i;j<=14;j++){
                double v=m.h[i][j];
                for(int r=1;r<i;r++)v-=u[r][i]*u[r][j];
                u[i][j]=j==i?sqrt(v+(i==1?25:40)):v/u[i][i];
            }
        }
        for(int i=13;i>0;i--){
            double rhs=u[i][14];
            for(int j=i+1;j<=13;j++)rhs-=u[i][j]*sol[j];
            sol[i]=rhs/u[i][i];
        }
        for(int i=1;i<=13;i++)
            if(lround(sol[i])!=lround(check[i])){*count+=65536;break;}
    }
    Fit answer{};
    for(int j=1;j<=13;j++)answer[j]=clamp(int(lround(sol[j])),-2,2);
    return answer;
}

extern "C" int reconstruct(int width,int rules,int total,int n,const int *arcs,
                             const int *x,const int *y,double *result) {
    int fallback=0;
    if(width<2||width>3||rules!=(width==2?6:18)||n<1||n>32)return -1;
    for(int k=0;k<rules*width;k++)if(arcs[k]!=0&&(arcs[k]<2||arcs[k]>width+1))return -2;
    for(int k=0;k<total*12*n;k++)if(x[k]<0||x[k]>=28||abs(y[k])!=1)return -3;
    for(int p=0;p<total;p++,x+=n*12,y+=n*12){
        for(int k=0;k<rules;k++){
            const int *w=arcs+width*k;
            Row rows[384]{};
            build(width,w,n,x,y,rows);
            System full{},fold[2]{};
            int collisions=0,same=0,accepted=0;
            for(int j=0;j<12*n;j++){
                full.record(rows[j]);
                fold[1-(j/12)%2].record(rows[j]);
                collisions+=rows[j].conflict;
                accepted+=y[j]>0;
                same+=j%12 && x[j]/2==x[j-1]/2;
            }
            Fit g=solve(full,&fallback);
            Fit half[2]={solve(fold[0],&fallback),solve(fold[1],&fallback)};
            int sq=0,l1=0,both=0;
            for(int j=0;j<14;j++) {
                *result++=g[j];
                sq+=g[j]*g[j]; l1+=g[j]!=0; both+=half[0][j]*half[1][j];
            }
            int miss=0,sum2=0,sum1=0,delta=0,changes=0,last=0;
            double likelihood[2]={},cross=0,denial=0;
            for(int j=0;j<12*n;j++){
                const Row& e=rows[j];
                int s=e.sign*e.y;
                int z=e.score(g);
                likelihood[0]+=fee[8+s*z]; likelihood[1]+=fee[8-s*z];
                cross+=fee[8+s*e.score(half[(j/12)%2])];
                sum2+=z*z; sum1+=abs(z);
                if(e.after) {
                    denial+=fee[8+s*z]; miss++;
                    delta+=abs(z-last); changes+=z!=last;
                }
                last=z;
            }
            double d=max(1,miss),all=n*12.;
            int stay=0,clear=0;
            for(int j=0;j<width;j++) {
                stay+=w[j]==j+2; clear+=!w[j];
            }
            for(double val : {max(likelihood[0],likelihood[1])/all,cross/all,denial/d,
                       sum1/all,sum2/all,delta/d,changes/d,sq/13.,l1/13.,both/13.,
                       collisions/all,accepted/all,miss/all,double(n),same/all,
                       double(stay)/width,double(clear)/width,double(w[0]==2),
                       likelihood[0]>=likelihood[1]?1.:-1.}) *result++=val;
        }
    }
    return fallback;
}

extern "C" void value(int total,const int *arcs,const int *x,const int *y,
                        const double *bank,double *result) {
    for(int i=0;i<total;i++,x+=96,y+=96)for(int k=0;k<6;k++,bank+=33){
        // A second implementation carries physical load values.
        double ll=0;
        for(int j=0;j<96;j+=12){
            int current=0,old=0;
            for(int t=j;t<j+12;t++){
                int sign=2*(x[t]%2)-1;
                int pred=(2*current+old)*sign*int(bank[32]);
                ll+=fee[8+pred*y[t]];
                if(y[t]>0){
                    old=current; current=sign*int(bank[x[t]/2]);
                }else{
                    current=arcs[2*k]==2?current:(arcs[2*k]==3?old:0);
                    if(!arcs[2*k+1])old=0;
                }
            }
        }
        *result++=ll/96;
    }
}
