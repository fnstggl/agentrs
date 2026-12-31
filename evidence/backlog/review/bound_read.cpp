// Independent reader for the fixed Repeat population diagnostic. No panel inputs.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <iomanip>
#include <random>
#include <vector>
using namespace std;
using U=uint64_t;
using Vector=array<int,14>;
using Mass=array<double,4>;
constexpr int support[4]={-2,-1,1,2};
struct Counts {
    U static_calls=0,ties=0,head_neg=0,median_near=0,grant_states=0,levels=0;
};
int uni(mt19937_64 &g,int n){return uniform_int_distribution<int>(0,n-1)(g);}
int index(int order){return order<2?0:1+(order-2)%13;}

// Compare exact likelihood numerators. Cancel matching factor pairs before multiplication.
struct Product {
    U limb[28]={1};
    int n=1;
    void mul(int w){
        __uint128_t carry=0;
        for(int i=0;i<n;i++){
            __uint128_t z=__uint128_t(limb[i])*w+carry;
            limb[i]=U(z); carry=z>>64;
        }
        if(carry){assert(n<28);limb[n++]=U(carry);}
    }
};
int orientation(const array<int,9> &net,Counts &cnt){
    Product a,b;
    for(int v=1;v<=8;v++){
        int h=net[v]>0?v:-v;
        for(int i=0;i<abs(net[v]);i++){a.mul(10+h);b.mul(10-h);}
    }
    if(a.n!=b.n)return a.n<b.n?-1:1;
    for(int i=a.n-1;i>=0;--i)if(a.limb[i]!=b.limb[i])return a.limb[i]<b.limb[i]?-1:1;
    cnt.ties++;return 1;
}
struct Release {
    int law,key,head;
    Vector gain{};
};
struct Estimate {
    Mass weight[2][14]{},early[14]{};
    int keydot[14]{};
    int hist[2][14][9]{};
    void generate(mt19937_64 &rand,int truth,const Vector &v){
        for(auto &mode:weight)for(auto &w:mode)w.fill(1.);
        for(auto &mode:weight) mode[1][1]=mode[1][2]=0.;
        for(int i=0;i<32;i++){
            const int k=index(i);
            int occ[2]{};
            for(int t=0;t<12;t++){
                int coefficient[2];
                for(int j=0;j<2;++j)coefficient[j]=occ[j]?occ[j]+1:0;
                int ans=uni(rand,20)<10+coefficient[truth]*v[k]?1:-1;
                keydot[k]+=ans*(i==1?-1:1);
                for(int j=0;j<2;j++){
                    if(k){
                        int q=ans*coefficient[j];
                        hist[j][k][4+q]++;
                        for(int e=0;e<4;e++)weight[j][k][e]*=double(10+q*support[e])/10;
                    }
                    if(ans>0)occ[j]=min(3,occ[j]+1);
                    else if(j)occ[j]=max(0,occ[j]-1);
                }
            }
            if(i==15)for(int t=0;t<14;t++)early[t]=weight[truth][t];
        }
    }
    Release fit(Counts &stats)const{
        double likelihood[2]={1,1};
        for(int law=0;law<2;law++)for(int i=1;i<14;i++){
            auto w=weight[law][i];
            likelihood[law]*=(w[0]+w[1]+w[2]+w[3])/(i==1?2:4);
        }
        int total=0;for(int j:keydot)total+=j;
        double stat[3]={0,0,0},peak=-1;
        int key=-1;
        for(int j=0;j<14;j++){
            int d=total-(j?2*keydot[j]:0);
            for(int h:{1,-1}){
                double w=ldexp(pow(3.,(384+h*d)/2),-384)/(j?26:1);
                stat[j?2:(h<0)]+=w;
                if(w>peak){peak=w;key=j;}
            }
        }
        Release z{};
        if(*max_element(stat,stat+3)>max(likelihood[0],likelihood[1])){
            stats.static_calls++;
            z.law=2;z.key=key;z.head=(total-(key?2*keydot[key]:0)<0)?-1:1;
            return z;
        }
        z.law=likelihood[1]>likelihood[0];
        array<int,9> dot{};
        for(int j=1;j<14;j++){
            auto w=weight[z.law][j];
            double den=w[0]+w[1]+w[2]+w[3],a=0;
            for(int e=0;e<4;e++){
                a+=w[e]/den;
                if(abs(a-.5)<1e-12)stats.median_near++;
                if(a>=.5){z.gain[j]=support[e];break;}
            }
            for(int x=-4;x<=4;x++){
                int val=z.gain[j]*x;
                dot[abs(val)]+=(val<0?-1:1)*hist[z.law][j][4+x];
            }
        }
        z.head=orientation(dot,stats);
        stats.head_neg+=z.head<0;
        return z;
    }
};
struct Queue {
    int load[3]{};
    void transition(int ans,int item,int rule){
        if(ans==1){
            load[2]=load[1]; load[1]=load[0]; load[0]=item;
        } else if(rule==1){
            load[0]=load[1];load[1]=load[2];load[2]=0;
        }
    }
    Vector coefficient()const{
        Vector v{};
        for(int i=0;i<3;i++){
            int j=load[i];
            if(j)v[abs(j)]+=(j<0?-1:1)*(i==0?2:1);
        }
        return v;
    }
};
int inner(const Vector &x,const Vector &g){
    int q=0;
    for(int i=1;i<14;i++)q+=x[i]*g[i];
    return q;
}
struct Trial {
    Vector level[2]{},observed[46]{};
    int n=0;
    double loss=0;
    void draw(mt19937_64 &gen,const Vector &value,int truth,const Release &cold){
        for(int w=0;w<2;w++){
            Queue source,model;
            int at=uni(gen,24);
            for(int t=0;t<=at;t++){
                int x=uni(gen,28),k=x/2,d=x%2?1:-1;
                Vector a=source.coefficient();
                int z=inner(a,value);
                if(t==at){
                    level[w]=a;
                    int guess=cold.law==2?(k&&k==cold.key?-5:5):
                                             inner(model.coefficient(),cold.gain);
                    loss+=abs(z-cold.head*guess)/32.;
                    break;
                }
                int ans=uni(gen,20)<10+d*z?1:-1;
                for(int i=1;i<14;i++)observed[n][i]=a[i]*ans*d;
                n++;
                source.transition(ans,k*d,truth);
                model.transition(ans,k*d,cold.law);
            }
        }
    }
};
struct Costs {
    double joint[289][153]{};
    Costs(){
        for(int x=-8;x<=8;x++)for(int y=-8;y<=8;y++){
            int j=0;
            for(int a=0;a<=8;a++)for(int b=-8;b<=8;b++){
                int loss=min(abs(x-a)+abs(y-b),abs(x+a)+abs(y+b));
                int free=abs(abs(x)-a)+abs(abs(y)-abs(b));
                int extra=x*y*a*b<0?2*min({abs(x),abs(y),a,abs(b)}):0;
                assert(loss==free+extra);
                joint[17*(x+8)+y+8][j++]=loss;
            }
        }
    }
};
const Costs prices;
struct Join {
    int sites[6]{},size=0;
    double bin[289]{};
    int ends[7][46]{},endn[7]{};
    struct Eq {int fixed;int loading[6]{};} factors[46]{};
    void update(const Trial &t,const Vector &oracle,const Estimate &e){
        Vector known=oracle;
        for(int k=2;k<14;k++)if(t.level[0][k]||t.level[1][k]){
            assert(size<6);sites[size++]=k;known[k]=0;
        }
        for(int j=0;j<t.n;j++){
            auto &q=factors[j];
            q.fixed=10+inner(t.observed[j],known);
            int last=-1;
            for(int h=0;h<size;h++)if((q.loading[h]=t.observed[j][sites[h]]))last=h;
            if(last>=0)ends[last][endn[last]++]=j;
        }
        int digit[6]{};
        auto enumerate=[&](auto&& walk,int h,double w,int x,int y)->void{
            if(h==size){
                assert(abs(x)<=8&&abs(y)<=8&&w>0&&isfinite(w));
                bin[(x+8)*17+y+8]+=w;
                return;
            }
            if(h<0 || h>=6)std::abort();
            int k=sites[h];
            for(int s=0;s<4;s++){
                digit[h]=support[s];
                double mass=w*e.early[k][s];
                for(int j=0;j<endn[h];j++){
                    auto &q=factors[ends[h][j]];
                    int p=q.fixed;
                    for(int i=0;i<=h;i++)p+=q.loading[i]*digit[i];
                    mass*=p;
                }
                walk(walk,h+1,mass,x+t.level[0][k]*digit[h],y+t.level[1][k]*digit[h]);
            }
        };
        enumerate(enumerate,0,1.,inner(t.level[0],known),inner(t.level[1],known));
    }
    pair<double,double> risk(Counts &count)const{
        double total=0,score[153]{},sep[2][9]{};
        count.grant_states+=U(1)<<(2*size);
        for(int k=0;k<289;k++)if(bin[k]>0){
            double w=bin[k];total+=w;count.levels++;
            for(int i=0;i<153;i++)score[i]+=w*prices.joint[k][i];
            for(int i=0;i<=8;i++){
                sep[0][i]+=w*abs(i-abs(k/17-8));sep[1][i]+=w*abs(i-abs(k%17-8));
            }
        }
        double a=0;
        for(auto &v:sep)a+=*min_element(v,v+9);
        double b=*min_element(score,score+153);
        assert(a<=b+1e-10*total && b<=16.000001*total);
        return {a/(32*total),b/(32*total)};
    }
};
void evaluate(int law,int n){
    mt19937_64 gen(769553072+law);
    Counts c{};
    long double s[5]{},ss[5]{};
    int failed=0;
    for(int j=0;j<n;j++){
        Vector g{};g[1]=uni(gen,2)?2:-2;
        for(int i=2;i<14;i++)g[i]=support[uni(gen,4)];
        Estimate p{};p.generate(gen,law,g);
        auto cold=p.fit(c);
        failed+=cold.law!=law;
        Trial t{}; t.draw(gen,g,law,cold);
        Join q{};q.update(t,g,p);
        auto [a,b]=q.risk(c);
        double v[5]={1.-a,1.-b,1.-t.loss,a-t.loss,b-t.loss};
        for(int i=0;i<5;i++){s[i]+=v[i];ss[i]+=v[i]*v[i];}
    }
    cout<<law<<" "<<n<<" "<<failed<<" "<<c.grant_states;
    for(int i=0;i<5;i++)cout<<" "<<s[i]<<" "<<ss[i];
    cout<<" "<<c.levels<<" "<<c.static_calls<<" "<<c.head_neg<<" "<<c.ties<<" "<<c.median_near<<endl;
}
int main(int argc,char**argv){
    cout<<setprecision(19);
    int n=argc<2?262144:stoi(argv[1]);
    for(int j=0;j<2;j++)evaluate(j,n);
}
