// Fixed proposal budget. Each process sees only its permitted observations.
// Equivalent history operations for the two minimized transducers in this
// source. The Python caller verifies the finite transition tables first.
#include <array>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <cmath>
#include <stdexcept>
using namespace std;
using Bits=uint32_t;
using Path=array<int,16>;
using Pair=array<Path,2>;
using Hits=array<Bits,32>;
static Hits cover[16][12];
static int y[32], N;
static bool lag;
static mt19937 rng(61213);
static int draw(int n){return int(rng()%n);}
static int bounded(int x){return max(0,min(11,x));}
static Hits signals(const Pair &p,int count){
    Hits h{};
    for(int i=0;i<16;i++)
        for(int j=0;j<count;j++) h[j]|=cover[i][p[0][i]][j]|cover[i][p[1][i]][j];
    return h;
}
static int loss(const Hits &h,int n){
    int s=0;
    for(int j=0;j<n;j++){
        auto hit=h[j];
        int diff=__builtin_popcount(lag?(hit&~(hit<<1)):hit)-y[j];
        s+=diff*diff;
    }
    return s;
}
// Propose a legal replacement segment by sampling between the required
// boundary values. Also allow endpoint changes, entire fresh paths and
// rigid translation. No answer or teacher is used to generate the segment.
static void change(Pair &p){
    Path &v=p[draw(2)];
    int i=draw(16),n=1+draw(1<<draw(5));
    int hi=min(16,i+n);
    if(draw(12)==0){i=0;hi=16;}
    if(draw(5)==0){
        int s=draw(2)?1:-1;
        while(i>0&&abs(v[i]+s-v[i-1])>1)i--;
        while(hi<16&&abs(v[hi-1]+s-v[hi])>1)hi++;
        for(int j=i;j<hi;j++)v[j]=bounded(v[j]+s);
    }else{
        bool invert=draw(2);
        if(invert){reverse(v.begin(),v.end());int a=i;i=16-hi;hi=16-a;}
        for(int j=i;j<hi;j++){
            int lo=j?bounded(v[j-1]-1):0,up=j?bounded(v[j-1]+1):11;
            if(hi<16){lo=max(lo,v[hi]-(hi-j));up=min(up,v[hi]+(hi-j));}
            if(lo>up) throw logic_error("bridge");
            v[j]=lo+draw(up-lo+1);
        }
        if(invert)reverse(v.begin(),v.end());
    }
}
int main(){
    int order,chains,steps;
    if(!(cin>>N>>lag>>order>>chains>>steps)||N<1||N>32||steps%4||order<0||order>1)return 1;
    if(order&&N!=16)return 2;
    for(int j=0;j<N;j++){
        for(int i=0;i<32;i++){
            int x=-1;
            if(!(cin>>x)||x<0||x>192)return 3;
            if(x<192)for(int c=0;c<12;c++) if(abs(x%12-c)<=1)cover[x/12][c][j]|=Bits(1)<<i;
        }
        if(!(cin>>y[j])||y[j]<0||y[j]>32)return 4;
    }
    int reject=0,unchanged=0;
    long long forecasts=0;
    for(int a=0;a<chains;a++){
        Pair p;
        for(auto &v:p){
            v[0]=draw(12);
            for(int j=1;j<16;j++)v[j]=bounded(v[j-1]+draw(3)-1);
        }
        Pair best=p;
        for(int k=0;k<4;k++){
            int n=order?min(16,11+2*k):N;
            int e=loss(signals(p,n),n),low=e;
            best=p;
            forecasts+=n;
            for(int j=0;j<steps/4;j++){
                Pair q=p;
                change(q);
                unchanged+=q==p;
                int z=loss(signals(q,n),n);
                forecasts+=n;
                double t=(k+(4.0*j)/steps)/4;
                double temperature=8.0*exp(-4.2*t);
                if(z<=e || rng()*(1.0/4294967296.0)<exp((e-z)/temperature)){
                    p=q;e=z;
                    if(z<=low){best=q;low=z;}
                } else reject++;
            }
            p=best;
        }
        for(auto &v:p)for(int x:v)cout<<x<<' ';
        cout<<loss(signals(p,N),N)<<'\n';
        forecasts+=N;
    }
    cout<<reject<<' '<<unchanged<<' '<<forecasts<<'\n';
}
