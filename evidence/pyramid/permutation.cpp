// Fixed-work permutation search. Only four-frame public histories enter.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
using namespace std;

namespace {
using Order = array<int,27>;

int errors(const Order &p,const int *v,const int *truth,int n,const bool carry) {
    int count=0, last=0;
    for (int j=0;j<n;++j,v+=27) {
        // Carry input has already been accumulated over each reset word.
        int top=0;
        for (int b=0;b<27;b+=9) {
            int mid=0;
            for (int k=b;k<b+9;k+=3) mid+=(v[p[k]]+v[p[k+1]]+v[p[k+2]])/3;
            top+=mid/3;
        }
        top/=3;
        count+=int(top-last!=truth[j]);
        last=(carry && j%4!=3)?top:0;
    }
    return count;
}
}

extern "C" int permute(int n,const int *v,const int *truth,int starts,int *out) {
    if (n<4 || n>128 || n%4 || starts<1 || starts>100) return 1;
    int cumulative[128*27];
    for(int j=0;j<n*27;++j){
        if(v[j]<0 || v[j]>7) return 2;
        cumulative[j]=v[j]+(j%108<27?0:cumulative[j-27]);
    }
    for(int c=0;c<2;++c){
        mt19937 rng(171341+37*n+7*c);
        const int *data=c?cumulative:v;
        int low=n+1,calls=0,trials=0,noop=0,changed=0;
        Order best{};
        for(int r=0;r<starts;++r){
            Order p;
            iota(p.begin(),p.end(),0);
            if(r) shuffle(p.begin(),p.end(),rng);
            int current=errors(p,data,truth,n,c);
            ++calls;
            auto save = [&](){
                if (current<low){
                    low=current;
                    best=p;
                }
            };
            save();
            auto attempt = [&](int a,int b,double temp){
                ++trials;
                if (a/3==b/3){++noop;return;}
                swap(p[a],p[b]);
                int z=errors(p,data,truth,n,c);
                ++calls;
                const bool keep=z<current || (temp>0 && (z==current ||
                    (rng()+0.5)/4294967296.0<exp((current-z)/temp)));
                if(keep){
                    current=z;
                    ++changed;
                    save();
                }else swap(p[a],p[b]);
            };
            for(int j=0;j<500;++j){
                int a=int(rng()%27),b=int(rng()%26);
                if(b>=a)++b;
                attempt(a,b,(double(n)/36.0)*exp(-3.4*j/500.0));
            }
            for(int a=0;a<26;++a) for(int b=a+1;b<27;++b) attempt(a,b,0);
        }
        copy(best.begin(),best.end(),out);
        out[27]=low;
        out[28]=calls;
        out[29]=trials;
        out[30]=noop;
        out[31]=changed;
        out+=32;
    }
    return 0;
}
