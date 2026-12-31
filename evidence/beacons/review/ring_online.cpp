// Known-law, known-sign posterior diagnostics. Input codes are 2*i+d.
// Packed observations use bit 5 for a positive response.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <vector>
#include <numeric>

namespace {
constexpr int N=181440;
struct Rings {
    uint8_t row[10][N];
    int count=0;
    Rings() {
        int r[10]; std::iota(r,r+10,0);
        do {
            if(r[1]>r[9])continue;
            for(int i=0;i<10;i++) {
                int a=r[(i+9)%10],b=r[(i+1)%10];
                row[r[i]][count]=10*std::min(a,b)+std::max(a,b);
            }
            ++count;
        } while(std::next_permutation(r+1,r+10));
    }
};
struct State {
    int stamp[10]={};
    int shown[10]={};
    int signal(int a,int b,bool agree) const {
        if(agree)return shown[a]*shown[b];
        return stamp[a]>stamp[b]?shown[a]:shown[b];
    }
    void push(int code,int time) {
        int x=(code&31)/2;
        stamp[x]=time;
        shown[x]=(code&32)?1:-1;
    }
};
inline int target(int c) {return (c&1?1:-1)*(c&32?1:-1);}
}

extern "C" int assess(int mode,const uint8_t *data,int orders,const uint8_t *goal,double *out) {
    static const Rings deck;
    if(deck.count!=N || (mode!=0&&mode!=1) || (orders!=16&&orders!=32))return -1;
    int counts[10][100]={};
    for(int w=0;w<orders;w++) {
        State st;
        for(int t=0;t<12;t++) {
            const int code=data[12*w+t];
            if(code>=64 || (code&31)>=20)return -2;
            const int x=(code&31)/2;
            for(int a=0;a<10;a++)for(int b=a+1;b<10;b++) {
                const int z=st.signal(a,b,mode);
                counts[x][10*a+b]+=z?1+512*(z==target(code)):0;
            }
            st.push(code,t+1);
        }
    }
    std::array<double,385> pow3;
    pow3[0]=1.;
    for(int i=1;i<=384;i++)pow3[i]=pow3[i-1]*3.;
    std::vector<double> initial(N),live(N);
    double best=0,sum=0,sum2=0;
    for(int j=0;j<N;j++) {
        int v=0;
        for(int x=0;x<10;x++)v+=counts[x][deck.row[x][j]];
        double p=std::ldexp(pow3[v>>9],-(v&511));
        initial[j]=live[j]=p;
        sum+=p; sum2+=p*p;
        best=std::max(best,p);
    }
    out[0]=best/sum;
    out[1]=sum2/(sum*sum);
    State st;
    for(int t=0;t<24;t++) {
        int code=goal[t];
        if(code>=64 || (code&31)>=20)return -3;
        const auto edges=deck.row[(code&31)/2];
        int signs[100]={};
        double factors[100]={};
        for(int a=0;a<10;a++)for(int b=a+1;b<10;b++) {
            const int id=10*a+b;
            signs[id]=st.signal(a,b,mode)*(code&1?1:-1);
            factors[id]=1.+0.5*st.signal(a,b,mode)*target(code);
        }
        // Bin the two pre-response measures by local edge pair.
        double part[100][2]={};
        for(int j=0;j<N;j++) {
            const int u=edges[j];
            part[u][0]+=initial[j];
            part[u][1]+=live[j];
            live[j]*=factors[u];
        }
        for(int arm=0;arm<2;arm++) {
            double z[3]={};
            for(int i=0;i<100;i++)z[1+signs[i]]+=part[i][arm];
            double w=z[0]+z[1]+z[2];
            out[2+4*t+arm*2]=(z[2]-z[0])/w;
            out[3+4*t+arm*2]=(z[2]+z[0])/w;
        }
        st.push(code,t+1);
    }
    return 0;
}
