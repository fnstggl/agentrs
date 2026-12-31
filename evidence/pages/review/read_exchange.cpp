// Verification only. Reduce each six-token order to a table of four-class
// strings, then index that table to replay the measured optimization.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>
namespace {
using U=std::uint8_t;
using Groups=std::array<U,28>;
struct Meter {
    std::mt19937 gen;
    std::uint64_t *bill;
    int n;
    std::vector<std::array<int,6>> styles;
    std::vector<std::array<U,4096>> prices;
    int random(int k){return int((std::uint64_t(gen())*k)>>32);}
    double uniform(){return (gen()+.5)*0x1p-32;}
    void prepare(const U*x,const U*y,bool header){
        for(int i=0;i<n;i++){
            auto& q=styles[i];
            for(int j=0;j<6;j++)q[j]=x[6*i+j]>>3;
            for(int code=0;code<4096;code++){
                int room=12,ref=-1,miss=0;
                for(int j=0;j<6;j++){
                    int tag=(code>>(2*j))&3;
                    int size=1+(x[6*i+j]&7);
                    int used=size+4*(j>0 && ref!=tag);
                    bool over=room<used;
                    miss+=over!=y[6*i+j];
                    room=over?12-size:room-used;
                    if(!j||over||!header)ref=tag;
                }
                prices[i][code]=U(miss);
            }
        }
    }
    int score(const Groups&g){
        ++bill[0];
        int total=0;
        for(int i=0;i<n;i++){
            auto& q=styles[i];
            int location=g[q[0]]+4*g[q[1]]+16*g[q[2]]+
                        64*g[q[3]]+256*g[q[4]]+1024*g[q[5]];
            total+=prices[i][location];
        }
        return std::min(total,6*n-total);
    }
    Groups start(){
        Groups g;
        for(int i=0;i<28;i++)g[i]=U(i/7);
        for(int i=28;i>1;i--)std::swap(g[i-1],g[random(i)]);
        return g;
    }
    Groups alter(Groups g){
        int z=random(100);
        int steps=z<4?4:z<18?2:1;
        bill[2]+=steps;
        while(steps--){
            int i=random(28),j=i;
            while(g[j]==g[i]){j=random(28);++bill[1];}
            std::swap(g[i],g[j]);
        }
        return g;
    }
    void replay(int end,int policy,U*dst,int&minimum){
        Groups state=start(),best=state;
        minimum=score(state);
        int energy=minimum;
        for(int k=1;k<end;++k){
            Groups proposal=policy==2?start():alter(state);
            int penalty=score(proposal);
            if(penalty<minimum){
                best=proposal;
                minimum=penalty;
                ++bill[3];
            }
            if(policy==2)continue;
            if(penalty>energy){
                double temp=(policy==0?2.2:3.2)*std::exp(-3.4*k/end);
                if(uniform()>=std::exp((energy-penalty)/temp))continue;
            }
            ++bill[4];
            state=proposal;
            energy=penalty;
        }
        std::copy(best.begin(),best.end(),dst);
    }
};
}
extern "C" void check_search(int n,int num,int steps,int policy,int seed,const U*x,const U*y,
                             U*out,int*loss,std::uint64_t*bill){
    Meter a{std::mt19937(seed),bill,n,{},{}};
    a.styles.resize(n);
    a.prices.resize(n);
    for(int j=0;j<2;j++){
        a.prepare(x,y,j==1);
        for(int m=0;m<num;m++){
            int offset=j*num+m;
            a.replay(steps,policy,out+offset*28,loss[offset]);
        }
    }
}
