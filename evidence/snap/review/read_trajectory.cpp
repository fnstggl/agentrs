// Replay one fixed-size fit from its public seed and a paid prefix.
// Uses its own signed loss increments and linear scan over geometry.
#include "read_static.cpp"
#include <cmath>
#include <limits>
namespace {
using Sites=std::array<unsigned char,8>;
using Random=std::mt19937_64;
struct State {
    Sites slots{};
    std::array<int,8> flags{};
    int loss=0;
    int credit=0;
    void record(int* dest) const {
        dest[0]=0;
        dest[1]=credit;
        std::copy(slots.begin(),slots.end(),dest+2);
        std::copy(flags.begin(),flags.end(),dest+10);
    }
};
struct Replica {
    Random mt;
    int sites=0,accept=0;
    bool free;
    int n;
    const int* x;
    const int* y;
    Replica(int seed,int type,int size,const int* a,const int* b):
        mt(seed),free(type==1),n(size),x(a),y(b){}
    int pick(int a){return int(mt()%a);}
    double u(){return ((mt()>>11)+.5)*0x1p-53;}
    bool legal(const Sites& p,int q,int k,int len){
        ++sites;
        if(L.distance[0][q]<16)return false;
        for(int m=1;m<len;m++){
            if(m!=k && L.distance[q][p[m]]<9)return false;
        }
        return true;
    }
    State init(int bonus){
        State z;
        for(int i=1;i<8;){
            int t=pick(256);
            if(legal(z.slots,t,i,i))z.slots[i++]=static_cast<unsigned char>(t);
        }
        std::sort(z.slots.begin(),z.slots.end());
        z.credit=bonus;
        return z;
    }
    State perturb(State z){
        if(free && pick(8)==0){
            z.credit=pick(17);
            return z;
        }
        int steps=1+(pick(8)==0);
        while(steps--){
            int j=pick(7)+1;
            int before=z.slots[j];
            int r=pick(3)+1;
            for(int attempt=0;;attempt++){
                int q;
                if(attempt<11 && pick(4)!=0){
                    int left=std::clamp((before&15)+pick(2*r+1)-r,0,15);
                    int top=std::clamp((before>>4)+pick(2*r+1)-r,0,15);
                    q=left+16*top;
                }else{
                    q=pick(256);
                }
                if(q!=before && legal(z.slots,q,j,8)){
                    z.slots[j]=static_cast<unsigned char>(q);
                    break;
                }
            }
        }
        std::sort(z.slots.begin(),z.slots.end());
        return z;
    }
    void label(State& z){
        int winners[8]{};
        int pos=0,last=0;
        for(int j=0;j<n;j++){
            if(j%4==0)last=0;
            const int* cost=L.distance[x[j]];
            int value=cost[0]*8;
            for(int i=1;i<8;++i)value=std::min(value,cost[z.slots[i]]*8+i);
            int focused=8*(cost[z.slots[last]]-z.credit)+last;
            last=std::min(value,focused)&7;
            pos+=y[j];
            winners[last]+=1-2*y[j];
        }
        z.loss=n+1;
        for(int sign:{1,-1}){
            std::array<int,8> colors{};
            int candidate=sign>0?pos:n-pos;
            if(free){
                for(int j=1;j<8;j++)if(sign*winners[j]<0){
                    colors[j]=1;
                    candidate+=sign*winners[j];
                }
            }else{
                // At equal costs direct order prefers the smaller slot and reversed
                // order prefers the larger. Home is never assigned color one.
                for(int choice=0;choice<4;choice++){
                    int index=0,least=100000;
                    for(int j=1;j<8;j++)if(!colors[j]){
                        int key=(8*winners[j]+j)*sign;
                        if(key<least){least=key;index=j;}
                    }
                    colors[index]=1;
                    candidate+=sign*winners[index];
                }
            }
            if(candidate<z.loss){
                z.loss=candidate;
                z.flags=colors;
            }
        }
    }
    void run(int paths,int count,int* bank,int* losses){
        State leaders[2];
        const double start=free?3.1:2.2;
        const double discount=std::pow(.155/start,1./count);
        for(int j=0;j<paths;j++){
            double temp=start;
            int role=j%2;
            State z=init(role*16);
            if(free && j>=4 && pick(3)==0)z=leaders[role];
            label(z);
            State champion=z;
            for(int v=1;v<count;v++){
                State other=perturb(z);
                label(other);
                if(other.loss<champion.loss || (other.loss==champion.loss && pick(8)==0))champion=other;
                if(other.loss<=z.loss || u()<std::exp((z.loss-other.loss)/temp)){
                    z=other;
                    ++accept;
                }
                temp*=discount;
            }
            if(j<2 || champion.loss<leaders[role].loss)leaders[role]=champion;
            champion.record(bank+18*j);
            losses[j]=champion.loss;
        }
    }
};
}
extern "C" void replay(int seed,int type,int size,int chains,int steps,const int*x,const int*y,
                       int*bank,int*losses,int*bills){
    Replica g(seed,type,size,x,y);
    g.run(chains*2,steps,bank,losses);
    bills[0]=g.sites;
    bills[1]=g.accept;
}
