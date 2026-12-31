// Reader for historical optimizer transcripts. Pricing depends on the labels
// of the eight routes, never on route numbers beyond that equality pattern.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace {
using U=std::uint8_t;
using Model=std::array<U,24>;

int window_code(const U *x){
    int mask=0;
    for(int i=1;i<8;++i){
        int width=0;
        int j=i,t=0;
        for(;j>0 && (t+=1+(x[j]&3))<=3;--j) ++width;
        mask|=width<<(2*i-2);
    }
    return mask;
}

const U* prices(int key,bool extend){
    // A single reader process. Only 964 relevant delay signatures per rule.
    static std::array<std::vector<U>,2<<14> tables;
    auto& table=tables[key+(int(extend)<<14)];
    if(table.empty()){
        table.resize(1<<14);
        for(int code=0;code<1<<14;++code){
            // The first route can be assigned label zero by XOR symmetry.
            int labels=code<<2;
            unsigned charges=1;
            for(int i=1;i<8;++i){
                int relevant=(key>>(2*i-2))&3;
                int current=(labels>>(2*i))&3;
                bool pay=true;
                for(int j=i-relevant;j<i;++j){
                    bool active=extend||((charges>>j)&1);
                    if(active&&current==((labels>>(2*j))&3)){
                        pay=false;
                        break;
                    }
                }
                charges|=int(pay)<<i;
            }
            table[code]=U(__builtin_popcount(charges));
        }
    }
    return table.data();
}

struct Question{
    const U *route;
    const U *price;
    int observed;
    int bill(const Model& m)const{
        auto k=route;
        unsigned w=(m[k[1]] | (m[k[2]]<<2) | (m[k[3]]<<4) | (m[k[4]]<<6) |
                    (m[k[5]]<<8) | (m[k[6]]<<10) | (m[k[7]]<<12));
        return price[w^(m[k[0]]*0x1555u)];
    }
};

}

namespace {
struct Reconstruct{
    std::mt19937 g;
    std::uint64_t* counts;
    int n;
    std::array<Question,32> question;
    std::array<U,256> names;

    int at(int max){ return int((std::uint64_t(g())*max)>>32); }
    double real(){ return (g()+.5)*0x1p-32; }
    Model reset(){
        Model m;
        for(int i=0;i<24;i++)m[i]=U(i/6);
        for(int i=24;i>1;--i)std::swap(m[i-1],m[at(i)]);
        return m;
    }
    Model propose(Model m){
        int q=at(100);
        int edits=q<4?4:q<18?2:1;
        counts[2]+=edits;
        while(edits--){
            int i=at(24),j=i;
            while(m[j]==m[i]){
                ++counts[1];
                j=at(24);
            }
            std::swap(m[i],m[j]);
        }
        return m;
    }
    int score(const Model& v,bool relaxed){
        int mismatch=0,excess=0;
        for(int i=0;i<n;i++){
            auto& q=question[i];
            int e=std::abs(q.bill(v)-q.observed);
            mismatch+=int(e>0);
            if(relaxed)excess+=std::min(e,4);
        }
        return relaxed?mismatch*3+excess:mismatch*4;
    }
    void solve(int steps,int method,bool relaxed,U*out,int&loss){
        counts[0]+=steps;
        auto v=reset();
        auto best=v;
        int energy=score(v,relaxed);
        int target=energy;
        for(int i=1;i<steps;++i){
            Model proposal=method==2?reset():propose(v);
            int penalty=score(proposal,relaxed);
            if(penalty<target){
                target=penalty;
                best=proposal;
                ++counts[3];
            }
            if(method==2)continue;
            if(penalty>energy){
                double temp=(method==1?6.4:4.4)*std::exp(-3.4*i/steps);
                if(real()>=std::exp((energy-penalty)/temp))continue;
            }
            energy=penalty;
            v=proposal;
            ++counts[4];
        }
        loss=score(best,false)/4;
        std::copy(best.begin(),best.end(),out);
    }
};
}
extern "C" void replay(int n,int chains,int steps,int method,int seed,
                        const U*x,const U*y,U*out,int*loss,std::uint64_t*counts){
    Reconstruct r{std::mt19937(seed),counts,n,{},{}};
    for(int j=0;j<8*n;j++)r.names[j]=x[j]/4;
    for(int law=0;law<2;++law){
        for(int t=0;t<n;t++){
            r.question[t]={&r.names[8*t],prices(window_code(x+8*t),law==1),y[t]};
        }
        for(int i=0;i<chains;i++){
            int idx=law*chains+i;
            r.solve(steps,method,method!=2&&(i&1),out+24*idx,loss[idx]);
        }
    }
}

// Whole scripts. A bitset per group contains charging sites (Issue) or every
// prior boarding (Extend). Width is bounded by the surrounding Python reader.
extern "C" void forward(int k,int n,int length,const U*models,const U*x,U*out){
    for(int r=0;r<n;r++){
        int route[32];
        unsigned recent[32];
        for(int i=0;i<length;++i){
            route[i]=x[i]/4;
            recent[i]=0;
            int elapsed=0;
            for(int j=i;j>0;--j){
                elapsed+=1+(x[j]&3);
                if(elapsed>3)break;
                recent[i]|=1u<<(j-1);
            }
        }
        for(int a=0;a<k;++a){
            auto model=models+26*a;
            int count=0;
            if(model[0]==0)count=length;
            else if(model[0]==1){
                for(int i=0;i<length;i++)count+=int(route[i]!=model[1]);
            }else{
                unsigned bit[4]={};
                for(int i=0;i<length;i++){
                    unsigned& prior=bit[model[2+route[i]]];
                    bool charged=(recent[i]&prior)==0;
                    if(model[0]==3||charged)prior|=1u<<i;
                    count+=charged;
                }
            }
            out[n*a+r]=U(count);
        }
        x+=length;
    }
}
