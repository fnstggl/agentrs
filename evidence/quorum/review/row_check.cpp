// Reproduce the logged stochastic protocol while evaluating each site's
// dependent output twice, once for each possible parent value.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

namespace {
using Bits=std::uint32_t;
using Triple=std::array<int,3>;
using Wiring=std::array<Triple,12>;
using Board=std::array<Bits,12>;

inline Bits vote(Bits a,Bits b,Bits c){
    return ((a^b)&c)|(a&b);
}
inline int errors(Bits xor_word) {return __builtin_popcount(xor_word);}

struct Trial {
    int mode;
    Board initial,label;
    std::array<std::vector<Triple>,12> allowed;
    std::array<std::vector<Bits>,12> first;
    std::mt19937 coins;
    std::array<int,12> queue;
    Trial(int m,const Bits* x,const Bits* y): mode(m), coins(435107+m) {
        std::copy_n(x,12,initial.begin());
        std::copy_n(y,12,label.begin());
        std::iota(queue.begin(),queue.end(),0);
        for(int i:queue) for (int a:queue) if(a!=i)
          for (int b:queue) if(b!=i&&b!=a&&(mode==3||a<b))
            for (int c:queue) if(c>b&&c!=a&&c!=i){
                allowed[i].push_back({a,b,c});
                first[i].push_back(vote(x[a],x[b],x[c]));
            }
    }
    Bits predicted(const Triple& r,const Board& h) const {
        if(mode==1) return vote(initial[r[0]],initial[r[1]],initial[r[2]]);
        return vote(mode==3?initial[r[0]]:h[r[0]],h[r[1]],h[r[2]]);
    }
    struct Loss {
        int constant=0,n=0;
        Bits fail0[12],fail1[12];
        Loss(const Trial& trial,const Wiring& graph, Board round1, int key){
            for(int j=0;j<12;j++) if(j!=key){
                round1[key]=0;
                Bits a=trial.predicted(graph[j],round1)^trial.label[j];
                round1[key]=~Bits(0);
                Bits b=trial.predicted(graph[j],round1)^trial.label[j];
                if(a==b) constant+=errors(a);
                else {fail0[n]=a;fail1[n++]=b;}
            }
        }
        int others(Bits active)const{
            int q=constant;
            for(int j=0;j<n;++j)q+=errors((fail0[j]&~active)|(fail1[j]&active));
            return q;
        }
    };
    void record(int passes,int* out) {
        Wiring graph,best;
        Board h;
        for(int i=0;i<12;i++){
            size_t j=coins()%allowed[i].size();
            graph[i]=allowed[i][j];
            h[i]=first[i][j];
        }
        int low=0,iteration=0,best_iteration=0;
        best=graph;
        for(int i=0;i<12;++i)low+=errors(predicted(graph[i],h)^label[i]);
        std::vector<int> loss(first[0].size());
        std::vector<double> cum(loss.size());
        for(int p=0;p<passes;++p){
            std::shuffle(queue.begin(),queue.end(),coins);
            double w[385]={1};
            if(p+1<passes){
                double t=2.*std::pow(.06,double(p)/passes);
                for(int z=1;z<=384;z++) w[z]=std::exp(-z/t);
            }
            for(int i:queue){
                ++iteration;
                Loss prior(*this,graph,h,i);
                for(size_t j=0;j<loss.size();++j){
                    const Bits bit=first[i][j];
                    Bits updated=mode==1?bit:predicted(allowed[i][j],h);
                    loss[j]=prior.others(bit)+errors(updated^label[i]);
                }
                int anchor=*std::min_element(loss.begin(),loss.end());
                double cdf=0;
                for(size_t j=0;j<loss.size();++j)cum[j]=(cdf+=w[loss[j]-anchor]);
                const double r=std::ldexp(coins()+0.5,-32)*cdf;
                size_t j=0;
                while(cum[j]<=r) ++j;
                graph[i]=allowed[i][j];
                h[i]=first[i][j];
                if(loss[j]<=low){best=graph;low=loss[j];best_iteration=iteration;}
            }
        }
        out[0]=low;out[1]=best_iteration;
        for(int i=0;i<12;i++) std::copy_n(best[i].begin(),3,out+2+3*i);
    }
};
}

extern "C" void redraw(int law,int reps,int passes,const Bits* x,const Bits* y,int* buffer) {
    Trial s(law,x,y);
    for(int j=0;j<reps;j++) s.record(passes,buffer+38*j);
}
