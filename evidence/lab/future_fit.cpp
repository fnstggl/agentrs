// Grow deterministic delayed calls with hard evidence and soft continuation costs.
// The caller supplies signed, normalized advantages, never hidden vertices or bits.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
namespace {
constexpr int M=64,S=8,A=8,T=32,C=A*S;
using Word=std::array<int,T>;
using Code=std::array<int,C>;
using Count=long long;
enum Meter { TESTED, EVENT, INVALID, BLOCKED, JOINS, FUTURES, EDGES, LEAVES,
             PRUNED, INTRODUCE, PROPOSE, LARGEST, STOP };
struct Spec {
    int n,a,s,cap,alt,fallback;
    std::array<Word,M> words;
    std::array<int,M> length,bit;
    const double *same,*future;
    Count *stats;
};
struct Node {
    Code op;
    int used=1,block=-1;
    double score=0;
    Node(){op.fill(-1);}

    bool run(Spec &in) {
        auto w=in.stats;
        ++w[TESTED];
        std::array<int,M> endpoints;
        std::array<int,C> hits{};
        std::array<int,S> label;
        label.fill(-1);
        score=0;
        block=-1;
        int best=0;
        for(int i=0;i<in.n;++i) {
            int state=0;
            for(int j=0;j<in.length[i];++j) {
                int key=state*in.a+in.words[i][j];
                ++w[EVENT];
                state=op[key];
                if(state<0) {
                    ++w[BLOCKED];
                    hits[key]+=1+((in.alt && j+1==in.length[i])?M+1:0);
                    break;
                }
            }
            endpoints[i]=state;
            if(state<0) continue;
            if(label[state]>=0 && label[state]!=in.bit[i]){
                ++w[INVALID];
                return false;
            }
            label[state]=in.bit[i];
        }
        for(int k=0;k<used*in.a;++k) {
            if(op[k]<0 && (block<0 || hits[k]>best)) {
                best=hits[k];
                block=k;
            }
        }
        if(block<0) {
            for(int j=0;j<used;++j) if(label[j]<0) label[j]=in.fallback;
        }
        for(int i=0;i<in.n;++i) {
            const int u=endpoints[i];
            if(u<0) continue;
            for(int j=0;j<i;++j) if(endpoints[j]==u){
                ++w[JOINS];
                score+=in.same[i*in.n+j];
            }
            auto b=in.future+i*in.a*(in.a+1);
            for(int a=0;a<in.a;++a) {
                int v=op[u*in.a+a];
                ++w[EDGES];
                if(v<0) continue;
                if(label[v]>=0) {
                    score+=b[a]*(2*label[v]-1);
                    ++w[FUTURES];
                }
                for(int x=0;x<in.a;++x) {
                    int dest=op[v*in.a+x];
                    ++w[EDGES];
                    if(dest>=0 && label[dest]>=0) {
                        score+=b[in.a+a*in.a+x]*(2*label[dest]-1);
                        ++w[FUTURES];
                    }
                }
            }
        }
        return true;
    }
};

bool before(const Node &x,const Node &y) {
    if(x.score!=y.score) return x.score>y.score;
    return x.used<y.used;
}
}
extern "C" int future_fit(int n,int a,int s,int width,int alt,
    const int *data,const double *same,const double *future,Count *stats,
    int slots,int *out,double *score) {
    if(n<1||n>M||a<1||a>A||s<1||s>S||width<1||width>512||
            (alt!=0 && alt!=1)||slots<1||!data||!same||!future||!stats||!out||!score) return -1;
    try {
        Spec input{};
        input.n=n; input.a=a; input.s=s; input.cap=width; input.alt=alt;
        input.same=same; input.future=future; input.stats=stats;
        int positive=0;
        for(int i=0;i<n;++i) {
            input.length[i]=data[0];
            input.bit[i]=data[1];
            if(data[0]<1||data[0]>T||data[1]<0||data[1]>1) return -1;
            positive+=data[1];
            for(int k=0;k<data[0];++k) {
                if(data[k+2]<0||data[k+2]>=a) return -1;
                input.words[i][k]=data[k+2];
            }
            data+=T+2;
        }
        input.fallback=2*positive>n;
        std::vector<Node> beam(1),done;
        beam.front().run(input);
        while(!beam.empty()){
            std::vector<Node> stage;
            for(auto &item:beam) {
                if(item.block<0) return -2;
                for(int y=0;y<std::min(item.used+1,s);++y) {
                    ++stats[PROPOSE];
                    Node trial=item;
                    trial.op[item.block]=y;
                    if(y==trial.used) {
                        ++stats[INTRODUCE];
                        ++trial.used;
                    }
                    if(!trial.run(input)) continue;
                    if(trial.block<0) {
                        ++stats[LEAVES];
                        if(int(done.size())>=slots) return -3;
                        done.push_back(trial);
                    } else stage.push_back(trial);
                }
            }
            stats[LARGEST]=std::max(stats[LARGEST],Count(stage.size()));
            std::stable_sort(stage.begin(),stage.end(),before);
            if(int(stage.size())>width) {
                stats[PRUNED]+=stage.size()-width;
                stage.resize(width);
            }
            beam.swap(stage);
        }
        std::stable_sort(done.begin(),done.end(),before);
        for(auto &d:done) {
            *out++=d.used;
            out=std::copy_n(d.op.begin(),a*s,out);
            *score++=d.score;
        }
        return int(done.size());
    } catch(...) {return -4;}
}
