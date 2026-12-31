// Five fixed ticks per word, 24 words per row. Caller validates every shape.
#include <cstdint>
using T=std::int8_t;

struct Edge {int a,b,op;};
static Edge decode(int code) {
    if(!code) return {0,0,0};
    int pair=(code-1)/2;
    int i=0;
    while(pair>=5-i) { pair-=5-i; ++i; }
    return {i,i+1+pair,2-(code%2)};
}

extern "C" void evaluate(int cases,int models,int words,int n_tables,
                         const T* step,const T* links,const T* input,T* result) {
    for(int b=0;b<cases;++b){
        for(int m=0;m<models;++m){
            const auto *table=step+42*(b*n_tables+m%n_tables);
            auto e=decode(*links++),f=decode(*links++);
            for(int j=0;j<words;++j){
                const auto *q=input+6*(b*words+j);
                int p[6]={0,2,4,6,8,10};
                bool wait[6]={};
                for(int tick=0;tick<5;++tick){
                    int x[6];
                    for(int i=0;i<6;++i){
                        int d=(q[tick]&&!wait[i]) ? table[7*i+q[tick]-1] : 0;
                        x[i]=(p[i]+13+d)%13;
                    }
                    bool pause[6]={},block[6]={};
                    auto update=[&](Edge h){
                        if(h.op && x[h.a]==x[h.b]){
                            bool* signal=h.op==1 ? block : pause;
                            signal[h.a]=signal[h.b]=true;
                        }
                    };
                    update(e);update(f);
                    for(int i=0;i<6;++i){
                        if(!block[i])p[i]=x[i];
                        wait[i]=!wait[i]&&pause[i];
                    }
                }
                int count=0;
                for(int i:p)count+=((i-q[5]+13)%13)<4;
                *result++=T(count);
            }
        }
    }
}
