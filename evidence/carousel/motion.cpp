// Bounded batch simulator for proposals, only after shape and range checks in Python.
#include <cstdint>
using Small = std::int8_t;

template<int mode>
static inline int final_count(const Small* rule,const Small* word,int width) {
    int x[6]={0,2,4,6,8,10},held=0;
    for(int step=0;step<width-1;++step){
        int next[6],seen=0,twice=0,c=word[step];
        for(int j=0;j<6;++j){
            int change=c && !(held & (1<<j)) ? rule[7*j+c] : 0;
            int z=x[j]+change;
            next[j]=z<0?12:(z==13?0:z);
            if constexpr(mode) {
                int mask=1<<next[j];
                twice|=seen&mask;
                seen|=mask;
            }
        }
        int lock=0;
        for(int j=0;j<6;++j){
            int both=(twice>>next[j])&1;
            if(mode!=1 || !both) x[j]=next[j];
            if constexpr(mode==2) lock|=both<<j;
        }
        held=lock&~held;
    }
    int total=0;
    for(int j=0;j<6;++j){
        int diff=x[j]-word[width-1];
        total+= diff < -9 || (diff>=0 && diff<4);
    }
    return total;
}

extern "C" void observe(int banks,int count,int width,const Small* rows,const Small* words,Small* out){
    for(int b=0;b<banks;++b){
        const Small* r=rows+43*b;
        for(int i=0;i<count;++i){
            const Small* w=words+width*i;
            *out++=r[0]==0?final_count<0>(r,w,width):
                   r[0]==1?final_count<1>(r,w,width):final_count<2>(r,w,width);
        }
    }
}
