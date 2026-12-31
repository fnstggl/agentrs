// Exact census given an auxiliary shortlist for each reference position.
// The two 8-bit automata score LCS and semi-global edit prefixes.
#include <cstdint>
#include <algorithm>

namespace {
template<bool edit>
int fit(const uint8_t *cols,const uint8_t *x,const int8_t *y,int first,int last) {
    int total=0;
    for(int i=first;i<last;i+=12) {
        uint8_t p=255,n=0;
        int d=8;
        for(int j=i;j<i+12;j++) {
            uint8_t m=cols[x[j]];
            int score;
            if constexpr(edit) {
                uint8_t a=m|n;
                uint8_t same=(((a&p)+p)^p)|a;
                uint8_t plus=n|~(same|p),minus=p&same;
                d+=(plus>>7)-(minus>>7);
                // No boundary insertion at bit zero. A fresh suffix is free.
                p=(minus<<1)|~(same|(plus<<1));
                n=(plus<<1)&same;
                score=8-d;
            } else {
                uint8_t b=m|n;
                n=b&~(b-((n<<1)|1));
                score=__builtin_popcount(n);
            }
            int error=score-y[j];
            if(error>1 || error< -1)return -1;
            total+=error==0;
        }
    }
    return total;
}
template<bool edit>
struct Search {
    int width;
    const uint8_t *shortlist,*x;
    const int8_t *y;
    int *out;
    uint8_t cols[10]={};
    int count=0;
    void visit(int pos,int id) {
        if(pos==8) {
            int z=fit<edit>(cols,x,y,0,192);
            if(z<0)return;
            int u=fit<edit>(cols,x,y,192,384);
            out[3*count]=id;
            out[3*count+1]=z;
            out[3*count+2]=u<0?-1:z+u;
            count++;
            return;
        }
        uint8_t flag=1u<<pos;
        for(int j=0;j<width;j++) {
            int a=shortlist[(pos*width+j)*2],b=shortlist[(pos*width+j)*2+1];
            cols[a]|=flag; cols[b]|=flag;
            visit(pos+1,id*width+j);
            cols[a]^=flag; cols[b]^=flag;
        }
    }
};
}
extern "C" int census(int mode,int width,const uint8_t *s,
                       const uint8_t *x,const int8_t *y,int *out) {
    if(width<1 || width>5 || mode<0 || mode>1)return -1;
    for(int j=0;j<width*16;j+=2)
        if(s[j]>9 || s[j+1]>9 || s[j]==s[j+1])return -1;
    for(int j=0;j<384;j++)if(x[j]>9 || y[j]< -1 || y[j]>9)return -1;
    if(mode) {
        Search<true> w{width,s,x,y,out};
        w.visit(0,0);
        return w.count;
    }
    Search<false> w{width,s,x,y,out};
    w.visit(0,0);
    return w.count;
}
