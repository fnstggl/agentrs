// One table per episode with alternatives described by at most two typed dependencies.
#include <cstdint>
using I=std::int8_t;

static int response(const I* t,const I* edges,const I* word,int width) {
    int x[6]={0,2,4,6,8,10},held=0;
    for(int j=0;j<width-1;j++){
        int next[6],cancel=0,stay=0;
        for(int k=0;k<6;k++){
            int v=x[k]+((held>>k)&1?0:t[k*8+word[j]]);
            next[k]=v<0?12:v>12?0:v;
        }
        for(int r=0;r<6;r+=3) {
            if(!edges[r]) continue;
            int l=edges[r+1],u=edges[r+2];
            if(next[l]!=next[u]) continue;
            int both=(1<<l)|(1<<u);
            if(edges[r]==1) cancel|=both;
            else stay|=both;
        }
        for(int k=0;k<6;k++) if(!(cancel>>k&1)) x[k]=next[k];
        held=stay&~held;
    }
    int ans=0;
    for(int k=0;k<6;k++) {
        int d=x[k]-word[width-1];
        ans+=(d<-9 || (d>=0 && d<4));
    }
    return ans;
}

extern "C" void contacts(int batch,int n,int count,int width,
                         const I* tables,const I* edits,const I* orders,I* z){
    for(int i=0;i<batch;i++,orders+=count*width)
        for(int j=0;j<n;j++,tables+=48,edits+=6)
            for(int k=0;k<count;k++)
                *z++=response(tables,edits,orders+k*width,width);
}
