// Materialize every one-step map on (predecessor, cursor) separately for each public page.
#include <cstdint>
using Byte=uint8_t;
extern "C" int votes(int n,int count,const int*x,const int*y,const Byte*pool,int*v){
    if(n<=0||n>32||count<=0)return -1;
    for(int i=0;i<n;i++){
        auto pair=x+i*50;
        Byte next[2][2][30][16];
        for(int page=0;page<2;page++){
            const int *p=pair+25*page+1;
            int j=0;
            for(int a=0;a<6;a++)for(int b=0;b<6;b++)if(a!=b){
                for(int u=0;u<16;u++){
                    int c=u%4,ref=p[4*a+c],alt=p[4*b+c];
                    next[page][0][j][u]=4*c+((ref==c)?alt:ref);
                    next[page][1][j][u]=4*c+((ref==u/4)?alt:ref);
                }
                j++;
            }
        }
        for(int j=0;j<count;j++){
            auto w=pool+10*j;
            int l=pair[0],r=(l+1)%4;
            for(int page=0;page<2;page++){
                l*=5;
                r*=5;
                for(int pos=1;pos<=9;pos++){
                    auto step=next[page][w[0]][w[pos]];
                    l=step[l];r=step[r];
                }
                l%=4;r%=4;
            }
            ++v[4*j+((4+y[i*2]-l)%4)];
            ++v[4*j+((4+y[i*2+1]-r)%4)];
        }
    }
    return count;
}
