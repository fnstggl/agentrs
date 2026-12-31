// Relational evidence from a paid prefix. No item index or seed features.
#include <algorithm>
#include <cmath>
#include <vector>
extern "C" int describe(int batch,int n,int length,int keys,int width,const int *x,const int *y,
                        const int *pairs,double *out){
    if(keys<2||keys>30||batch<1||width<1||n<2||length<3)return 1;
    for(int d=0;d<batch;d++){
        int uni[30][10]{};
        int duo[30][30][20]{};
        int echo[30][30][8]{};
        int h=0;
        for(int i=0;i<2*length;++i)h+=y[i];
        h=int(h>length);
        int freq=0,rep=0,rephit=0;
        for(int j=2;j<n;++j){
            int last[30];
            std::fill(last,last+keys,-1);
            for(int i=j*length;i<(j+1)*length;i++){
                int a=x[i],r=y[i]^h;
                freq+=r;
                int pos=std::min(3,4*(i%length)/length);
                uni[a][2*pos+r]++;
                uni[a][8+r]+=last[a]>=0;
                if(last[a]>=0){rep++;rephit+=r;}
                for(int u=j*length;u<i;u++){
                    int b=x[u];
                    if(a==b)continue;
                    int delta=i-u;
                    int bin=(delta==1?0:delta<=3?1:delta<=7?2:3);
                    int code=2*(y[u]^h)+r;
                    duo[b][a][4*bin+code]++;
                    if(u%length<3)duo[b][a][16+code]++;
                    if(last[a]>=0&&last[a]<u&&last[b]==u){
                        int triple=4*(y[last[a]]^h)+code;
                        echo[a][b][triple]++;
                    }
                }
                last[a]=i;
            }
        }
        for(int q=0;q<width;q++){
            int a=*pairs++,b=*pairs++;
            if(a<0||a>=keys||b<0||b>=keys)return 2;
            auto row=out;
            for(int dir=0;dir<2;dir++){
                for(int v:uni[a])*out++=std::sqrt(v)*.5;
                for(int v:duo[a][b])*out++=std::sqrt(v);
                for(int v:echo[a][b])*out++=std::sqrt(v);
                std::swap(a,b);
            }
            *out++=freq/double(n*length);
            *out++=rep/double(n*length);
            *out++=rephit/double(std::max(1,rep));
            *out++=n/32.;
            if(out-row!=80)return 3;
        }
        x+=n*length;y+=n*length;
    }
    return 0;
}
