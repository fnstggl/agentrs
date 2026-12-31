// Independent typed dependency lists for all proposed partial graphs.
#include <cstdint>
using I=std::int8_t;

extern "C" void compose(int n,int count,int width,const I* table,const I* dependencies,
                        const I* orders,I* z) {
    for(int i=0;i<n;++i,dependencies+=15){
        int left[15],right[15],kind[15],size=0,l=0;
        for(int a=0;a<6;++a) for(int b=a+1;b<6;b++,l++) if(dependencies[l]){
            left[size]=a;right[size]=b;kind[size++]=dependencies[l];
        }
        for(int j=0;j<count;j++){
            const I* w=orders+j*width;
            int pos[6]={0,2,4,6,8,10},delay=0;
            for(int step=0;step<width-1;step++){
                int next[6],mark[3]={};
                for(int k=0;k<6;k++){
                    int d=(delay>>k&1)?0:table[k*8+w[step]];
                    int u=pos[k]+d;
                    next[k]=u<0?12:u==13?0:u;
                }
                for(int k=0;k<size;k++){
                    int a=left[k],b=right[k];
                    if(next[a]==next[b]) mark[kind[k]]|=(1<<a)|(1<<b);
                }
                for(int k=0;k<6;k++) if(!(mark[1]>>k&1)) pos[k]=next[k];
                delay=mark[2]&~delay;
            }
            int ans=0;
            for(int k=0;k<6;k++){
                int d=pos[k]-w[width-1];
                ans+=(d<-9 || (d>=0 && d<4));
            }
            *z++=ans;
        }
    }
}
