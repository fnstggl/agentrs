// Independent single-preset reader. Labels and floating point calculations
// are handled separately. The row is [mode, source, speed, ..., older].
#include <cstdint>
#include <algorithm>
using namespace std;
extern "C" void read_orders(int batches, int candidates, int orders, const int32_t *a,
                            const int32_t *x, int32_t *z){
    for(int h=0;h<batches;h++){
        for(int i=0;i<candidates;i++,a+=86){
            for(int q=0;q<orders;q++){
                int v[2][5]{};
                for(int t=0;t<6;t++){
                    int c=x[6*q+t], total=0;
                    int tmp[5];
                    const int *u=v[(t+1)%2], *prev=v[t%2];
                    for(int j=0;j<5;j++){
                        int feed=u[j];
                        if(a[0]==3)feed=(feed+prev[a[81+j]]+1)>>1;
                        int speed=a[j+6];
                        int base=((4-speed)*feed+2)>>2;
                        if(c & (32<<a[1+j]))base+=speed*2;
                        tmp[j]=base;
                        if(c & (1<<j))total+=base;
                    }
                    copy(tmp,tmp+5,v[t%2]);
                    *z++=total;
                }
            }
        }
        x+=orders*6;
    }
}
