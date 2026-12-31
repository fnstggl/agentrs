// Evaluate all field substitutions on the two public roots. No learned state.
#include <cstdint>
extern "C" void match(int n,int count,const uint8_t*pages,const uint8_t*expected,
                      const uint8_t*words,int*result){
    for(int i=0;i<count;i++,words+=19,result+=4){
        for(int t=0;t<n;t++){
            const uint8_t *a=pages+50*t,*b=a+25;
            int r=b[0],s=(r+1)&3;
            if(words[0]){
                r=a[0];s=(r+1)&3;
                for(int j=1;j<19;j++){
                    auto p=a+1+4*words[j];
                    r=p[r];s=p[s];
                }
            }
            for(int j=1;j<19;j++){
                auto p=b+1+4*words[j];
                r=p[r];s=p[s];
            }
            result[(4+expected[2*t]-r)&3]++;
            result[(4+expected[2*t+1]-s)&3]++;
        }
    }
}
