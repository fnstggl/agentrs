// Two starting records packed in one nibble. No simulator or learner code.
#include <array>
#include <cstdint>
#include <vector>
#include <algorithm>
using Byte=uint8_t;

extern "C" int votes(int n, int nwords, const int* streams, const int* expected,
                    const uint8_t* candidates, int* out){
    if(n<1 || n>32 || nwords<=0)return -1;
    uint8_t next[256][16]{};
    for(int col=0;col<256;col++)for(int v=0;v<16;v++)
        next[col][v]=((col>>(2*(v&3)))&3)+4*((col>>(v/2&6))&3);
    for(int i=0;i<n;i++){
        auto start=streams+i*14;
        for(int j=0;j<nwords;j++){
            auto path=candidates+j*19;
            int a=path[0]?0:7;
            int root=start[a+6];
            int cur=root+4*((root+1)&3);
            for(;a<14;a+=7){
                auto code=start+a;
                for(int k=1;k<=18;k++)cur=next[code[path[k]]][cur];
            }
            out[4*j+((expected[2*i]-(cur&3))&3)]++;
            out[4*j+((expected[2*i+1]-(cur>>2))&3)]++;
        }
    }
    return nwords;
}
