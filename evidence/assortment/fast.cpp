// Build the public permutation and top-choice tables from scratch.
#include <algorithm>
#include <array>
#include <cstdint>
extern "C" void prepare(unsigned char* p,unsigned char* best){
    std::array<int,8> r={0,1,2,3,4,5,6,7};
    int k=0;
    do{
        std::copy(r.begin(),r.end(),p+8*k);
        for(int m=1;m<256;m++){
            for(int j:r) if(m&(1<<j)){best[40320*m+k]=j;break;}
        }
        k++;
    }while(std::next_permutation(r.begin(),r.end()));
}
