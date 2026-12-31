// Compute fresh Sticky choices, then scan candidate utility in one pass per edit.
#include <algorithm>
#include <cstdint>
using B=std::uint8_t;
extern "C" void fresh(const B* first, const B* offers, int length, int width, B* result) {
    for (int r=0;r<length;r++){
        const B* row=offers+r*6;
        B* out=result+r*width;
        std::copy_n(first+row[0]*width,width,out);
        for(int k=1;k<6;k++){
            const B* alternatives=first+row[k]*width;
            for(int j=0;j<width;j++) if ((row[k] & (1<<out[j]))==0) out[j]=alternatives[j];
        }
    }
}
extern "C" void scan(const B* first, const float* weights, int length, int width, double* result){
    std::fill_n(result,width,0.);
    for (int k=0;k<length;k++){
        const float* w=weights+8*k;
        const B* winners=first+k*width;
        for(int j=0;j<width;j++) result[j]+=w[winners[j]];
    }
}
