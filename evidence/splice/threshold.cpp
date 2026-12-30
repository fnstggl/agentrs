// Optimize one monotone threshold per goal over every subset of at most 16 bits.
#include <algorithm>
#include <cstdint>
extern "C" int threshold(int n,int width,const std::uint16_t *later,
                         const std::int32_t *margin,std::int32_t *out) {
    if(width<1 || width>16 || n<1 || n>(1<<width) || !later || !margin || !out)
        return -1;
    for(int i=0;i<n;++i) if(later[i]>=(1<<width)) return -1;
    for(int j=0;j<64;++j) {
        long long limit=0;
        for(int i=0;i<n;++i) {
            long long v=margin[i*64+j];
            limit+=v>0?v:-v;
        }
        if(limit>2000000000) return -1;
    }
    std::fill_n(out,3*64,0);
    // Threshold r means popcount(mask & replies) >= r. Empty upper tail first.
    for(int j=0;j<64;++j) out[128+j]=1;
    for(unsigned mask=0;mask<(1u<<width);++mask) {
        alignas(64) int counts[17][64]{},current[64]{};
        for(int i=0;i<n;++i) {
            int *bucket=counts[__builtin_popcount(unsigned(later[i])&mask)];
            for(int j=0;j<64;++j) bucket[j]+=margin[64*i+j];
        }
        for(int r=__builtin_popcount(mask);r>=0;--r) {
            for(int j=0;j<64;++j) {
                current[j]+=counts[r][j];
                if(current[j]>out[j]) {
                    out[j]=current[j];
                    out[64+j]=mask;
                    out[128+j]=r;
                }
            }
        }
    }
    return 1<<width;
}
