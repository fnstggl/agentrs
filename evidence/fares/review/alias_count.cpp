// Enumerate balanced completions, recording complete counts by #matches.
// No test answers enter this scanner.
#include <cstdint>
#include <vector>
#include <array>
#include <cstring>
#include <emmintrin.h>
namespace {
using U = std::uint32_t;
using B = std::uint8_t;
constexpr U n = 1u << 17;
constexpr U all = n-1;
std::vector<U> choices(U w, int k){
    std::vector<U> out;
    for (U j=1;j<(1u<<w);++j) if (__builtin_popcount(j)==k) out.push_back(j);
    return out;
}
U deposit(U rank,U mask){
    U taken=0;
    for(U i=1; mask; i<<=1){
        if(rank&i) taken|=mask & -mask;
        mask &= mask-1;
    }
    return taken;
}
}
extern "C" void census(const B* table,const B* obs,U* hist,U* cells,U limit,const B* paired,U* same) {
    const auto ass=choices(9,5),css=choices(8,4);
    const auto get = [&](U j, U x){ return _mm_loadu_si128((const __m128i*)(table+16*(j*n+x))); };
    const auto paired_target = _mm_loadu_si128((const __m128i*)paired);
    __m128i target = _mm_loadu_si128((const __m128i*)obs);
    for(U ab=1; ab<n; ++ab) if (__builtin_popcount(ab)==9){
        __m128i cd[70]; U cs[70];
        for(U j=0;j<70;++j){
            U c=cs[j]=deposit(css[j],all^ab);
            cd[j]=_mm_add_epi8(get(2,c),get(3,all^ab^c));
        }
        for(U ar : ass){
            U a=deposit(ar,ab), b=ab^a;
            auto front = _mm_add_epi8(get(0,a),get(1,b));
            auto want = _mm_sub_epi8(target,front);
            auto paired_want = _mm_sub_epi8(paired_target,front);
            for(U j=0;j<70;++j) {
                U h=__builtin_popcount(_mm_movemask_epi8(_mm_cmpeq_epi8(want,cd[j])));
                if (_mm_movemask_epi8(_mm_cmpeq_epi8(paired_want,cd[j]))==65535) {
                    U pos=++same[0];
                    if(pos<=2){
                        same[3*pos-2]=a; same[3*pos-1]=b; same[3*pos]=cs[j];
                    }
                }
                U ix=hist[h]++;
                if(ix<limit){
                    U* dest=cells+3*(h*limit+ix);
                    dest[0]=a; dest[1]=b; dest[2]=cs[j];
                }
            }
        }
    }
}
