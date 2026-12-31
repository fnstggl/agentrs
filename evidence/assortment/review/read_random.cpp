// The proposal order uses this standard library's shuffle. Export indices and raw randomness only.
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <random>
extern "C" void stream(int seed, int groups, int* order, int length, std::uint32_t* output){
    std::mt19937 r(seed);
    std::iota(order,order+groups,0);
    std::shuffle(order,order+groups,r);
    for(int i=0;i<length;i++) output[i]=r();
}
