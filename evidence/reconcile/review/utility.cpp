// Replay public synthetic ports from Python's MT19937 starting state.
// Draw every replacement, including replacements that are discarded.
#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
#include <sstream>

namespace {
using byte=std::uint8_t;
using Event=std::array<int,27>;
struct Stream {
    std::mt19937 engine;
    int digit(int n) {
        unsigned x;
        do x=engine()>>(n==2?30:29); while(x>=unsigned(n));
        return x;
    }
    Event next() {
        Event out;
        for(auto &v:out) v=digit(4);
        return out;
    }
};
}
extern "C" int review_pool(const std::uint32_t* start,const byte* law,byte* rows,byte* status) {
    Stream rng;
    std::stringstream repr;
    for(int i=0;i<625;++i) repr<<start[i]<<' ';
    if(!(repr>>rng.engine)) return 1;
    for(int t=0;t<46;++t,rows+=36) {
        int linked=rng.digit(2);
        Event original=rng.next(),other=rng.next();
        std::copy(original.begin(),original.end(),rows);
        for(int j=0;j<9;++j) {
            int swap=rng.digit(5);
            Event fresh=rng.next();
            const Event &src=swap>=3?fresh:(linked?original:other);
            int a=src[9+law[1+j]], b=law[10+j];
            rows[27+j]=law[0]==1?std::abs(a-src[18+b]):law[0]==2?std::max(a,src[b]):a;
        }
        status[t]=linked;
    }
    return 0;
}
