// Execute legal interval updates for each proposed local replacement.
// All tables contain public expression evaluations on the current evidence.
#include <algorithm>
#include <cstdint>
#include <cstdlib>

extern "C" int interval_cost(int width, int rows, int count, const int16_t* signals,
                             const int16_t* observed, const int32_t* edits, int32_t* cost) {
    if (width < 1 || width > 4096 || rows < 8 || rows > 256 || rows % 8 ||
            count < 1 || count > 65536) return -1;
    for (int i=0; i<count; ++i, edits+=6, cost+=2) {
        for (int s=0; s<4; ++s) if (edits[s]<0 || edits[s]>=width) return -2;
        const int r=edits[4], s=edits[5];
        if (r < -1 || r > 1 || s < -1 || s > 2) return -3;
        auto g=signals+edits[0]*rows, p=signals+edits[1]*rows;
        auto h=signals+edits[2]*rows, q=signals+edits[3]*rows;
        int plus=0, minus=0;
        for (int t=0; t<rows; t+=8) {
            int a=0,b=0;
            for (int j=t; j<t+8; ++j) {
                int ref=(r==-1?0:(r==0?a:b));
                int u=p[j]+(g[j]>ref ? 0 : a);
                int cond=(s==-1?0:(s==0?a:(s==1?b:u)));
                int v=q[j]+(h[j]>cond ? 0 : b);
                plus+=std::abs(observed[j]-(u-v));
                minus+=std::abs(observed[j]+(u-v));
                a=u;
                b=v;
            }
        }
        cost[0]=plus;
        cost[1]=minus;
    }
    return 0;
}
