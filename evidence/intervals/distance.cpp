// Exact arithmetic edit distances for every wiring. Signals are paid traces.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <vector>

// Inputs are first-row-compatible [P,Q,sign], four parent signal indices.
// Outputs per wiring are [distance,G,P,H,Q,sign]. Five work counters.
extern "C" int interval_distance(int width,int ticks,int count,const int16_t *signals,
    const int16_t *reports,const int32_t *pairs,const int32_t *parent,
    int32_t *best,int64_t *work) {
    if (width<1 || width>3075 || ticks<8 || ticks>256 || ticks%8 || count<0) return -1;
    for (int j=0;j<4;++j) if (parent[j]<0 || parent[j]>=width) return -2;
    std::fill(best,best+12*6,-1);
    std::fill(work,work+5,0);
    for (int j=0;j<12;++j) best[j*6]=5;
    const int words=(width+63)/64;
    auto cell = [=](int t,int ref){ return (t*19+ref+9)*words; };
    std::vector<uint64_t> gt(ticks*19*words,0);
    for (int i=0;i<width;++i) for (int t=0;t<ticks;++t) {
        int x=signals[i*ticks+t];
        if (x< -9 || x>9) return -3;
        for (int ref=-9;ref<x;++ref) gt[cell(t,ref)+i/64] |= uint64_t(1)<<(i%64);
    }
    std::array<uint64_t,49> compatible{};
    for (int i=0;i<count;++i,pairs+=3) {
        int p=pairs[0],q=pairs[1],sign=pairs[2];
        if (p<0 || q<0 || p>=width || q>=width || (sign!=1 && sign!=-1)) return -4;
        int cost=(p!=parent[1])+(q!=parent[3]);
        auto add=signals+p*ticks, sub=signals+q*ticks;
        for (int r=-1;r<=1;++r) for (int s=-1;s<=2;++s) {
            int32_t *out=best+6*((r+1)*4+(s+1));
            // Try the unchanged trigger first. Later choices cost at least one.
            for (int j=0;j<width;++j) {
                int g = j==0 ? parent[0] : (j==parent[0] ? 0 : j);
                int bound = cost+(j!=0);
                if (bound>=out[0]) { work[0]+=width-j; break; }
                ++work[1];
                auto check=signals+g*ticks;
                std::fill_n(compatible.begin(),words,~uint64_t(0));
                if (width%64) compatible[words-1]=(uint64_t(1)<<(width%64))-1;
                int a=0,b=0;
                bool alive=true;
                for (int t=0;t<ticks;++t) {
                    ++work[2];
                    if (!(t%8)) a=b=0;
                    int ref=r<0 ? 0 : (r==0 ? a : b);
                    int u=add[t]+(check[t]>ref ? 0 : a);
                    int v=u-sign*reports[t];
                    if (v!=sub[t] && v!=sub[t]+b) { alive=false; break; }
                    if (b!=0) {
                        bool clear=v==sub[t];
                        int cut=s<0 ? 0 : (s==0 ? a : (s==1 ? b : u));
                        if (cut< -9 || cut>=9) {
                            if (clear!=(cut< -9)) { alive=false; break; }
                        } else {
                            auto mask=gt.data()+cell(t,cut);
                            uint64_t any=0;
                            for (int w=0;w<words;++w) {
                                compatible[w] &= clear ? mask[w] : ~mask[w];
                                any |= compatible[w];
                            }
                            work[3]+=words;
                            if (!any) { alive=false; break; }
                        }
                    }
                    a=u; b=v;
                }
                if (!alive) continue;
                ++work[4];
                int h=parent[2];
                if (!(compatible[h/64]&(uint64_t(1)<<(h%64)))) {
                    int w=0;
                    while (w<words && !compatible[w]) ++w;
                    if (w==words) return -5;
                    h=64*w+__builtin_ctzll(compatible[w]);
                }
                int distance=bound+(h!=parent[2]);
                if (distance<out[0]) {
                    out[0]=distance; out[1]=g; out[2]=p; out[3]=h; out[4]=q; out[5]=sign;
                }
            }
        }
    }
    return 0;
}
