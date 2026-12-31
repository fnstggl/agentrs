// Search a balanced two-sided assignment. Fitness is distance in join counts.
// No rendering or goal calls. Every state, including repeats, counts.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

using Binding = std::array<int,18>;

static int mismatch(const Binding& edge, int n, const int* seq, int m, const int* code, bool fuse) {
    int pred[32];
    for (int i=0;i<n;++i,seq+=17) {
        int s=0;
        for (int k=1;k<seq[0];++k) {
            if (edge[seq[k]]%3==edge[seq[k+1]]/3) {
                ++s;
                k+=fuse;
            }
        }
        pred[i]=s;
    }
    int best=1000000;
    for (int h=0;h<m;++h,code+=n) {
        int d=0;
        for (int i=0;i<n;++i) {
            int u=pred[i]-code[i];
            d+=u*u;
            if (d>=best) break;
        }
        best=std::min(best,d);
    }
    return best;
}

extern "C" int search(int n,const int* seq,int m,const int* code,int fuse,
                      int runs,int states,uint32_t seed,int* result) {
    if (n<2 || n>32 || m<1 || !(runs>0 && states>0)) return -1;
    for (int i=0;i<n;++i) {
        int size=seq[17*i];
        if (size<1 || size>16) return -1;
        for (int k=1;k<=size;++k) if (seq[17*i+k]<0 || seq[17*i+k]>=18) return -1;
    }
    std::mt19937 rng(seed);
    std::vector<double> temp(states);
    for (int i=0;i<states;++i) temp[i]=(0.3*n+0.75)*std::exp(-5.5*i/states);
    int kept=0;
    for (int r=0;r<runs;++r) {
        Binding a;
        for (int i=0;i<18;++i) a[i]=i%9;
        std::shuffle(a.begin(),a.end(),rng);
        int loss=mismatch(a,n,seq,m,code,fuse);
        int low=loss;
        auto best=a;
        for (int t=1;t<states;++t) {
            int i=rng()%18,j=rng()%18;
            while (a[j]==a[i]) j=rng()%18;
            std::swap(a[i],a[j]);
            int d=mismatch(a,n,seq,m,code,fuse);
            if (d<=loss || std::exp((loss-d)/temp[t])>(rng()+0.5)/4294967296.) {
                ++kept;
                loss=d;
                if (d<low) {best=a;low=d;}
            } else std::swap(a[i],a[j]);
        }
        *(result++)=low;
        for (int v:best) *(result++)=v;
    }
    return kept;
}
