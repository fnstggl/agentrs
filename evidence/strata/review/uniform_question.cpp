// Uniform atom weights only. Use integer goal frequencies for all credits.
// Reproduce floating-point tie resolution in last-occurrence bin order.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>

extern "C" int summarize(int n, int cols, const std::int16_t* q,
                         const std::int16_t* y, double* out,
                         int* exact) {
    if (n<1 || n>128 || cols<2 || cols>50) return 1;
    for(int i=0;i<n*cols;++i) if(q[i]<0 || q[i]>32) return 2;
    for(int i=0;i<n*16;++i) if(y[i]<0 || y[i]>48) return 3;
    double unit=1./n;
    double mass[129]{};
    for(int k=0;k<n;++k) mass[k+1]=mass[k]+unit;
    constexpr int K=33*33;
    std::array<int,K> key{};
    int group[128], order[128], members[128][128];
    std::array<int,128> size{};
    for(int both=0;both<=1;++both) for(int j=0;j<cols;++j) {
        int g=0;
        for(int i=n-1;i>=0;--i) {
            int k=33*q[i*cols+1]*both+q[i*cols+j];
            if(!key[k]) {
                order[g]=k;
                size[g]=0;
                key[k]=++g;
            }
            group[i]=key[k]-1;
        }
        for(int i=0;i<n;++i) members[group[i]][size[group[i]]++]=i;
        double entropy=0., collision=0., sample=0., numeric=0.;
        int majority=0, best=0;
        for(int b=0;b<g;++b) {
            key[order[b]]=0;
            int z=size[b];
            double w=mass[z];
            entropy-=w*std::log2(w);
            collision+=w*w;
            if(z==1) {
                majority+=16;
                sample+=unit;
                best+=16;
                numeric+=unit;
                continue;
            }
            int tally[16][49]{};
            int high[16]{};
            for(int l=0;l<z;++l) {
                auto row=y+16*members[b][l];
                for(int t=0;t<16;++t) {
                    int count=++tally[t][row[t]];
                    high[t]=std::max(count,high[t]);
                }
            }
            majority+=std::accumulate(high,high+16,0);
            int opt=0;
            double opt_fp=0., avg=0.;
            for(int l=0;l<z;++l) {
                auto row=y+16*members[b][l];
                int matches=0;
                double integrated=0.;
                for(int t=0;t<16;++t) {
                    int same=tally[t][row[t]];
                    matches+=same;
                    integrated+=mass[same];
                }
                opt=std::max(opt,matches);
                opt_fp=std::max(opt_fp,integrated);
                avg+=integrated*(unit/w);
            }
            best+=opt;
            if(z==2) {
                numeric+=unit+unit*((opt-16)/16.);
                sample+=w-unit*((32-opt)/16.);
            } else {
                numeric+=opt_fp/16.;
                sample+=avg/16.;
            }
        }
        const int index=both*cols+j;
        exact[index]=best;
        double* f=out+7*index;
        f[0]=g==1?0.:std::max(entropy,0.);
        f[1]=g==1?1.:std::min(collision,1.);
        f[2]=g;
        f[3]=g==1?1.:std::min(mass[*std::max_element(size.begin(),size.begin()+g)],1.);
        f[4]=majority/(16.*n);
        f[5]=std::min(sample,1.);
        f[6]=std::min(numeric,1.);
        if(std::abs(f[6]-best/(16.*n))>1e-13 || f[5]>f[6]+1e-13 ||
           f[6]>f[4]+1e-13) return 4;
    }
    return 0;
}
