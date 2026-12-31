// A forbidden quartet marks every superset. Propagate a packed truth table.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>

using Word = std::uint64_t;
using I = std::int64_t;
using Table = std::array<Word,1024>;

static int witness(Table flags, int size) {
    constexpr Word lower[] = {0x5555555555555555ULL,0x3333333333333333ULL,
        0x0f0f0f0f0f0f0f0fULL,0x00ff00ff00ff00ffULL,
        0x0000ffff0000ffffULL,0x00000000ffffffffULL};
    int n=1<<(size-6);
    for (int j=0;j<n;++j)
        for (int b=0;b<6;++b) flags[j]|=(flags[j]&lower[b])<<(1<<b);
    for (int step=1;step<n;step*=2)
        for (int j=0;j<n;j+=2*step)
            for(int k=0;k<step;++k) flags[j+k+step]|=flags[j+k];
    int best=0,count=0;
    for (int j=0;j<n;++j) {
        if (__builtin_popcount(j)+6<=count) continue;
        Word free=~flags[j];
        while (free) {
            int s=(j<<6)+__builtin_ctzll(free);
            int have=__builtin_popcount(s);
            if (have>count) { best=s; count=have; }
            free&=free-1;
        }
    }
    return best;
}

static I triple(const I *a,const I *b,const I *c,int i,int j,int k) {
    return a[i]*(b[j]*c[k]-b[k]*c[j])+a[j]*(b[k]*c[i]-b[i]*c[k])+a[k]*(b[i]*c[j]-b[j]*c[i]);
}

static bool conflict(const I *z,int n,int i,int j,int k,int l) {
    I det=0,plus=0,minus=0;
    int q[]={i,j,k,l,i,j,k};
    for (int r=0;r<4;++r) {
        I one=triple(z,z+n,z+3*n,q[r+1],q[r+2],q[r+3]);
        I two=-triple(z,z+n,z+2*n,q[r+1],q[r+2],q[r+3]);
        det+=z[2*n+q[r]]*(r%2?-one:one);
        plus+=std::abs(one+two);
        minus+=std::abs(one-two);
    }
    return 151*std::max(plus,minus)<100*std::abs(det);
}

extern "C" int evaluate(const I *z,int n,int *mask) {
    if (n!=8 && n!=16) return -1;
    for (int a=0;a<4*n;++a) if (z[a]<0 || z[a]>816) return -1;
    int bit=0;
    Table flags{};
    for (int i=0;i<n-3;++i)
        for (int j=i+1;j<n-2;++j)
            for (int k=j+1;k<n-1;++k)
                for (int l=k+1;l<n;++l) {
                    bool mark=conflict(z,n,i,j,k,l);
                    mask[bit++]=mark;
                    if (mark) {
                        int t=(1<<i)+(1<<j)+(1<<k)+(1<<l);
                        flags[t>>6]|=1ULL<<(t&63);
                    }
                }
    return witness(flags,n);
}
