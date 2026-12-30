// Exact empirical risk minimizer over all old operations with arbitrary
// rebinding, both input polarities, and one OR two learned children.
// For each wiring any mask can be scored from the eight signed vote counts.
#include <array>
#include <cstdint>
#include <climits>
#include <cstdlib>
#include <algorithm>
extern "C" void best(const int32_t *w, int count, const uint8_t *x, int cols,
                     const uint8_t *y, int rows, const uint8_t *allowed,
                     int size, int64_t *out) {
    int err = INT_MAX;
    int64_t steps=0, fits=0, ties=0;
    for (int i=0;i<count;++i) {
        std::array<int,8> v{};
        int floor=0;
        const int a=w[i*3], b=w[i*3+1], c=w[i*3+2];
        for (int j=0;j<rows;++j) {
            const auto u=x+j*cols;
            const int k=4*u[a]+2*u[b]+u[c];
            ++steps;
            const int sign=2*y[j]-1;
            if (sign*v[k]<0) ++floor;
            v[k]+=sign;
            if (floor>err) break;
        }
        if (floor>err) continue;
        for (int m=0;m<size;++m) {
            ++fits;
            int loss=floor;
            for (int k=0;k<8;++k) {
                if ((v[k]>0)!=bool(allowed[m]&(1<<k))) loss+=std::abs(v[k]);
            }
            if (loss<err) {
                ties=0;
                out[0]=i;
                out[1]=allowed[m];
                err=loss;
            }
            ties+=loss==err;
        }
    }
    out[2]=err; out[3]=steps; out[4]=fits; out[5]=ties;
}

// Independent cold upper-resource comparator. No device-specific cache.
// Try arbitrary ternary factors on either side and unconstrained output masks.
// Expressions listed modulo inversion of each inner node and slot exchange.
extern "C" int complete(const uint8_t *X, const uint8_t *Y, int rows,
                        const uint8_t *masks,int nm,int32_t *out,int cap,
                        int64_t* stats) {
    // Each byte lists the 8 raw wires. Generate all disjoint 3-tuples.
    std::array<int,56> abc{};
    int count=0;
    std::array<std::array<uint8_t,256>,56> inputs{};
    for (int i=0;i<8;++i) for (int j=i+1;j<8;++j) for (int k=j+1;k<8;++k) {
        abc[count]=(1<<i)|(1<<j)|(1<<k);
        for(int t=0;t<rows;++t)
            inputs[count][t]=4*((X[t]>>i)&1)+2*((X[t]>>j)&1)+((X[t]>>k)&1);
        ++count;
    }
    int n=0;
    auto scan=[&](int a,int b,int c,int m,int h){
        unsigned z=0,o=0;
        ++stats[0];
        for(int t=0;t<rows;++t) {
            auto p=a<0?((X[t]>>(-1-a))&1):((m>>inputs[a][t])&1);
            auto q=b<0?((X[t]>>(-1-b))&1):((h>>inputs[b][t])&1);
            auto r=(X[t]>>c)&1;
            unsigned bit=1u<<(4*p+2*q+r);
            if(Y[t]) o|=bit; else z|=bit;
            if(o&z) {stats[1]+=t+1;return;}
        }
        stats[1]+=rows;
        if(n<cap) {
            int32_t *f=out+7*n;
            f[0]=a;f[1]=b;f[2]=c;f[3]=m;f[4]=h;f[5]=o;f[6]=z;
        }
        ++n;
    };
    for(int a=0;a<8;++a) for(int b=a+1;b<8;++b)
        for(int c=b+1;c<8;++c) scan(-1-a,-1-b,c,0,0);
    for(int i=0;i<56;++i) {
        for(int b=0;b<8;++b) if(!(abc[i]>>b&1))
            for(int c=b+1;c<8;++c) if(!(abc[i]>>c&1))
                for(int m=0;m<nm;++m) scan(i,-1-b,c,masks[m],0);
        for(int j=i+1;j<56;++j) if(!(abc[i]&abc[j]))
            for(int c=0;c<8;++c) if(!((abc[i]|abc[j])>>c&1))
                for(int m=0;m<nm;++m) for(int h=0;h<nm;++h)
                    scan(i,j,c,masks[m],masks[h]);
    }
    return n;
}
