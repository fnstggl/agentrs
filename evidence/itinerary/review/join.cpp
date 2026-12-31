// Full forward/backward join on ordered pairs of endpoints under 13 permutations.
// Build from this file alone. The wrapper validates every pointer and length.
#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace {
using u64 = std::uint64_t;
using u32 = std::uint32_t;
using u8 = std::uint8_t;
constexpr u32 H = 10077696;  // 6^9
constexpr u32 B = 4096;
constexpr u32 ENTRIES = 8192;
constexpr u64 LOW = (1ULL<<40)-1;
constexpr u64 MASK = (1ULL<<52)-1;
constexpr u32 ID = (1U<<24)-1;

// Each of 26 lanes has its low bit in 0..25, high bit in 32..57.
// A permutation of four points is affine on F_2^2. The fourth image
// equals the xor of the other three, for every permutation.
struct Step {
    u64 base=0, x=0, y=0;
    u64 at(u64 z) const {
        const u64 a = u32(z)*0x100000001ULL;
        const u64 b = (z>>32)*0x100000001ULL;
        return base ^ (a & x) ^ (b & y);
    }
};

u64 lane(u8 v, int k) { return (u64(v&1) | (u64(v>>1)<<32))<<k; }

u64 encode(u64 q) {
    // Reversible on 52 bits, an uneven distribution can only affect costs.
    u64 a = (q>>32) | (u64(u32(q))<<26);
    a = ((a ^ (a>>23)) * 0x2a9757d39ab57ULL) & MASK;
    a ^= a>>19;
    return (a*0x7d823ff10d381ULL) & MASK;
}

struct Table {
    Step s[6];
    u64 start=0;
    std::array<u32, B+1> index{};
    std::unique_ptr<u64[]> runs;
    template<int levels, bool writing>
    inline void generate(u64 q, u32 id) {
        if constexpr (levels>0) {
            for (u32 i=0;i<6;i++) generate<levels-1,writing>(s[i].at(q), 6*id+i);
        } else {
            const u64 key = encode(q);
            const u32 bucket = key>>40;
            if constexpr (writing) runs[index[bucket]++] = ((key&LOW)<<24) | id;
            else ++index[bucket];
        }
    }
    void populate() {
        runs.reset(new u64[H]);
        generate<9,false>(start,0);
        u32 n=0;
        for (u32 &j:index) { u32 prev=n; n+=j; j=prev; }
        generate<9,true>(start,0);
        for (u32 j=B;j>0;--j) index[j]=index[j-1];
        index[0]=0;
    }
};

void decode(u32 left, u32 right, int* w) {
    for (int j=0;j<9;j++) {
        w[8-j]=left%6; left/=6;
        w[9+j]=right%6; right/=6;
    }
}

struct Join {
    const u8* pages;
    const u8* goals;
    int n;
    u64* output;
    u32 capacity;
    u64 comparisons=0, bridges=0, paid=0, hits=0, saved=0, full=1;
    u64 maximum=0;
    bool accept(u64 a, u64 b) {
        // Every key is exact on the chosen thirteen rows. Verify all
        // n rows directly. Process residual rows first when available.
        if (bridges == 1000000) { full=0; return false; }
        ++bridges;
        int word[18];
        decode(a&ID,b&ID,word);
        for (int i=n-1;i>=0;--i) {
            int v=0,w=1;
            const auto* f=pages+24*i;
            for (int c:word) { v=f[4*c+v]; w=f[4*c+w]; }
            ++paid;
            if (v!=goals[2*i] || w!=goals[2*i+1]) return true;
        }
        ++hits;
        if (saved<capacity) {
            u64 z=0; for (int c:word) z=z*6+c;
            output[saved++]=z;
        }
        return true;
    }

    void run() {
        Table l,r;
        for (int i=0;i<13;i++) {
            l.start |= lane(1,2*i+1);
            r.start |= lane(goals[2*i],2*i)|lane(goals[2*i+1],2*i+1);
            for (int c=0;c<6;c++) {
                const auto* p=pages+24*i+4*c;
                u8 inv[4]{};
                for (int j=0;j<4;j++) inv[p[j]]=j;
                auto add=[i](Step& v, const u8* a) {
                    auto pair=[i](int z) { u64 q=lane(z,2*i); return q|(q<<1); };
                    v.base|=pair(a[0]); v.x|=pair(a[1]^a[0]); v.y|=pair(a[2]^a[0]);
                };
                add(l.s[c],p);
                add(r.s[c],inv);
            }
        }
        l.populate(); r.populate();
        auto heads=std::make_unique<u32[]>(ENTRIES);
        u32 depth=0;
        for (int i=0;i<int(B);i++) depth=std::max(depth,l.index[i+1]-l.index[i]);
        maximum=depth;
        auto next=std::make_unique<u32[]>(depth);
        for (int i=0;i<int(B);i++) {
            const u32 start=l.index[i];
            std::fill_n(heads.get(),ENTRIES,0);
            for (u32 j=start;j<l.index[i+1];j++) {
                u32 bucket=(l.runs[j]>>24)&(ENTRIES-1);
                next[j-start]=heads[bucket];
                heads[bucket]=j-start+1;
            }
            for (u32 j=r.index[i];j<r.index[i+1];j++) {
                const u64 b=r.runs[j];
                u32 bucket=(b>>24)&(ENTRIES-1);
                for (u32 k=heads[bucket];k;k=next[k-1]) {
                    const u64 a=l.runs[start+k-1];
                    if (comparisons == 50000000) { full=0; return; }
                    ++comparisons;
                    if ((a>>24)==(b>>24) && !accept(a,b)) return;
                }
            }
        }
    }
};
} // namespace

extern "C" int find_walks(int n, const u8* pages, const u8* goals, u64* res, u32 cap, u64* stats) {
    if (n<13 || n>29 || !cap) return 1;
    try {
        Join job{pages,goals,n,res,cap};
        job.run();
        u64 info[]={job.comparisons,job.bridges,job.paid,job.hits,job.saved,job.full,job.maximum};
        std::copy_n(info,7,stats);
    } catch (...) { return 2; }
    return 0;
}
