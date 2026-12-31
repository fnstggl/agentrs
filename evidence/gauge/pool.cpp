// Full likelihood scan for gauge. No input beyond ordered tokens and bits.
#include <array>
#include <cmath>
#include <cstdint>

namespace {
constexpr int N = 1 << 16;
constexpr int states = 65;
constexpr int gain[4] = {-4,-2,2,4};

struct Output {
    double gains[8][4];
    double calibration[6];
    double keep, invert;
    double mass, sumsq, weighted_log;
    double top_mass, family_mass, family_total;
    int32_t top_id, family_id;
};

int nearest(int num, int den) {
    const int v = (2*std::abs(num)+den)/(2*den);
    return num<0 ? -v : v;
}

// Each entry returns the new quantized state plus 32.
using Table = std::array<std::array<std::array<uint8_t,states>,4>,4>;
int transition(int mode, int r, int token, int g, int z) {
    const int e = (token&1) ? g : -g;
    if (mode==0) return nearest(32*e,5);
    if (mode==2 && (token&2)) return nearest(5*z*(r+e),25+r*e);
    return nearest(32*(5*r*z+160*e),800+r*e*z);
}

struct Tick {
    const std::array<std::array<uint8_t,states>,4> *line;
    const std::array<double,6> *odds;
    int shift;
};

void scan(int n, const uint8_t *x, const uint8_t *y, int mode, int r, Output &out) {
    Table table;
    for (int a=0; a<4; ++a)
        for (int b=0; b<4; ++b)
            for (int z=0; z<states; ++z)
                table[a][b][z] = 32 + transition(mode,r,a,gain[b],z-32);

    // Scale by 2 per response. All products over 256 readings are normal doubles.
    std::array<double,6> odds[2][states];
    for (int bit=0; bit<2; ++bit)
        for (int z=0; z<states; ++z)
            for (int c=0; c<6; ++c) {
                const int p = 640+160*(c/2)+(c%2 ? -17 : 17)*(z-32);
                odds[bit][z][c] = (bit ? p : 1600-p)/800.;
            }
    Tick path[256];
    for (int t=0; t<n*8; ++t)
        path[t] = {&table[x[t]&3], odds[y[t]], x[t]>=32 ? 16 : 2*(7-x[t]/4)};

    long double mass=0, sumsquare=0, wlog=0, family_total=0, counts[8][4]{}, calibration[6]{};
    out = Output{};
    for (int id=0; id<N; ++id) {
        // Lexicographic gains. The last two bits above the ID hold the fixed +4 connector.
        const int packed = id | (3<<16);
        std::array<double,6> v = {1.,1.,1.,1.,1.,1.};
        for (int t=0; t<n*8; t+=8) {
            int z = 32;
            for (int u=t; u<t+8; ++u) {
                const Tick &p = path[u];
                z = (*p.line)[(packed>>p.shift)&3][z];
                const auto &w = p.odds[z];
                for (int j=0; j<6; ++j) v[j] *= w[j];
            }
        }
        // Integer prior multipliers use common denominator 5*N*2*6.
        const double raw = (v[0]+v[1])+(v[2]+v[3])+(v[4]+v[5]);
        const int base = mode ? 1 : 2;
        family_total += base*raw;
        if (base*raw>out.family_mass) {
            out.family_mass = base*raw;
            out.family_id = id;
        }
        int factor = base;
        if (!mode && id==N-1) {
            out.keep = 4*N*(v[0]+v[2]+v[4]);
            out.invert = 4*N*(v[1]+v[3]+v[5]);
            factor += 4*N;
        }
        const double score = factor*raw;
        if (score>out.top_mass) {
            out.top_mass = score;
            out.top_id = id;
        }
        mass += score;
        sumsquare += score*(long double)score;
        wlog += score*std::log(score);
        for (int c=0; c<6; ++c) calibration[c] += factor*v[c];
        for (int j=0; j<8; ++j) counts[j][(id>>(2*(7-j)))&3] += score;
    }
    out.mass = double(mass);
    out.family_total = double(family_total);
    out.sumsq = double(sumsquare);
    out.weighted_log = double(wlog);
    for (int c=0; c<6; ++c) out.calibration[c] = double(calibration[c]);
    for (int j=0; j<8; ++j)
        for (int b=0; b<4; ++b)
            out.gains[j][b] = double(counts[j][b]);
}
}

extern "C" int gauge_pool(int rows, const uint8_t *x, const uint8_t *y, Output *out, int bytes) {
    if (rows<0 || rows>32 || !x || !y || !out || bytes!=sizeof(Output)) return 1;
    for (int t=0; t<8*rows; ++t) if (x[t]>=36 || y[t]>1) return 2;
    scan(rows,x,y,0,0,out[0]);
    scan(rows,x,y,1,3,out[1]);
    scan(rows,x,y,1,4,out[2]);
    scan(rows,x,y,2,3,out[3]);
    scan(rows,x,y,2,4,out[4]);
    return 0;
}
