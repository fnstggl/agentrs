// Expose the frozen proposals and counters. No Projection, scores, heads or
// numeric sensor estimates cross this interface.
#include "rival.cpp"

extern "C" int saved_ballots(int n, int const* x, int const* y,
                            unsigned char* out, unsigned long long* bill, unsigned char* touched) {
    if (n!=4 && n!=8 && n!=16 && n!=32) return -1;
    try {
        Data data(n,x,y);
        Stream seq(928031ULL+101*n);
        Posterior from_tape(data,seq,false);
        if (from_tape.reps.size()!=384) return -2;
        for (auto const& z:from_tape.reps) {
            *out++=z.g.mode;
            for(int i=0;i<3;i++)
                for(int j=0;j<25;j++) *out++=i<z.g.size()?z.g.o[i][j]:0;
        }
        auto const& w=data.w;
        *bill++=w.trajectories;
        *bill++=w.cells;
        for (auto const& c : {w.scores,w.proposals,w.accepted,w.local})
            for (int j=0;j<4;j++) *bill++=c[j];
        // Track only cache occupancy to check charged work after rescoring.
        for (const auto& v:data.table) *touched++=(v.ll<=0);
        return 0;
    } catch(...) { return -3; }
}
