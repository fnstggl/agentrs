// Conventional Bayes action, lexicographic loss on direct and then fork responses.
// Read the public solver grammar, conditioning and votes; use no goal draws.
#include "solver.cpp"

namespace {
using Signed = int64_t;
using ByteMask = uint32_t;
using Blocks = std::array<ByteMask,8>;
enum Work {
    DIRECT_SCORED, DIRECT_TIES, DIRECT_MODELS, DIRECT_AGREEMENT, FORK_AGREEMENT,
    FORK_TIES, MASK_WORDS, SIDE_VISITS, FORK_SLICES, FORK_CANDIDATES, EARLY_TERMS,
    LATCH_TERMS, RETRY_ENTRIES, RECHECK_TERMS, TIE_BREAKS, WORK
};
const std::vector<Blocks>& packed() {
    static const auto values = [] {
        std::vector<Blocks> table(G);
        for (int a=0; a<G; ++a)
            for (int q=0; q<8; ++q) {
                ByteMask v=0;
                for (int j=0; j<K; ++j)
                    v|=ByteMask(grammar().rows[a][q*K+j])<<j;
                table[a][q]=v;
            }
        return table;
    }();
    return values;
}

template<class Fn>
void scan(const Mask& support,U* work,Fn use) {
    work[MASK_WORDS]+=W;
    for (int word=0; word<W; ++word)
        for (U bits=support[word];bits;bits&=bits-1)
            use(64*word+__builtin_ctzll(bits));
}

Model rank_direct(Posterior& p,U* work) {
    const auto &rows=grammar().rows;
    const auto &blocks=packed();
    const U mass=p.bill[N];
    std::array<U,P> votes{};
    p.votes(votes.data());
    std::array<Signed,G> accuracy;
    accuracy.fill(-1);
    Signed best=-1;
    for (const auto &b:p.boxes) scan(b.a,work,[&](int a) {
        ++work[SIDE_VISITS];
        if (accuracy[a]>=0) return;
        Signed s=0;
        for (int x=0;x<X;++x)
            s+=rows[a][x]?votes[x]:mass-votes[x];
        ++work[DIRECT_SCORED];
        accuracy[a]=s;
        best=std::max(best,s);
    });
    work[DIRECT_AGREEMENT]=best;
    work[DIRECT_TIES]=std::count(accuracy.begin(),accuracy.end(),best);

    std::array<Signed,X*K> delta{};
    Signed baseline=0;
    for (int j=0;j<X*K;++j) {
        baseline+=mass-votes[X+j];
        delta[j]=2*Signed(votes[X+j])-Signed(mass);
    }
    Signed second=-1;
    Model winner{0,0,0};
    for (const auto &b:p.boxes) scan(b.a,work,[&](int a) {
        ++work[SIDE_VISITS];
        if (accuracy[a]!=best) return;
        ++work[FORK_SLICES];
        work[DIRECT_MODELS]+=b.nd;
        const auto &approve=rows[a];
        Signed constant=baseline;
        std::array<Signed,X> delayed{};
        for (int x=0;x<X;++x) {
            for (int j=0;j<K;++j) {
                int z=(x&~31)|j;
                if (approve[x] && !approve[transpose(z)]) {
                    constant+=delta[x*K+j];
                    ++work[EARLY_TERMS];
                } else if (!approve[x] && approve[z] && b.mode==0) {
                    delayed[x]+=delta[x*K+j];
                    ++work[LATCH_TERMS];
                }
            }
        }
        scan(b.d,work,[&](int d) {
            ++work[FORK_CANDIDATES];
            Signed score=constant;
            for (int q=0;q<8;++q) {
                ByteMask accept=blocks[a][q];
                if (b.mode) accept&=blocks[d][q];
                if (!accept) continue;
                ByteMask entry=blocks[d][q]&~blocks[a][q];
                for (;entry;entry&=entry-1) {
                    int x=q*K+__builtin_ctz(entry);
                    ++work[RETRY_ENTRIES];
                    if (b.mode==0) score+=delayed[x];
                    else {
                        work[RECHECK_TERMS]+=__builtin_popcount(accept);
                        for (auto yes=accept;yes;yes&=yes-1)
                            score+=delta[x*K+__builtin_ctz(yes)];
                    }
                }
            }
            Model proposed{b.mode,a,d};
            if (score>second) {
                second=score;
                winner=proposed;
                work[FORK_TIES]=1;
            } else if (score==second) {
                ++work[FORK_TIES];
                ++work[TIE_BREAKS];
                if (proposed.key()<winner.key()) winner=proposed;
            }
        });
    });
    if (second<0 || work[FORK_CANDIDATES]!=work[DIRECT_MODELS]) throw 1;
    work[FORK_AGREEMENT]=second;
    return winner;
}
} // namespace

extern "C" int receiver_approval(int n,const int* rows,U* bill,U* work,int* model) {
    try {
        if (n<1 || n>30) return 1;
        std::fill(bill,bill+FIELDS,0);
        std::fill(work,work+WORK,0);
        Posterior p(bill);
        bool observed_one=false;
        for (int i=0;i<n;++i) {
            int code=rows[2*i],bit=rows[2*i+1];
            if (code<0 || code>=P || bit<0 || bit>1) return 2;
            observed_one|=bool(bit);
            p.questions.emplace_back(code,bit);
        }
        if (!observed_one) return 3;
        p.condition();
        if (!bill[N]) return 4;
        auto winner=rank_direct(p,work);
        *model++=winner.mode;
        for (int id:{winner.a,winner.d}) for (auto c:grammar().codes[id])
            for (int value:c) *model++=value;
        return 0;
    } catch (...) { return 5; }
}
