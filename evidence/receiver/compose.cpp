// Factor additive proposal scores over compatible disjoint clause sets.
// Reuse the public grammar and conditioning code, never the goal simulator.
#include "review/solver.cpp"
namespace {
constexpr int B=8;
using Map = std::array<std::array<int,3>, G>;
const Map& terms() {
    static const Map rows=[](){
        Map r{};
        std::set<Clause> set;
        for(const auto& g: grammar().codes) for(auto term:g) set.insert(term);
        if(set.size()!=112) throw 1;
        std::map<Clause,int> column;
        int id=0;
        for(auto c:set) column.emplace(c,id++);
        for(int j=0;j<G;j++) for(int k=0;k<3;k++)
            r[j][k]=column.at(grammar().codes[j][k]);
        if(!std::is_sorted(grammar().codes.begin(),grammar().codes.end())) throw 2;
        return r;
    }();
    return rows;
}

using Scores = std::array<int64_t,G>;
using Side = std::pair<int64_t,int>;
using Winner = std::pair<int64_t,U>;

template<class T>
void offer(std::vector<T>& best,T v,U *stats) {
    if(best.size()==B) {
        ++stats[5];
        if(best.back()<=v) return;
        best.pop_back();
    }
    auto i=best.end();
    while(i!=best.begin()) {
        ++stats[5];
        if(*(i-1)<=v) break;
        --i;
    }
    best.insert(i,v);
    ++stats[6];
}

std::vector<Side> top(const Mask& mask,const Scores& scores,U *stats) {
    std::vector<Side> best;
    best.reserve(B);
    for(int j=0;j<W;j++) for(U bits=mask[j];bits;bits&=bits-1) {
        int i=j*64+__builtin_ctzll(bits);
        ++stats[3];
        offer(best,Side{-scores[i],i},stats);
    }
    return best;
}
} // namespace

extern "C" int receiver_compose(int n,const int* rows,const int64_t* weight,U* bill,
                                 U* stats,int64_t* values,int* models) {
    try {
        if(n<0 || n>30) return -1;
        for(int j=0;j<225;j++) if(weight[j]>1000000000000LL || weight[j]<-1000000000000LL) return -2;
        std::fill(bill,bill+FIELDS,0);
        std::fill(stats,stats+7,0);
        Posterior p(bill);
        for(int i=0;i<n;i++) {
            if(rows[i*2]<0 || rows[i*2]>=P || rows[i*2+1]<0 || rows[i*2+1]>1) return -3;
            p.questions.emplace_back(rows[i*2],rows[i*2+1]);
        }
        p.condition();
        Scores sides[2]{};
        for(int i=0;i<G;i++) for(int role:{0,1}) {
            for(int t:terms()[i]) sides[role][i]+=weight[2*t+role];
            ++stats[0];
            stats[1]+=3;
        }
        std::vector<Winner> best;
        for(auto& b:p.boxes) {
            stats[2]+=2*W;
            auto as=top(b.a,sides[0],stats), ds=top(b.d,sides[1],stats);
            for(auto a:as) for(auto d:ds) {
                ++stats[4];
                Winner z{a.first+d.first-b.mode*weight[224],Model{b.mode,a.second,d.second}.key()};
                offer(best,z,stats);
            }
        }
        for(auto r:best) {
            *values++=-r.first;
            int mode=r.second/G/G, a=(r.second/G)%G, d=r.second%G;
            *models++=mode;
            for(int j:{a,d}) for(auto c:grammar().codes[j]) for(int v:c) *models++=v;
        }
        return int(best.size());
    } catch(...) { return -4; }
}
