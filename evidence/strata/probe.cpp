// Deterministic weighted entropy search over 32-token words.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace {
using Byte = uint8_t;
using Bits = uint32_t;
using Id = long long;
using Word = std::array<Byte,32>;
using Hist = std::array<double,33>;

struct State {
    Word word;
    std::vector<Bits> active;
    Id quality;
};

Id quantize(double value) { return std::llrint(value*1.e12); }
int answer(Bits a, int mode) {
    return __builtin_popcount(mode ? a&~(a<<1) : a);
}
double entropy(const Hist &values) {
    double total=0.;
    for(double x:values) if(x>0.) total-=x*std::log2(x);
    return total;
}

struct Planner {
    const int n, capacity, nsites;
    const Byte *hit, *mode, *tokens;
    const double *mass;
    const Id upper;
    std::vector<std::array<Byte,2>> channel;
    State best;
    int tested=0, queries=0, coordinates=0, moves=0, seeds=0, solved=0, blocked=0;
    int origin=-1, first=-1, improved=0;
    Id best_menu=-1;

    Planner(int size, int limit, const Byte *sites, const Byte *sensor, const double *p,
            int width, const Byte *choices, double ceiling):
      n(size), capacity(limit), nsites(width), hit(sites), mode(sensor), tokens(choices),
      mass(p), upper(quantize(ceiling)), channel(n), best{{},std::vector<Bits>(size,0),-1} {}

    State evaluate(const Byte *inputs) {
        ++queries;
        State state{{},std::vector<Bits>(n,0),0};
        std::copy(inputs,inputs+32,state.word.begin());
        for(int t=0;t<32;t++) {
            const auto x = hit+inputs[t]*n;
            for(int i=0;i<n;i++) state.active[i]|=Bits(x[i])<<t;
        }
        Hist h{};
        for(int i=0;i<n;i++) h[answer(state.active[i],mode[i])] += mass[i];
        state.quality=quantize(entropy(h));
        return state;
    }

    bool done() const {return best.quality>=upper || blocked || tested>=capacity;}
    void promote(const State &s,int id) {
        if(s.quality>best.quality) {
            best=s;
            origin=id;
            ++improved;
        }
    }
    void replace(State &s,Bits change,Bits variable,int run) {
        // Positions in change but outside variable are blanked. The other
        // positions in change receive one common token, a miss or a hit.
        if(done()) return;
        if(tested+nsites>capacity) {blocked=1; return;}
        ++coordinates;
        bool useful=false;
        for(int i=0;i<n;i++) {
            Bits base=s.active[i]&~change;
            channel[i][0]=answer(base,mode[i]);
            channel[i][1]=answer(base|variable,mode[i]);
            useful |= channel[i][0]!=channel[i][1];
        }
        int pick=-1;
        for(int j=0;j<(useful?nsites:1);j++) {
            ++tested;
            int token=tokens[j];
            const auto labels = hit+token*n;
            Hist hist{};
            for(int i=0;i<n;i++) hist[channel[i][labels[i]]] += mass[i];
            Id q=quantize(entropy(hist));
            if(q>s.quality) {s.quality=q; pick=token;}
        }
        if(pick<0) return;
        ++moves;
        for(int i=0;i<n;i++) s.active[i]=(s.active[i]&~change)|(hit[n*pick+i]?variable:0u);
        for(Bits b=change;b;b&=b-1) {
            int t=__builtin_ctz(b);
            s.word[t]=(variable>>t)&1 ? pick : 192;
        }
        promote(s,run);
    }

    void groups(State &s,int run) {
        Bits occupied[193]{};
        for(int t=0;t<32;t++) occupied[s.word[t]]|=1u<<t;
        for(Bits v:occupied) if(__builtin_popcount(v)>1) replace(s,v,v,run);
    }
    void scale(State &s,int run) {
        for(int length=16;length>=2;length/=2) {
            Bits block=(1u<<length)-1;
            for(int t=0;t<32;t+=length) {
                Bits v=block<<t;
                replace(s,v,v,run);
                replace(s,v,v&0x55555555u,run);
            }
        }
    }
    void sweep(State &s,int run,int start,int stride) {
        for(int k=0;k<32;k++) {
            Bits bit=1u<<((start+k*stride)&31);
            replace(s,bit,bit,run);
        }
    }
    void binary(State &s,int run,bool isolated) {
        // Dyadic coefficients, either with a blank after every pulse or
        // without separators. Fill the previously blank slots afterward.
        int cursor=0;
        for(int width=1;width<=(isolated?8:16);width*=2) {
            Bits positions=0;
            for(int k=0;k<width;k++) {
                positions|=1u<<cursor;
                cursor+=isolated?2:1;
            }
            replace(s,positions,positions,run);
        }
    }
    void pairs(State &s,int run) {
        for(int t=0;t<32;t++) {
            for(int delta: {1,2,9}) {
                Bits both=(1u<<t)|(1u<<((t+delta)&31));
                replace(s,both,both,run);
            }
        }
    }
    void search(const Byte *menu,int size,int maxseeds) {
        std::vector<std::pair<Id,int>> leaders;
        for(int j=0;j<size;j++) {
            State s=evaluate(menu+j*32);
            leaders.emplace_back(-s.quality,j);
            if(s.quality>best.quality) {best=s; first=j;}
        }
        best_menu=best.quality;
        Word blank{};
        blank.fill(192);
        if(!size) best=evaluate(blank.data());
        std::sort(leaders.begin(),leaders.end());
        for(int r=0;r<maxseeds && !done() && !blocked;r++) {
            ++seeds;
            State s=best;
            if(r==1 || r==2) {
                s=evaluate(blank.data());
                binary(s,r,r==1);
            } else if(r==3 && leaders.size()>1) {
                s=evaluate(menu+32*leaders[1].second);
            }
            groups(s,r);
            if(r%2==1) scale(s,r);
            sweep(s,r,3*r,11+2*r);
            if(r%2==0) scale(s,r);
            sweep(s,r,31-r,31);
            if(r>=3) pairs(s,r);
        }
        solved=(best.quality>=upper);
        if(!solved && tested>=capacity) blocked=1;
    }
};
}

extern "C" int entropy_word(int n,const uint8_t *hit,const uint8_t *sensor,const double *weights,
        int options,const uint8_t *menu,int nsites,const uint8_t *tokens,double ceiling,
        int limit,int seeds,uint8_t *word,long long *cost) {
    if(n<=0 || n>4096 || nsites<1 || nsites>193 || limit<0 || seeds<0) return -1;
    try {
        Planner trial(n,limit,hit,sensor,weights,nsites,tokens,ceiling);
        trial.search(menu,options,seeds);
        std::copy(trial.best.word.begin(),trial.best.word.end(),word);
        long long report[]={trial.tested,trial.queries,trial.coordinates,trial.moves,
            trial.seeds,trial.solved,trial.blocked,trial.origin,trial.first,trial.improved,
            trial.best_menu,trial.best.quality};
        std::copy(report,report+12,cost);
        return 0;
    } catch(...) {return -1;}
}
