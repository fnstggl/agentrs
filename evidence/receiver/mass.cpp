// Draw from the full small or large conditional support and score before reward.
#include "review/solver.cpp"

namespace {
struct Small {
    static constexpr int R=3360, L=(R+63)/64;
    using Set = std::array<U,L>;
    std::array<Row,R> truth{};
    std::array<Set,256> cols{};
    Set full{};
    Small() {
        std::set<Clause> alphabet;
        for(auto& g:grammar().codes)for(auto t:g)alphabet.insert(t);
        int index=0;
        auto bits=[](const Clause& t){return (1<<t[0])|(1<<t[2]);};
        constexpr int position[]={4,3,2,7,1,6,0,5};
        for(auto a:alphabet)for(auto b:alphabet) if(a<b && !(bits(a)&bits(b))) {
            if(index>=R)throw 1;
            auto one=U(1)<<(index%64);
            full[index/64]|=one;
            for(int x=0;x<256;x++)for(auto t:{a,b})
                if(((x>>position[t[0]])&1)==t[1] && ((x>>position[t[2]])&1)==t[3]) {
                    truth[index][x]=1;
                    cols[x][index/64]|=one;
                }
            index++;
        }
        if(index!=R)throw 2;
    }
};
const Small& small() {static const Small s;return s;}
const Row& row(int terms,int id){return terms==2?small().truth[id]:grammar().rows[id];}
int answer(int terms, Model m,const Probe& p) {
    const Row& a=row(terms,m.a);
    const Row& d=row(terms,m.d);
    if(p.direct) return a[p.x];
    return a[p.x] ? !a[p.y] : !a[p.x] && d[p.x] && a[p.z] && (!m.mode || d[p.z]);
}
struct Random {
    std::mt19937_64 rng;
    U *bill;
    U operator()(U bound) {
        if(!bound)throw 3;
        U x;
        do {x=rng();++bill[RNG_CALLS];}while(x<U(-bound)%bound);
        return x%bound;
    }
};
template<typename M> int select(const M& a,int k) {
    for(size_t i=0;i<a.size();i++) {
        U b=a[i];
        if(k>=pop(b)){k-=pop(b);continue;}
        while(k-->0)b&=b-1;
        return static_cast<int>(64*i)+__builtin_ctzll(b);
    }
    throw 4;
}
std::vector<Model> two(const Posterior& p,Random& rng,int count) {
    struct Group {int mode,a; Small::Set d; U start;};
    const auto& s=small();
    std::vector<Group> groups;
    U* bill=p.bill;
    Small::Set keep=s.full;
    for(auto t:p.questions)if(t.direct) {
        for(int j=0;j<Small::L;j++)keep[j]&=t.bit?s.cols[t.x][j]:~s.cols[t.x][j];
        bill[POST_WORDS]+=Small::L;
    }
    for(int i=0;i<Small::R;i++)if((keep[i/64]>>(i%64))&1) {
        const auto& a=s.truth[i];
        for(int m=0;m<2;m++) {
            auto mask=s.full;
            bool pass=true;
            for(auto t:p.questions)if(!t.direct) {
                ++bill[CHECKED];
                if(a[t.x]) {if((!a[t.y])!=t.bit){pass=false;break;}}
                else if(!a[t.z]) {if(t.bit){pass=false;break;}}
                else {
                    for(int j=0;j<Small::L;j++) {
                        U live=s.cols[t.x][j] & (m?s.cols[t.z][j]:~U(0));
                        mask[j]&=t.bit?live:~live;
                    }
                    bill[POST_WORDS]+=Small::L;
                }
            }
            if(!pass)continue;
            int len=0;
            for(auto v:mask)len+=pop(v);
            if(!len)continue;
            groups.push_back({m,i,mask,bill[N]});
            bill[N]+=len;
            bill[LATCH+m]+=len;
        }
    }
    bill[BOXES]=groups.size();
    std::vector<Model> picks;
    for(int j=0;j<count;j++) {
        auto rank=rng(bill[N]);
        auto it=std::upper_bound(groups.begin(),groups.end(),rank,[](U k,const Group& g){return k<g.start;})-1;
        picks.push_back({it->mode,it->a,select(it->d,rank-it->start)});
    }
    return picks;
}
std::vector<Model> three(Posterior& p,Random& rng,int count) {
    p.condition();
    std::vector<U> starts;
    U n=0;
    for(auto& b:p.boxes){starts.push_back(n);n+=U(b.na)*b.nd;}
    if(n!=p.bill[N])throw 5;
    std::vector<Model> picks;
    for(int j=0;j<count;j++) {
        U rank=rng(n);
        auto ix=std::upper_bound(starts.begin(),starts.end(),rank)-starts.begin()-1;
        const auto& b=p.boxes[ix];
        rank-=starts[ix];
        picks.push_back({b.mode,select(b.a,rank/b.nd),select(b.d,rank%b.nd)});
    }
    return picks;
}

void distances(int terms,const std::vector<Model>& samples,int* totals) {
    int n=samples.size();
    std::vector<std::array<uint8_t,8>> flags(n);
    // Independent public contexts, identical across all sampled models.
    std::mt19937_64 rng(18896350);
    for(int x=0;x<X;x++) {
        Probe complement(X+K*x+((x^31)&31),0);
        Probe other(X+K*x+int(rng()&31),0);
        int counts[8]{};
        for(int i=0;i<n;i++) {
            auto m=samples[i];
            int a=row(terms,m.a)[x],d=row(terms,m.d)[x];
            int mask=!m.mode || d;
            const int raw[]={a,d,!a && d,a && mask,!a && mask,m.mode,
                             answer(terms,m,complement),answer(terms,m,other)};
            for(int j=0;j<8;j++){flags[i][j]=raw[j];counts[j]+=raw[j];}
        }
        for(int i=0;i<n;i++)for(int j=0;j<8;j++)
            totals[i*8+j]+=flags[i][j]?n-counts[j]:counts[j];
    }
}
} // namespace

extern "C" int receiver_draw(int terms,int n,const int* inputs,int count,uint64_t seed,
                              U* bill,int* picks,int* totals) {
    try {
        if((terms!=2 && terms!=3) || n<0 || n>30 || count<1 || count>8192)return 1;
        std::fill(bill,bill+FIELDS,0);
        std::fill(totals,totals+count*8,0);
        Posterior p(bill);
        for(int i=0;i<n;i++) {
            if(inputs[2*i]<0 || inputs[2*i]>=P || inputs[2*i+1]<0 || inputs[2*i+1]>1)return 2;
            p.questions.emplace_back(inputs[2*i],inputs[2*i+1]);
        }
        Random rng{std::mt19937_64(seed),bill};
        auto samples=terms==2?two(p,rng,count):three(p,rng,count);
        for(auto m:samples) {
            for(auto t:p.questions) {
                ++bill[CHECKED];
                if(answer(terms,m,t)!=t.bit)return 3;
            }
            *picks++=m.mode; *picks++=m.a; *picks++=m.d;
        }
        bill[DRAW]=count;
        distances(terms,samples,totals);
        return 0;
    } catch(...){return 4;}
}

extern "C" int receiver_small_forecast(int n,const int* codes,int count,const int* picks,uint8_t* outputs) {
    try {
        if(n<1 || n>30 || count<1 || count>8192)return 1;
        for(int i=0;i<count;i++) {
            Model m{picks[i*3],picks[i*3+1],picks[i*3+2]};
            if(m.mode<0 || m.mode>1 || m.a<0 || m.a>=Small::R || m.d<0 || m.d>=Small::R)return 2;
            for(int j=0;j<n;j++) {
                if(codes[j]<0 || codes[j]>=P)return 3;
                *outputs++=answer(2,m,Probe(codes[j],0));
            }
        }
        return 0;
    } catch(...) {return 4;}
}
