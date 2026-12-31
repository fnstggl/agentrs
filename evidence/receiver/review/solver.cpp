// Exact posterior for the commissioning, direct and fork experiment.
// Compile as C++17, one thread. No source instances or assessment data.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <utility>
#include <vector>

namespace {
using U = uint64_t;
constexpr int G = 26880, W = G / 64, X = 256, K = 32, P = X + X*K;
using Clause = std::array<int,4>;
using Guard = std::array<Clause,3>;
using Mask = std::array<U,W>;
using Row = std::array<uint8_t,X>;
enum {
    N, LATCH, RECHECK, BOXES, PEAK, SPLITS, PRUNED, UNIONS, POST_WORDS,
    ACTIVE_A, ACTIVE_D, VOTE_WORDS, VOTE_TERMS, DRAW, GOALS, EXECUTIONS,
    DELIVERIES, PROPOSALS, DUPLICATES, CHECKED, REJECTED, SCORED, STEPS,
    WIN_MATCH, VALID_M, VALID_G, VALID_MATCH, RNG_CALLS, FIELDS
};

inline int transpose(int x) { return ((x&7)<<5) | (x&24) | (x>>5); }
inline int context(int p, int q) { return ((q & 7)<<5) | (~(p^q)&24) | (p&7); }
inline int pop(U x) { return __builtin_popcountll(x); }
inline int size(const Mask& a) { int r=0; for(auto x:a) r+=pop(x); return r; }
inline bool has(const Mask& a,int i) { return (a[i/64]>>(i%64))&1; }
struct Grammar {
    std::vector<Guard> codes;
    std::array<Mask,X> cols{};
    std::array<Row,G> rows{};
    Grammar() {
        std::vector<Clause> clauses;
        for(int i=0;i<8;i++) for(int j=i+1;j<8;j++)
            for(int b=0;b<2;b++) for(int c=0;c<2;c++) clauses.push_back({i,b,j,c});
        std::sort(clauses.begin(),clauses.end());
        auto bits=[](const Clause &a){return (1<<a[0])|(1<<a[2]);};
        for(auto a:clauses) for(auto b:clauses) if(a<b && !(bits(a)&bits(b)))
            for(auto c:clauses) if(b<c && !((bits(a)|bits(b))&bits(c)))
                codes.push_back({a,b,c});
        if(codes.size()!=G) throw 1;
        constexpr int at[]={4,3,2,7,1,6,0,5};
        for(int i=0;i<G;i++) for(int x=0;x<X;x++) {
            for(auto c:codes[i])
                if(((x>>at[c[0]])&1)==c[1] && ((x>>at[c[2]])&1)==c[3]) {
                    cols[x][i/64] |= U(1)<<(i%64);
                    rows[i][x]=1;
                    break;
                }
        }
    }
};
const Grammar& grammar() { static const Grammar g; return g; }

struct Model { int mode,a,d; U key() const { return (U(mode)*G+a)*G+d; } };
struct Probe {
    int x,z,y,bit;
    bool direct;
    Probe(int code,int outcome) {
        direct = code<X;
        x=direct ? code : (code-X)/K;
        z=(x&~31)|(code&31);
        y=transpose(z); bit=outcome;
    }
    int eval(const Model &m) const {
        const Row &a=grammar().rows[m.a],&d=grammar().rows[m.d];
        if(direct) return a[x];
        return a[x] ? !a[y] : d[x] && a[z] && (!m.mode || d[z]);
    }
};
struct Box { int mode; Mask a,d; int na,nd; };
struct Posterior {
    U* bill;
    std::vector<Probe> questions;
    std::vector<Box> boxes;
    explicit Posterior(U* b):bill(b){}
    void condition() {
        const auto& col=grammar().cols;
        Mask full, keep;
        full.fill(~U(0)); keep=full;
        for(auto p:questions) if(p.direct) {
            for(int j=0;j<W;j++) keep[j]&= p.bit?col[p.x][j]:~col[p.x][j];
            bill[POST_WORDS]+=W;
        }
        if(!size(keep)) return;
        Mask aa{},dd{};
        for(int m=0;m<=1;m++) {
            // Keys are D masks. Values are disjoint sets of approvals.
            std::map<Mask,Mask> work;
            work.emplace(full,keep);
            bill[PEAK]=std::max(bill[PEAK],U(1));
            for(auto p:questions) if(!p.direct) {
                std::map<Mask,Mask> next;
                auto push=[&](const Mask& a,const Mask& d){
                    if(!size(a) || !size(d)) { ++bill[PRUNED]; return; }
                    auto r=next.emplace(d,a);
                    if(!r.second) {
                        for(int j=0;j<W;j++) r.first->second[j]|=a[j];
                        ++bill[UNIONS];
                    }
                };
                for(auto& pair:work) {
                    const Mask &a=pair.second,&d=pair.first;
                    Mask free,dependent,tested;
                    for(int j=0;j<W;j++) {
                        U x=col[p.x][j],z=col[p.z][j],y=col[p.y][j];
                        U test=x & (m?z:~U(0));
                        free[j]=a[j]&((x&(p.bit?~y:y))|(p.bit?0:~(x|z)));
                        dependent[j]=a[j]&~x&z;
                        tested[j]=d[j]&(p.bit?test:~test);
                    }
                    bill[POST_WORDS]+=W; ++bill[SPLITS];
                    push(free,d);
                    push(dependent,tested);
                }
                work.swap(next);
                bill[PEAK]=std::max(bill[PEAK],U(work.size()));
            }
            for(auto& pair:work) {
                const Mask &a=pair.second,&d=pair.first;
                int na=size(a), nd=size(d);
                boxes.push_back({m,a,d,na,nd});
                for(int j=0;j<W;j++) { aa[j]|=a[j]; dd[j]|=d[j]; }
                bill[LATCH+m]+=U(na)*nd;
            }
        }
        bill[N]=bill[LATCH]+bill[RECHECK];
        bill[BOXES]=boxes.size(); bill[ACTIVE_A]=size(aa); bill[ACTIVE_D]=size(dd);
    }
    struct Columns {
        std::vector<U> data;
        std::array<int,X> sizes{};
        int w;
        Columns(const Mask &a) {
            std::vector<int> index;
            for(int j=0;j<W;j++) if(a[j]) index.push_back(j);
            w=index.size();
            data.resize(w*X);
            for(int x=0;x<X;x++) {
                const Mask& src=grammar().cols[x];
                U* ptr=data.data()+x*w;
                int n=0;
                for(int j=0;j<w;j++) {
                    int z=index[j]; ptr[j]=src[z]&a[z]; n+=pop(ptr[j]);
                }
                sizes[x]=n;
            }
        }
        int joint(int x,int y) const {
            const U *i=data.data()+x*w,*j=data.data()+y*w;
            int n=0;
            for(int k=0;k<w;k++) n+=pop(i[k]&j[k]);
            return n;
        }
    };
    void votes(U* out) {
        std::fill(out,out+P,0);
        for(const auto& box:boxes) {
            Columns a(box.a), d(box.d);
            for(int x=0;x<X;x++) {
                int nx=a.sizes[x]; out[x]+=U(nx)*box.nd;
                for(int j=0;j<K;j++) {
                    int z=(x&~31)|j, y=transpose(z);
                    int first=0,second=0,joint=0;
                    if(nx && a.sizes[y]<box.na) {
                        first=nx-a.joint(x,y);
                        bill[VOTE_WORDS]+=a.w;
                    }
                    if(nx<box.na && a.sizes[z] && d.sizes[x]) {
                        second=a.sizes[z]-a.joint(x,z);
                        bill[VOTE_WORDS]+=a.w;
                        if(second) {
                            joint=box.mode ? d.joint(x,z) : d.sizes[x];
                            if(box.mode) bill[VOTE_WORDS]+=d.w;
                        }
                    }
                    out[X+x*K+j]+=U(first)*box.nd+U(second)*joint;
                }
            }
            bill[VOTE_TERMS]+=P;
        }
    }
};

struct Goal { int kind; std::array<int,7> meta{}; };
constexpr int events[4][10]={{1,2,3,4,2},{1,2,3,2,4,2},{4,1,2,3,2,4,3,4},{1,2,3,4,2,5,3,6,4,2}};
constexpr int parents[4][7]={{0,0,0,1,3},{0,0,0,1,3},{0,0,0,1,2},{0,0,0,0,1,4,3}};
constexpr int lengths[]={5,6,8,10};
int terminal(const Model& m,const Goal& g) {
    const Row &a=grammar().rows[m.a],&d=grammar().rows[m.d];
    int k=g.kind, current=0, seen=1, rejected=0, pending=0;
    for(int j=0;j<lengths[k];j++) {
        int id=events[k][j], bit=1<<id, parent=parents[k][id];
        if(((seen|rejected)&bit) || !(seen&(1<<parent))) continue;
        if(current!=parent) {
            int f=context(g.meta[current],g.meta[id]);
            if((pending&bit) && m.mode && !d[f]) {rejected|=bit;continue;}
            if(!a[f]) {
                if(d[f] || (pending&bit)) pending|=bit;
                else rejected|=bit;
                continue;
            }
        }
        seen|=bit; current=id;
    }
    return current;
}
struct Estimate {
    Posterior &post;
    U* bill;
    std::mt19937_64 rng;
    std::vector<Goal> goals;
    std::vector<std::array<int,7>> hist;
    std::set<U> tried;
    std::vector<std::pair<int,Model>> elite;
    int nb;
    explicit Estimate(Posterior& p,U seed):post(p),bill(p.bill),rng(seed){}
    U draw(U n) {
        U x;
        do { x=rng(); ++bill[RNG_CALLS]; } while(x<U(-n)%n);
        return x%n;
    }
    static std::vector<int> list(const Mask& v) {
        std::vector<int> r;
        for(int j=0;j<W;j++) for(U w=v[j];w;w&=w-1)
            r.push_back(64*j+__builtin_ctzll(w));
        return r;
    }
    std::vector<Model> sample(int cap) {
        // Floyd sampling without replacement in the exact integer support.
        U n=bill[N], count=std::min(n,U(cap));
        std::set<U> ranks;
        for(U i=n-count;i<n;i++) {
            U r=count==n ? i : draw(i+1);
            if(!ranks.insert(r).second) ranks.insert(i);
        }
        std::vector<Model> result;
        U start=0;
        auto it=ranks.begin();
        for(const auto& b:post.boxes) {
            U end=start+U(b.na)*b.nd;
            if(it!=ranks.end() && *it<end) {
                auto a=list(b.a),d=list(b.d);
                while(it!=ranks.end() && *it<end) {
                    U local=*it++-start;
                    result.push_back({b.mode,a[local/b.nd],d[local%b.nd]});
                }
            }
            start=end;
        }
        if(result.size()!=count) throw 2;
        return result;
    }
    void prepare(int per,const std::vector<Model>& models) {
        goals.clear(); hist.clear(); hist.resize(4*per);
        for(int k=0;k<4;k++) for(int i=0;i<per;i++) {
            Goal g;g.kind=k;
            for(int j=1;j<=(k==3?6:4);j++) g.meta[j]=draw(32);
            goals.push_back(g);
        }
        for(auto m:models) for(int j=0;j<4*per;j++)
            ++hist[j][terminal(m,goals[j])];
        bill[EXECUTIONS]+=models.size()*goals.size();
        bill[DELIVERIES]+=models.size()*per*29;
    }
    int agreement(Model m) {
        int sum=0;
        for(size_t j=0;j<goals.size();j++)
            sum+=hist[j][terminal(m,goals[j])];
        bill[EXECUTIONS]+=goals.size();
        bill[DELIVERIES]+=goals.size()/4*29;
        return sum;
    }
    void offer(Model m,bool known) {
        ++bill[PROPOSALS];
        if(!tried.insert(m.key()).second) {++bill[DUPLICATES];return;}
        if(!known) for(auto p:post.questions) {
            ++bill[CHECKED];
            if(p.eval(m)!=p.bit) {++bill[REJECTED];return;}
        }
        int score=agreement(m);
        ++bill[SCORED];
        auto it=std::find_if(elite.begin(),elite.end(),[&](auto a){
            return score>a.first || (score==a.first && m.key()<a.second.key());
        });
        elite.insert(it,{score,m});
        if(int(elite.size())>nb) elite.pop_back();
    }
    // Replace one whole clause, including changes of both bound fields.
    void edit(Model m,bool approval) {
        const auto &c=grammar().codes;
        Guard source=c[approval?m.a:m.d];
        for(int t=0;t<3;t++) {
            unsigned used=0;
            for(int j=0;j<3;j++) if(j!=t) used|=(1<<source[j][0])|(1<<source[j][2]);
            for(int i=0;i<8;i++) if(!(used>>i&1))
                for(int j=i+1;j<8;j++) if(!(used>>j&1))
                    for(int b=0;b<2;b++) for(int e=0;e<2;e++) {
                        auto other=source;
                        other[t]={i,b,j,e};
                        std::sort(other.begin(),other.end());
                        int idx=std::lower_bound(c.begin(),c.end(),other)-c.begin();
                        if(idx>=G || other!=c[idx]) throw 3;
                        Model n=m;
                        (approval?n.a:n.d)=idx;
                        offer(n,false);
                    }
        }
    }
    Model select(int scale) {
        auto models=sample(2048*scale);
        prepare(512,models);
        bill[DRAW]=models.size(); bill[GOALS]=goals.size();
        nb=4*scale;
        for(auto m:models) offer(m,true);
        if(bill[DRAW]<bill[N]) for(int i=0;i<4;i++) {
            ++bill[STEPS];
            auto first=elite;
            for(auto a:first) {
                Model m=a.second;
                offer({1-m.mode,m.a,m.d},false);
                edit(m,true); edit(m,false);
            }
            if(first.front().second.key()==elite.front().second.key()) break;
        }
        Model best=elite.front().second;
        bill[WIN_MATCH]=elite.front().first;
        auto check=sample(1024*scale);
        prepare(256,check);
        bill[VALID_M]=check.size(); bill[VALID_G]=goals.size();
        bill[VALID_MATCH]=agreement(best);
        return best;
    }
};
} // namespace

// actions 0, 1, 2 request counts, all probe counts, selected structural fit.
extern "C" int receiver_solve(int n,const int* rows,int action,int scale,
                              U* bill,U* votes,int* model) {
    try {
        if(n<0 || n>30 || action<0 || action>2 || scale<1 || scale>4) return 1;
        std::fill(bill,bill+FIELDS,0);
        Posterior p(bill);
        for(int i=0;i<n;i++) {
            if(rows[2*i]<0 || rows[2*i]>=P || rows[2*i+1]<0 || rows[2*i+1]>1) return 2;
            p.questions.emplace_back(rows[2*i],rows[2*i+1]);
        }
        p.condition();
        if(action==1) p.votes(votes);
        if(action==2 && bill[N]) {
            Estimate engine(p,0x1d74a82bULL);
            auto winner=engine.select(scale);
            *model++=winner.mode;
            for(int id:{winner.a,winner.d}) for(auto c:grammar().codes[id])
                for(int value:c) *model++=value;
        }
        return 0;
    } catch(...) {return 3;}
}
