// D09 candidate screening by departure inequalities and consistency of full schedules.
// g++ -std=c++17 -O3 -fPIC -shared solver.cpp -o libdeparture.so
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>
using namespace std;

namespace {
constexpr int S=12, J=6, M=4096, FULL=M-1, NOUT=32, KEEP=160;
constexpr int64_t FACT=479001600;
using Order = array<int,S>;
struct Spec {
    int kind;  // 0 serial, 1 blocked, 2 join
    Order order;
    int obstruction;
    bool operator==(const Spec& other) const {
        return kind==other.kind && order==other.order && obstruction==other.obstruction;
    }
};

const Spec installed{0,{0,1,2,3,4,5,6,7,8,9,10,11},0};

void canonicalize(Spec &s) {
    if (s.kind==2 && s.order[4]<s.order[0])
        swap_ranges(s.order.begin(),s.order.begin()+4,s.order.begin()+4);
}

struct Case {
    int a[8]{}, p[8][S]{}, total[8]{}, target[J]{};
};

inline int advance(const Spec &s, const Case &x, int j, int *prev) {
    int t=x.a[j];
    const int *p=x.p[j];
    if(s.kind==2) {
        int u=t;
        for(int i=0;i<4;++i) {
            t=prev[i]=max(prev[i],t)+p[s.order[i]];
            u=prev[i+4]=max(prev[i+4],u)+p[s.order[i+4]];
        }
        t=max(t,u);
        for(int i=8;i<S;++i) t=prev[i]=max(prev[i],t)+p[s.order[i]];
    } else {
        for(int i=0;i<S;++i) {
            t=max(prev[i],t)+p[s.order[i]];
            if((s.obstruction>>i)&1) t=max(t,prev[i+1]);
            prev[i]=t;
        }
    }
    return t;
}

struct Bits {
    uint64_t a=0,b=0,c=0;
    void set(int i) {
        (i<64?a:i<128?b:c) |= uint64_t(1)<<(i&63);
    }
    Bits operator|(Bits t) const {return {a|t.a,b|t.b,c|t.c};}
    bool covers(Bits t) const {
        return ((t.a & ~a)|(t.b & ~b)|(t.c & ~c))==0;
    }
};
struct Vertex {
    int viable=0;
    Bits suffix, hits[S];
};
struct Part {int a,b,c;};
struct Pick {
    Spec model;
    int error;
    double weight=0, expected=0;
};

enum Meter {EVAL, JOBS, LOTS, PROPOSALS, ORDERS, PARTITIONS, ALLOWED, CHECKS, STEPS,
            BRANCHES, PRUNES, HULL, LOCAL, PROBES, RESAMPLED, USED, CLOSED, COMPLETE,
            NSERIAL, NBLOCK, NJOIN, KNOWN_ID, RETAINED, COUNTERS};

struct Engine {
    vector<Case> data;
    mt19937 rng{1747237};
    array<int64_t,COUNTERS> stats{};
    vector<Vertex> v;
    Bits required;
    vector<Part> parts;
    vector<int> blocks;
    vector<Spec> kept[3];
    vector<Pick> local;
    bool free_ok=true, identity=false;
    int64_t allowance, used=0;
    bool exhausted=false;
    Spec first{};
    bool haveFirst=false;

    Engine(int n,const int *x,const int *y,int scale):allowance(128000000LL*scale) {
        for(int q=0;q<n;++q) {
            Case lot;
            int t=0;
            for(int j=0;j<J;++j) {
                lot.a[j]=t+=*x++;
                lot.target[j]=*y++;
                for(int i=0;i<S;++i) lot.total[j]+=(lot.p[j][i]=*x++);
                if(j==0 && lot.target[j]!=t+lot.total[j]) free_ok=false;
            }
            data.push_back(lot);
        }
        // Try the more congested lots first. All constraints are retained.
        auto rank=[](const Case& x) {
            int count=0;
            for(int j=1;j<J;++j) count+=x.target[j]-x.a[j]>x.total[j];
            return count;
        };
        stable_sort(data.begin(),data.end(),[&](auto&x,auto&y){return rank(x)>rank(y);});
        for(int m=0;m<2048;++m) if(__builtin_popcount(m)==4) blocks.push_back(m);
        shuffle(blocks.begin(),blocks.end(),rng);
    }

    void admit(Spec s) {
        canonicalize(s);
        auto &pool=kept[s.kind];
        int64_t count=++stats[NSERIAL+s.kind];
        if(s==installed) identity=true;
        if(int(pool.size())<KEEP) pool.push_back(s);
        else if (uint64_t j=uint64_t(rng())%count; j<KEEP) pool[j]=s;
    }

    int cost(const Spec &s,int bound=0) {
        ++stats[EVAL];
        used+=24;
        int loss=0;
        for(const Case& x:data) {
            int prev[S+1]{};
            ++stats[LOTS];
            for(int j=0;j<J;++j) {
                ++stats[JOBS];
                used+=S;
                loss+=abs(advance(s,x,j,prev)-x.target[j]);
                if(loss>bound) return loss;
            }
        }
        return loss;
    }

    bool past(int64_t limit) {
        if (used<limit) return false;
        exhausted=true;
        return true;
    }

    // For zero service overlap, completion depends only on arm memberships.
    vector<int> sums(const int *p) {
        vector<int> a(M);
        for(int s=1;s<M;++s) a[s]=a[s&(s-1)]+p[__builtin_ctz(s)];
        return a;
    }

    void partitions() {
        vector<int> groups;
        for(int s=0;s<M;++s) if(__builtin_popcount(s)==4) groups.push_back(s);
        for(int a:groups) for(int b:groups) if(a<b && !(a&b))
            parts.push_back({a,b,FULL^a^b});
        for(const Case &x:data) for(int j=0;j<J;++j) {
            if(parts.empty()) return;
            auto sum=sums(x.p[j]);
            int deficit=x.a[j]+x.total[j]-x.target[j];
            int slack=j?max(0,x.target[j-1]-x.a[j]):0;
            stats[PARTITIONS]+=parts.size();
            parts.erase(remove_if(parts.begin(),parts.end(),[&](Part e){
                int d=min(sum[e.a],sum[e.b]);
                return d<deficit || d>deficit+slack;
            }),parts.end());
        }
        shuffle(parts.begin(),parts.end(),rng);
    }

    Order arrange(Part p) {
        Order out;
        int i=0;
        for(int m:{p.a,p.b,p.c}) while(m) {
            out[i++]=__builtin_ctz(m);
            m&=m-1;
        }
        return out;
    }

    void closed() {
        stats[CLOSED]=1;
        for(auto &x:data) for(int j=0;j<J;++j)
            free_ok &= x.target[j]==x.a[j]+x.total[j];
        for(int kind=0;kind<3;++kind) {
            if(!(kind==2?!parts.empty():free_ok)) continue;
            for(int r=0;r<KEEP;++r) {
                Spec m=installed;
                m.kind=kind;
                if(kind==2) {
                    m.order=arrange(parts[rng()%parts.size()]);
                    for(int i=0;i<S;i+=4) shuffle(m.order.begin()+i,m.order.begin()+i+4,rng);
                } else {
                    shuffle(m.order.begin(),m.order.end(),rng);
                    if(kind==1)m.obstruction=blocks[rng()%blocks.size()];
                }
                ++stats[RESAMPLED];
                admit(m);
            }
        }
        stats[NSERIAL]=free_ok?FACT:0;
        stats[NBLOCK]=free_ok?330*FACT:0;
        stats[NJOIN]=int64_t(parts.size())*24*24*24;
        identity=free_ok;
    }

    void joined(int64_t limit) {
        if(parts.empty()) return;
        vector<array<int,4>> perm;
        array<int,4> ord{0,1,2,3};
        do {perm.push_back(ord);} while(next_permutation(ord.begin(),ord.end()));
        vector<int> visit(24*24*24);
        iota(visit.begin(),visit.end(),0);
        shuffle(visit.begin(),visit.end(),rng);
        vector<Order> base;
        for(auto p:parts)base.push_back(arrange(p));
        for(int index:visit) for(const auto& order:base) {
            if(past(limit))return;
            Spec s{2,{},0};
            int code=index;
            for(int i=0;i<S;i+=4) {
                for(int j=0;j<4;++j)s.order[i+j]=order[i+perm[code%24][j]];
                code/=24;
            }
            ++stats[PROPOSALS];
            if(cost(s)==0) admit(s);
        }
    }

    // For each adjacent job pair an edge (P -> P+i) has pressure
    // sum_P(prev-now)+prev_i. Reject high edges and require witnesses.
    void build() {
        v.resize(M);
        struct Test {int low,upper;const int* prev;vector<int> potential;};
        vector<Test> constraints;
        for(auto& x:data) for(int j=1;j<J;++j) {
            const int *p=x.p[j-1], *q=x.p[j];
            int delta[S];
            for(int i=0;i<S;++i)delta[i]=p[i]-q[i];
            int elapsed=x.target[j]-x.total[j];
            if(elapsed<x.a[j]){free_ok=false;return;}
            int low=elapsed>x.a[j]?elapsed-(x.target[j-1]-x.total[j-1]):0;
            int upper=elapsed-x.a[j-1];
            if(low<=0 && upper>=x.total[j-1]) continue;
            if(low>0) required.set(int(constraints.size()));
            constraints.push_back({low,upper,p,sums(delta)});
        }
        vector<char> reachable(M);
        reachable[FULL]=1;
        for(int m=FULL-1;m>=0;--m) {
            auto &node=v[m];
            for(int avail=FULL^m;avail;avail&=avail-1) {
                int i=__builtin_ctz(avail);
                int next=m|(1<<i);
                if(!reachable[next]) continue;
                bool pass=true;
                int k=0;
                for(auto &test:constraints) {
                    ++stats[CHECKS];
                    int a=test.potential[m]+test.prev[i];
                    if(a>test.upper){pass=false;break;}
                    if(test.low>0 && a>=test.low)node.hits[i].set(k);
                    ++k;
                }
                if(!pass)continue;
                ++stats[ALLOWED];
                reachable[m]=1;
                node.viable|=1<<i;
                node.suffix=node.suffix|node.hits[i]|v[next].suffix;
            }
        }
    }

    // A free line gives the earliest possible departures, and a line
    // blocked at every boundary gives the latest, for this order.
    void consider(Order &order,int64_t limit) {
        ++stats[ORDERS];
        Spec low{0,order,0}, high{1,order,2047};
        ++stats[PROPOSALS];
        if(!haveFirst){first=low;haveFirst=true;}
        bool serial=true;
        stats[EVAL]+=2;
        for(const Case &x:data) {
            int left[S+1]{}, right[S+1]{};
            stats[LOTS]+=2;
            for(int j=0;j<J;++j) {
                used+=2*S;
                stats[JOBS]+=2;
                int early=advance(low,x,j,left), late=advance(high,x,j,right);
                if(early>x.target[j] || late<x.target[j]){++stats[HULL];return;}
                serial&=early==x.target[j];
            }
        }
        if(serial)admit(low);
        low.kind=1;
        for(int mask:blocks) {
            if(past(limit))return;
            low.obstruction=mask;
            ++stats[PROPOSALS];
            if(!cost(low))admit(low);
        }
    }

    void dfs(Order& order,int m,Bits seen,int64_t limit) {
        ++stats[STEPS];
        used+=32;
        if(past(limit))return;
        if(m==FULL) {
            consider(order,limit);
            return;
        }
        int depth=__builtin_popcount(m);
        for(int avail=v[m].viable;avail;avail&=avail-1) {
            int i=__builtin_ctz(avail), next=m|(1<<i);
            Bits hit=seen|v[m].hits[i];
            ++stats[BRANCHES];
            if(!(hit|v[next].suffix).covers(required)){++stats[PRUNES];continue;}
            order[depth]=i;
            dfs(order,next,hit,limit);
            if(past(limit))return;
        }
    }


    // Supplement incomplete searches with permutation and handoff edits.
    void improve() {
        auto keep=[&](Spec s,int err) {
            canonicalize(s);
            if(local.size()>=KEEP && local.back().error<=err)return;
            for(const auto& c:local)if(c.model==s)return;
            local.push_back({s,err});
            for(int i=int(local.size())-1;i>0 && local[i-1].error>err;--i)
                swap(local[i],local[i-1]);
            if(local.size()>KEEP)local.pop_back();
        };
        for(int r=0;r<48 && used<allowance;++r) {
            Spec s=installed;
            if(!r && haveFirst) s=first;
            else if(!parts.empty() && (!free_ok || r%3==2)) {
                s.kind=2;
                s.order=arrange(parts[rng()%parts.size()]);
                for(int j=0;j<S;j+=4)shuffle(s.order.begin()+j,s.order.begin()+j+4,rng);
            } else if(r) {
                if(v.size() && v[0].viable) {
                    int m=0;
                    for(int i=0;i<S;++i) {
                        int choices=v[m].viable, n=rng()%__builtin_popcount(choices);
                        while(n--)choices&=choices-1;
                        s.order[i]=__builtin_ctz(choices);
                        m|=1<<s.order[i];
                    }
                } else shuffle(s.order.begin(),s.order.end(),rng);
                if(r&1){s.kind=1;s.obstruction=blocks[rng()%blocks.size()];}
            }
            int best=cost(s,1000000);
            ++stats[LOCAL];++stats[PROPOSALS];
            keep(s,best);
            for(int it=0;it<300 && used<allowance;++it) {
                Spec probe=s;
                int mode=rng()%6;
                if(s.kind!=2 && mode==0) {
                    probe.kind=!s.kind;
                    probe.obstruction=s.kind?0:blocks[rng()%blocks.size()];
                } else if(s.kind==1 && mode<=2) {
                    int i,j;
                    do {i=rng()%11;} while(!(s.obstruction&(1<<i)));
                    do {j=rng()%11;} while(s.obstruction&(1<<j));
                    probe.obstruction^=(1<<i)|(1<<j);
                } else {
                    int size=s.kind==2?4:12;
                    int start=s.kind==2?4*(rng()%3):0;
                    int i=start+rng()%size, j=start+rng()%(size-1);
                    if(j>=i)++j;
                    if(i>j)swap(i,j);
                    if(mode==4)reverse(probe.order.begin()+i,probe.order.begin()+j+1);
                    else if(mode==5)rotate(probe.order.begin()+i,probe.order.begin()+j,probe.order.begin()+j+1);
                    else swap(probe.order[i],probe.order[j]);
                }
                ++stats[PROPOSALS]; ++stats[LOCAL];
                int bound=int(local.size())<KEEP?1000000:max(best,local.back().error);
                int e=cost(probe,bound);
                if(e<=bound)keep(probe,e);
                if(e<=best){best=e;s=probe;}
            }
        }
    }

    vector<Pick> shortlist() {
        vector<Pick> out;
        auto insert=[&](Spec s,int err,double w) {
            if(none_of(out.begin(),out.end(),[&](auto&c){return c.model==s;}))
                out.push_back({s,err,w});
        };
        if(identity)insert(installed,0,2.*FACT+1.);
        for(int kind=0;kind<3;++kind) {
            const auto& group=kept[kind];
            // Approximate total mass with sampling weights if reservoir-capped.
            int size=int(group.size())-count(group.begin(),group.end(),installed);
            double countClass=double(stats[NSERIAL+kind]-(kind==0 && identity));
            double w=(kind==2?2.:kind==1?1./330:1.)*max(1.,countClass/max(1,size));
            for(auto &s:group)insert(s,0,w);
        }
        for(auto& item:local)if(!item.error || (out.empty() || out.front().error))
            insert(item.model,item.error,1.);
        stats[RETAINED]=out.size();
        if(out.size()<=1) {
            if(!out.empty())out[0].expected=1;
            return out;
        }
        constexpr int times=512;
        vector<array<int,times>> profile(out.size());
        double mass=0;
        for(auto& pick:out)mass+=pick.weight;
        mt19937 artificial{2841122};
        uniform_int_distribution<int> draw(0,6);
        for(int round=0;round<times;++round) {
            Case x;
            int a=0;
            for(int j=0;j<8;++j) {
                x.a[j]=a+=draw(artificial);
                for(int i=0;i<S;++i)x.p[j][i]=draw(artificial);
            }
            double votes[640]{};
            int i=0;
            for(const auto& pick:out) {
                ++stats[PROBES];
                int prev[S+1]{}, t=0;
                for(int j=0;j<8;++j)t=advance(pick.model,x,j,prev);
                profile[i++][round]=t;
                votes[t]+=pick.weight;
            }
            i=0;
            for(auto& pick:out)pick.expected+=votes[profile[i++][round]]/(mass*times);
        }
        auto label=[&](int i){return out[i].model==installed?3:out[i].model.kind;};
        bool included[4]{};
        vector<int> chosen;
        vector<int> distance(out.size(),times+1);
        auto priority=[&](int i){return distance[i]+(included[label(i)]?0:times+2);};
        while(chosen.size()<NOUT && chosen.size()<out.size()) {
            int top=-1;
            for(int i=0;i<int(out.size());++i)if(distance[i]>=0) {
                if(top<0 || out[i].error<out[top].error ||
                    (out[i].error==out[top].error && (priority(i)>priority(top) ||
                      (priority(i)==priority(top) && out[i].expected>out[top].expected))))top=i;
            }
            chosen.push_back(top);
            included[label(top)]=true;
            distance[top]=-1;
            for(int i=0;i<int(out.size());++i)if(distance[i]>0) {
                int d=0;
                for(int j=0;j<times;++j)d+=profile[i][j]!=profile[top][j];
                distance[i]=min(distance[i],d);
            }
        }
        vector<Pick> res;
        for(auto i:chosen)res.push_back(out[i]);
        return res;
    }

    vector<Pick> search() {
        bool separated=true;
        for(const Case&x:data)for(int j=1;j<J;++j)
            separated &= x.a[j]>=x.a[j-1]+x.total[j-1];
        partitions();
        if(separated) closed();
        else {
            int64_t regular=allowance*4/5;
            ++stats[PROPOSALS];
            identity=!cost(installed);
            if(free_ok) {
                build();
                if(free_ok && v[0].suffix.covers(required)) {
                    Order order;
                    if(v[0].viable)dfs(order,0,Bits{},parts.empty()?regular:regular/2);
                }
            }
            joined(regular);
        }
        if(exhausted || !(stats[NSERIAL]+stats[NBLOCK]+stats[NJOIN]))improve();
        stats[USED]=used;
        stats[COMPLETE]=!exhausted;
        stats[KNOWN_ID]=identity;
        return shortlist();
    }
};
}  // namespace

extern "C" int departure_fit(int n,const int *x,const int *y,int scale,int *buffer,
                             double *agreements,int64_t *stats) {
    if(n<1 || n>32 || scale<1 || scale>10)return -1;
    Engine solver(n,x,y,scale);
    auto result=solver.search();
    copy(solver.stats.begin(),solver.stats.end(),stats);
    for(const auto &a:result) {
        *buffer++=a.model.kind;
        for(int i:a.model.order)*buffer++=i;
        *buffer++=a.model.obstruction;
        *buffer++=a.error;
        *agreements++=a.expected;
    }
    return int(result.size());
}
