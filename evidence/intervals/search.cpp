// Conventional prior inversion for the interval-difference source.
// g++ -std=c++17 -O3 -march=native -fPIC -shared search.cpp -o libsearch.so
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

using namespace std;
namespace {
constexpr int PERIOD=8, T=256, WORDS=16, SIZE=1024, EXPORT=16;
constexpr int PROBES=512, MAX_REPLY=234;
constexpr int64_t TOTAL=3840LL*3840*3840*3840;
enum { RAW, CASCADE, FEEDBACK };
enum Meter {
    EXPRESSIONS, CLASSES, TERMS, PAIRS, FIRST, FIRST_KEEP, EDGES, RELAXED,
    CANDIDATES, PREFIXES, SPLITS, EMPTY, RECTS, PRUNED, CAPPED, CMASS,
    FMASS, RAWCOUNT, WITNESSES,
    SAMPLED, DRAWS, MERGES, RESCORED, VOTES, DISTANCES, COUNTERS
};
using Bill=array<int64_t,COUNTERS>;

int calc(int op,int a,int b) {
    return op==0?a+b:op==1?a-b:op==2?min(a,b):max(a,b);
}
struct Expr {
    int a,b,c,f,g,side,weight;
    int eval(const int *x) const {
        if(side)return calc(g,x[a],calc(f,x[b],x[c]));
        return calc(g,calc(f,x[a],x[b]),x[c]);
    }
    void write(int *p) const {
        p[0]=a;p[1]=b;p[2]=f;
        p[3]=c;p[4]=g;p[5]=side;
    }
};
struct Library {
    vector<Expr> gates;
    Library() {
        for(int a=0;a<6;++a)for(int b=a+1;b<6;++b) {
            for(int c=b+1;c<6;++c) {
                // Exact equality over all 343 assignments of the three arguments.
                map<array<int8_t,343>,int> index;
                array<int,3> v{a,b,c};
                do {
                    for(int f=0;f<4;++f)for(int g=0;g<4;++g)for(int s=0;s<2;++s) {
                        Expr e{v[0],v[1],v[2],f,g,s,1};
                        int x[6]{};
                        array<int8_t,343> key;
                        int pos=0;
                        for(x[a]=-3;x[a]<=3;++x[a])for(x[b]=-3;x[b]<=3;++x[b])
                            for(x[c]=-3;x[c]<=3;++x[c])key[pos++]=e.eval(x);
                        auto entry=index.emplace(key,int(gates.size()));
                        if(entry.second)gates.push_back(e);
                        else ++gates[entry.first->second].weight;
                    }
                } while(next_permutation(v.begin(),v.end()));
            }
        }
    }
};
const Library& primitives(){static const Library lib;return lib;}

using Signal=array<int8_t,T>;
struct Bucket {
    Signal values;
    vector<int> ids;
    int mass=0;
};

struct Mask {
    uint64_t w[WORDS]{};
    void set(int i){w[i>>6]|=uint64_t(1)<<(i&63);}
    bool any() const {
        uint64_t z=0;
        for(auto a:w)z|=a;
        return z!=0;
    }
    Mask intersect(const Mask& hit, bool yes) const {
        Mask out;
        for(int j=0;j<WORDS;++j)out.w[j]=w[j] & (yes?hit.w[j]:~hit.w[j]);
        return out;
    }
    void unite(const Mask &other) {
        for(int i=0;i<WORDS;++i)w[i]|=other.w[i];
    }
    template<class F> void each(F f) const {
        for(int j=0;j<WORDS;++j)for(uint64_t a=w[j];a;a&=a-1)f(64*j+__builtin_ctzll(a));
    }
};

struct Group {
    Mask a,b;
    int p,q,am,bm;
    int64_t cumulative;
};
struct Families {
    vector<Group> groups;
    int64_t total=0,choices=0;
};
struct Model {
    int law,sign,p,a,q,b;
    bool operator<(const Model& m) const {
        return tie(law,sign,p,a,q,b)<tie(m.law,m.sign,m.p,m.a,m.q,m.b);
    }
};

struct Inverse {
    const Library& lib=primitives();
    const int *x,*y;
    int n,limit;
    size_t rect_cap;
    bool zeros;
    Bill bill{};
    vector<Bucket> g;
    vector<array<Mask,20>> gt,eq;
    Mask all,empty;
    Families feasible[2][2];
    map<Model,long double> mass;
    mt19937_64 rng{86851333};
    array<int,T> target{};
    int law=0;
    Families *output=nullptr;
    int budget=0;
    bool stopped=false;

    Inverse(const int *xs,const int *ys,int length,int scale)
        :x(xs),y(ys),n(length),limit(12000000*scale),rect_cap(32768*scale),
         zeros(all_of(y,y+n,[](int a){return !a;})),gt(length),eq(length) {
        map<Signal,int> ids;
        for(int i=0;i<int(lib.gates.size());++i) {
            Signal v{};
            for(int t=0;t<n;++t)v[t]=lib.gates[i].eval(x+6*t);
            bill[TERMS]+=n;
            auto seen=ids.emplace(v,int(g.size()));
            if(seen.second)g.push_back({v,{},0});
            Bucket& entry=g[seen.first->second];
            entry.ids.push_back(i);
            entry.mass+=lib.gates[i].weight;
        }
        bill[EXPRESSIONS]=lib.gates.size();
        bill[CLASSES]=g.size();
        for(int i=0;i<int(g.size());++i) {
            all.set(i);
            for(int t=0;t<n;++t) {
                int v=g[i].values[t];
                eq[t][v+9].set(i);
                for(int k=-10;k<v;++k)gt[t][k+10].set(i);
            }
        }
    }

    const Mask& equal(int t,int v) const {
        return v < -9 || v>9 ? empty : eq[t][v+9];
    }
    const Mask& above(int t,int v) const {return gt[t][clamp(v,-10,9)+10];}

    // Fix P. Track sets of Q expressions by possible A, relaxing the two
    // boundary decisions to arbitrary bits. B is fixed by the measured gap.
    Mask payloads(int i) {
        const auto& p=g[i].values;
        Mask active=all;
        for(int t=0;t<n;t+=PERIOD) {
            ++bill[FIRST];
            active=active.intersect(equal(t,p[t]-target[t]),true);
            if(!active.any())return active;
        }
        active.each([&](int){++bill[FIRST_KEEP];});
        struct State { int a; Mask m; };
        for(int start=0;start<n;start+=PERIOD) {
            // Every A after k samples is a sum of one of the k suffixes.
            State path[2][PERIOD];
            int count=1;
            path[0][0]={p[start],active};
            for(int step=1;step<PERIOD;++step) {
                int t=start+step, size=0;
                auto &current=path[(step-1)&1], &next=path[step&1];
                for(int r=0;r<count;++r) {
                    int a=current[r].a, b=a-target[t-1];
                    for(int carry=0;carry<=(a!=0);++carry) {
                        ++bill[EDGES];
                        int aa=p[t]+carry*a,bb=aa-target[t];
                        Mask m=equal(t,bb);
                        if(b)m.unite(equal(t,bb-b));
                        m=m.intersect(current[r].m,true);
                        if(!m.any())continue;
                        int k=0;
                        while(k<size && next[k].a!=aa)++k;
                        if(k==size)next[size++]={aa,m};
                        else next[k].m.unite(m);
                    }
                }
                count=size;
                if(!count)return empty;
            }
            active=empty;
            for(int k=0;k<count;++k)active.unite(path[1][k].m);
        }
        return active;
    }

    void accept(int i,int j,const Mask& ga,const Mask& gb) {
        int am=0,bm=0,ac=0,bc=0;
        ga.each([&](int k){am+=g[k].mass;ac+=int(g[k].ids.size());});
        gb.each([&](int k){bm+=g[k].mass;bc+=int(g[k].ids.size());});
        output->total+=int64_t(am)*bm*g[i].mass*g[j].mass;
        output->choices+=int64_t(ac)*bc*g[i].ids.size()*g[j].ids.size();
        output->groups.push_back({ga,gb,i,j,am,bm,output->total});
        ++bill[RECTS];
        if(output->groups.size()>=rect_cap)stopped=true;
    }

    // Given A', there is only one possible B'. If an old total equals zero,
    // its boundary is unobserved and no trigger constraint should be added.
    void explore(int t,int a,int i,int j,const Mask& ga,const Mask& gb) {
        if(stopped)return;
        if(t==n){accept(i,j,ga,gb);return;}
        ++bill[PREFIXES];
        if(++budget>=limit){stopped=true;return;}
        if(t%PERIOD==0)a=0;
        int b=t%PERIOD ? a-target[t-1] : 0;
        bool cascade=law==CASCADE;
        for(int carry=0;carry<=(a!=0);++carry) {
            ++bill[SPLITS];
            int aa=g[i].values[t]+a*carry;
            int delta=aa-target[t]-g[j].values[t];
            if(delta && delta!=b){++bill[PRUNED];continue;}
            Mask ma=a ? ga.intersect(above(t,cascade?0:b),!carry) : ga;
            if(!ma.any()){++bill[EMPTY];continue;}
            Mask mb=b ? gb.intersect(above(t,cascade?aa:a),!delta) : gb;
            if(!mb.any()){++bill[EMPTY];continue;}
            explore(t+1,aa,i,j,ma,mb);
        }
    }

    void solve() {
        vector<Mask> available(g.size());
        for(int s=0;s<(zeros?1:2);++s) {
            for(int t=0;t<n;++t)target[t]=s?-y[t]:y[t];
            for(int i=0;i<int(g.size());++i) {
                bill[PAIRS]+=g.size();
                available[i]=payloads(i);
                available[i].each([&](int){++bill[RELAXED];});
            }
            // Swapping both assignments in feedback negates the output.
            // For nonzero evidence the negative-sign stratum is an exact copy.
            for(law=CASCADE;law<=(s?CASCADE:FEEDBACK);++law) {
                output=&feasible[law-1][s];stopped=false;budget=0;
                for(int i=0;i<int(g.size()) && !stopped;++i) {
                    available[i].each([&](int j){
                        if(!stopped){++bill[CANDIDATES];explore(0,0,i,j,all,all);}
                    });
                }
                bill[CAPPED]+=stopped;
                bill[law==CASCADE?CMASS:FMASS]+=output->total;
                bill[WITNESSES]+=output->choices;
            }
        }
        if(!zeros)bill[FMASS]*=2;
    }
    int fold(int type) const {return type==FEEDBACK && !zeros ? 2 : 1;}
    int from(int id,const vector<Bucket>& buckets,const vector<Expr>& expr) {
        auto &b=buckets[id];
        int r=int(rng()%b.mass);
        for(int i:b.ids)if((r-=expr[i].weight)<0)return i;
        return b.ids.back();
    }
    int gate(const Mask &m,int weight) {
        int r=int(rng()%weight), index=-1;
        m.each([&](int i){
            if(index<0 && (r-=g[i].mass)<0)index=i;
        });
        return from(index,g,lib.gates);
    }

    int64_t prior(Model m) const {
        if(m.law==RAW)return m.p?TOTAL/5:2*TOTAL;
        return int64_t(lib.gates[m.a].weight)*lib.gates[m.b].weight*
               lib.gates[m.p].weight*lib.gates[m.q].weight*fold(m.law);
    }

    void add(Model m,long double value) {
        ++bill[DRAWS];
        auto item=mass.emplace(m,value);
        if(!item.second) {++bill[MERGES];item.first->second+=value;}
    }

    void models(bool expand) {
        for(int type=CASCADE;type<=FEEDBACK;++type)for(int s=0;s<2;++s) {
            auto &f=feasible[type-1][s];
            int sign=s?-1:1;
            if(expand || f.choices<=768) {
                for(auto &r:f.groups) {
                    r.a.each([&](int ia) {r.b.each([&](int ib) {
                        for(int a:g[ia].ids) for(int b:g[ib].ids)
                            for(int l:g[r.p].ids) for(int u:g[r.q].ids) {
                                int w=lib.gates[a].weight*lib.gates[b].weight*
                                      lib.gates[l].weight*lib.gates[u].weight;
                                add({type,sign,l,a,u,b},w*fold(type));
                            }
                    });});
                }
            } else {
                ++bill[SAMPLED];
                // Stratify in prior mass over rectangles, then sample the four operands.
                constexpr int count=384;
                size_t j=0;
                for(int k=0;k<count;++k) {
                    int64_t start=f.total*k/count,stop=f.total*(k+1)/count;
                    int64_t ticket=start+rng()%(stop-start);
                    while(f.groups[j].cumulative<=ticket)++j;
                    const auto &r=f.groups[j];
                    int l=from(r.p,g,lib.gates),u=from(r.q,g,lib.gates);
                    int a=gate(r.a,r.am),b=gate(r.b,r.bm);
                    add({type,sign,l,a,u,b},(stop-start)*fold(type));
                }
            }
        }
    }

    int next(const Model &m,const int *row,int &a,int &b) const {
        if(m.law==RAW)return row[m.p];
        bool cascade=m.law==CASCADE;
        int left=lib.gates[m.p].eval(row)+(lib.gates[m.a].eval(row)>(cascade?0:b)?0:a);
        int right=lib.gates[m.q].eval(row)+(lib.gates[m.b].eval(row)>(cascade?left:a)?0:b);
        a=left;b=right;
        return a-b;
    }

    struct Result {
        Model m;
        int error;
        long double w;
        double agreement=0,represented=0;
    };
    Result check(Model m) {
        int a=0,b=0,plus=0,minus=0;
        ++bill[RESCORED];
        for(int t=0;t<n;++t) {
            if(t%8==0)a=b=0;
            int v=next(m,x+t*6,a,b);
            plus+=abs(v-y[t]);
            minus+=abs(v+y[t]);
        }
        m.sign=plus<=minus?1:-1;
        return {m,min(plus,minus),0};
    }

    vector<Result> choose(int64_t *counts,int max_all=0) {
        vector<Result> candidates;
        int64_t denominator=0;
        for(int i=0;i<6;++i) {
            auto raw=check({RAW,1,i,0,0,0});
            if(!raw.error) {
                ++bill[RAWCOUNT];
                ++counts[raw.m.sign<0];
                add(raw.m,prior(raw.m));
                denominator+=prior(raw.m);
            }
            candidates.push_back(raw);
        }
        for(int type=CASCADE;type<=FEEDBACK;++type)for(int s=0;s<2;++s) {
            auto& f=feasible[type-1][s];
            counts[2*type+s]=type==FEEDBACK && s && !zeros ? feasible[1][0].total : f.total;
            counts[7]+=f.choices;
            denominator+=counts[2*type+s];
        }
        counts[6]=denominator;
        counts[7]+=bill[RAWCOUNT];
        if(max_all && (bill[CAPPED] || counts[7]>max_all || !denominator))return {};
        models(max_all>0);
        if(mass.empty()) {
            stable_sort(candidates.begin(),candidates.end(),
                        [](const Result& a,const Result& b){return a.error<b.error;});
            return candidates;
        }
        candidates.clear();
        for(const auto& kv:mass) {
            Result z=check(kv.first);
            if(z.error || z.m.sign!=kv.first.sign)return {};
            if(!bill[SAMPLED] && !bill[CAPPED] && kv.second!=prior(z.m))return {};
            z.w=kv.second/denominator;
            candidates.push_back(z);
        }
        if(max_all)return candidates;
        if(candidates.size()==1) {
            candidates[0].agreement=1;candidates[0].represented=1;
            return candidates;
        }

        // Expected agreement over the retained posterior, using independent unlabeled designs.
        int count=int(candidates.size());
        vector<array<int16_t,PROBES>> profile(count);
        mt19937 draw{58337871};
        uniform_int_distribution<int> level(-3,3);
        for(int t=0;t<PROBES;++t) {
            int design[13][6];
            for(auto& row:design)for(int &v:row)v=level(draw);
            double votes[2*MAX_REPLY+1]{};
            for(int i=0;i<count;++i) {
                auto m=candidates[i].m;
                int a=0,b=0,v=0;
                for(auto &row:design)v=next(m,row,a,b);
                int label=m.sign*v+MAX_REPLY;
                profile[i][t]=label;
                votes[label]+=double(candidates[i].w);
                ++bill[VOTES];
            }
            for(int i=0;i<count;++i)candidates[i].agreement+=votes[profile[i][t]]/PROBES;
        }
        // Preserve every model when possible. Otherwise buy with a diverse bank.
        vector<Result> bank;
        vector<int> distance(count,PROBES+1),owner(count,-1);
        for(int k=0;k<min(EXPORT,count);++k) {
            int best=-1;
            for(int i=0;i<count;++i)if(distance[i]>=0) {
                if(best<0 || distance[i]>distance[best] ||
                   (distance[i]==distance[best] &&
                    tie(candidates[i].agreement,candidates[i].w)>
                    tie(candidates[best].agreement,candidates[best].w)))best=i;
            }
            bank.push_back(candidates[best]);
            distance[best]=-1;owner[best]=k;
            for(int i=0;i<count;++i)if(distance[i]>0) {
                int d=0;
                for(int t=0;t<PROBES;++t)d+=profile[i][t]!=profile[best][t];
                ++bill[DISTANCES];
                if(d<distance[i]){distance[i]=d;owner[i]=k;}
            }
        }
        for(int i=0;i<count;++i)bank[owner[i]].represented+=double(candidates[i].w);
        return bank;
    }
};
} // namespace

static int search(int lots,const int *x,const int *y,int scale,
                           int *records,int64_t *masses,double *utility,int64_t *counts,
                           int64_t *usage,int max_all) {
    if(lots<4 || lots>32 || scale<1 || scale>10 || primitives().gates.size()>SIZE)return -1;
    Inverse inv(x,y,lots*8,scale);
    inv.solve();
    auto answers=inv.choose(counts,max_all);
    if(max_all) {
        if(!inv.bill[CAPPED] && counts[7]<=max_all && int64_t(answers.size())!=counts[7])return -2;
        if(int(answers.size())>max_all)return -2;
    }else if(answers.empty() || answers.size()>EXPORT)return -2;
    for(auto& r:answers) {
        auto& m=r.m;
        records[0]=m.law;records[1]=m.sign;records[2]=r.error;
        if(m.law) {
            inv.lib.gates[m.a].write(records+3);inv.lib.gates[m.p].write(records+9);
            inv.lib.gates[m.b].write(records+15);inv.lib.gates[m.q].write(records+21);
        }else records[3]=m.p;
        records+=27;
        *masses++=r.error?0:inv.prior(m);
        if(utility) {
            *utility++=r.agreement;
            *utility++=r.represented;
        }
    }
    copy(inv.bill.begin(),inv.bill.end(),usage);
    return int(answers.size());
}

extern "C" int interval_fit(int lots,const int *x,const int *y,int scale,
                           int *records,int64_t *masses,double *utility,int64_t *counts,
                           int64_t *usage) {
    return search(lots,x,y,scale,records,masses,utility,counts,usage,0);
}

extern "C" int interval_support(int lots,const int *x,const int *y,int scale,
                               int *records,int64_t *masses,int64_t *counts,int64_t *usage,
                               int max_all) {
    if(max_all<1 || max_all>65536)return -1;
    return search(lots,x,y,scale,records,masses,nullptr,counts,usage,max_all);
}
