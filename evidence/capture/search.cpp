// Conventional prior inversion for the two-register measurement source.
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
constexpr int PROBES=512, STACK=25;
constexpr int64_t TOTAL=3840LL*120*3840*120;
enum { RAW, GUARD, COPY };
enum Meter {
    GATE, PAYLOAD, GCLASSES, PCLASSES, TERMS, TESTS, PAIRS, PFAIL,
    PROJECTED, NO_PATH, NO_GATE, EDGES, PREFIXES, SPLITS, EMPTY, RECTS,
    PRUNED, ITER, CAPPED, GMASS, CMASS, RAWCOUNT, WITNESSES,
    SAMPLED, DRAWS, MERGES, RESCORED, VOTES, DISTANCES, COUNTERS
};
using Bill=array<int64_t,COUNTERS>;

int calc(int op,int a,int b) {
    return op==0?a+b:op==1?a-b:op==2?min(a,b):max(a,b);
}
struct Expr {
    int a,b,c,f,g,side,weight;
    int eval(const int *x) const {
        if(c<0)return calc(f,x[a],x[b]);
        if(side)return calc(g,x[a],calc(f,x[b],x[c]));
        return calc(g,calc(f,x[a],x[b]),x[c]);
    }
    void write(int *p) const {
        p[0]=a;p[1]=b;p[2]=f;
        if(c>=0){p[3]=c;p[4]=g;p[5]=side;}
    }
};
struct Library {
    vector<Expr> gates, payloads;
    Library() {
        for(int a=0;a<6;++a)for(int b=a+1;b<6;++b) {
            for(int f=0;f<4;++f)payloads.push_back({a,b,-1,f,-1,0,f==1?1:2});
            payloads.push_back({b,a,-1,1,-1,0,1});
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
    bool constrain(const Mask& high,const Mask& low) {
        for(int j=0;j<WORDS;++j)w[j]&=high.w[j]|~low.w[j];
        return any();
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
    int64_t total=0,choices=0,canonical_twice=0;
};
struct Model {
    int law,sign,p,a,q,b;
    void canonical() {
        if(law!=RAW && make_pair(q,b)<make_pair(p,a)){swap(a,b);swap(p,q);}
    }
    bool operator<(const Model& m) const {
        return tie(law,sign,p,a,q,b)<tie(m.law,m.sign,m.p,m.a,m.q,m.b);
    }
};

struct Inverse {
    const Library& lib=primitives();
    const int *x,*y;
    int n,limit;
    size_t rect_cap;
    Bill bill{};
    vector<Bucket> g,p;
    vector<array<Mask,15>> gt;
    Mask all;
    Families feasible[2][2];
    map<Model,long double> mass;
    mt19937_64 rng{14471708};
    Signal target{};
    int law=0;
    Families *output=nullptr;
    int budget=0;
    bool stopped=false;
    Inverse(const int *xs,const int *ys,int length,int scale)
        :x(xs),y(ys),n(length),limit(12000000*scale),rect_cap(32768*scale),gt(length) {
        auto group=[&](const vector<Expr>& expr,vector<Bucket>& out,bool gate){
            map<Signal,int> ids;
            for(int i=0;i<int(expr.size());++i) {
                Signal eval{};
                for(int k=0;k<n;++k) {
                    int a=expr[i].eval(x+6*k);
                    eval[k]=gate?clamp(a,-6,7):a;
                }
                bill[TERMS]+=n;
                auto insert=ids.emplace(eval,int(out.size()));
                if(insert.second)out.push_back({eval,{},0});
                auto &bucket=out[insert.first->second];
                bucket.ids.push_back(i);
                bucket.mass+=expr[i].weight;
            }
        };
        group(lib.gates,g,true);
        group(lib.payloads,p,false);
        bill[GATE]=lib.gates.size();bill[PAYLOAD]=lib.payloads.size();
        bill[GCLASSES]=g.size(); bill[PCLASSES]=p.size();
        for(int i=0;i<int(g.size());++i) {
            all.set(i);
            for(int t=0;t<n;++t)for(int k=-7;k<g[i].values[t];++k)gt[t][k+7].set(i);
        }
    }

    // Necessary independently of how a pair is wired.
    bool possible(const Signal& a,const Signal& b) {
        unsigned history=0;
        for(int t=0;t<n;++t) {
            ++bill[TESTS];
            int prev=t%8?target[t-1]:0,v=target[t];
            if(t%8==0)history=1u<<6;
            history|=(1u<<(6+a[t]))|(1u<<(6+b[t]));
            if(!(history&(1u<<(6+v))))return false;
            if(v>prev && a[t]!=v && b[t]!=v)return false;
            if(v!=prev && a[t]>v && b[t]>v)return false;
        }
        return true;
    }

    static int code(int a,int b){return (a+6)*13+b+6;}

    // Forward and backward feasibility with arbitrary write decisions. At each
    // tick, at most 25 states have the observed maximum. Use only transitions
    // that belong to a complete relaxed trajectory to screen each trigger.
    bool project(int i,int j,Mask& ga,Mask& gb) {
        auto& a=p[i].values;auto& b=p[j].values;
        ++bill[PROJECTED];
        for(int start=0;start<n;start+=8) {
            int path[9][STACK];
            int counts[9]={1};
            path[0][0]=code(0,0);
            for(int step=0;step<8;++step) {
                int t=start+step;
                bool seen[169]{};
                for(int u=0;u<counts[step];++u) {
                    int k=path[step][u],x=k/13-6,y=k%13-6;
                    int fa=law==GUARD?x:y,fb=law==GUARD?y:x;
                    bill[EDGES]+=4;
                    for(int z=0;z<4;++z) {
                        int aa=(z&1)?a[t]:fa,bb=(z&2)?b[t]:fb;
                        if(max(aa,bb)!=target[t])continue;
                        int l=code(aa,bb);
                        if(!seen[l]) {
                            seen[l]=true;
                            path[step+1][counts[step+1]++]=l;
                        }
                    }
                }
                if(!counts[step+1]){++bill[NO_PATH];return false;}
            }
            bool live[2][169]{};
            for(int u=0;u<counts[8];++u)live[0][path[8][u]]=true;
            for(int step=7;step>=0;--step) {
                int t=start+step;
                int ax=7,ay=7,bx=-7,by=-7;
                for(int u=0;u<counts[step];++u) {
                    int k=path[step][u],x=k/13-6,y=k%13-6;
                    int fa=law==GUARD?x:y,fb=law==GUARD?y:x;
                    int ta=law==GUARD?y:0,tb=law==GUARD?x:0;
                    bill[EDGES]+=4;
                    live[step&1][k]=false;
                    for(int z=0;z<4;++z) {
                        int aa=(z&1)?a[t]:fa,bb=(z&2)?b[t]:fb;
                        if(max(aa,bb)!=target[t] || !live[1-(step&1)][code(aa,bb)])continue;
                        live[step&1][k]=true;
                        if(z&1)ax=min(ax,ta);else bx=max(bx,ta);
                        if(z&2)ay=min(ay,tb);else by=max(by,tb);
                    }
                }
                if((ax>bx && !ga.constrain(gt[t][7+ax],gt[t][7+bx])) ||
                   (ay>by && !gb.constrain(gt[t][7+ay],gt[t][7+by]))) {
                    ++bill[NO_GATE];return false;
                }
            }
        }
        return true;
    }

    // Save a disjoint rectangular product of compatible gate buckets.
    void accept(int i,int j,const Mask& ga,const Mask& gb) {
        int am=0,bm=0,ac=0,bc=0;
        ga.each([&](int k){am+=g[k].mass;ac+=int(g[k].ids.size());});
        gb.each([&](int k){bm+=g[k].mass;bc+=int(g[k].ids.size());});
        int64_t w=int64_t(am)*bm*p[i].mass*p[j].mass*(i==j?1:2);
        output->total+=w;
        int64_t pairs=int64_t(ac)*bc*p[i].ids.size()*p[j].ids.size();
        output->choices+=pairs;
        // When p and q lie in the same paid bucket, count unordered programs
        // by averaging ordered count and the fixed points of register exchange.
        if(i!=j)output->canonical_twice+=2*pairs;
        else {
            int64_t diag=0;
            ga.intersect(gb,true).each([&](int k){diag+=g[k].ids.size();});
            output->canonical_twice+=pairs+diag*p[i].ids.size();
        }
        output->groups.push_back({ga,gb,i,j,am,bm,output->total});
        ++bill[RECTS];
        if(output->groups.size()>=rect_cap)stopped=true;
    }

    void explore(int t,int olda,int oldb,int i,int j,const Mask& ga,const Mask& gb) {
        if(stopped)return;
        if(t==n){accept(i,j,ga,gb);return;}
        ++bill[PREFIXES];
        if(++budget>=limit){stopped=true;return;}
        if(t%8==0)olda=oldb=0;
        int fa=law==GUARD?olda:oldb,fb=law==GUARD?oldb:olda;
        int a=p[i].values[t],b=p[j].values[t];
        const Mask &ha=gt[t][7+(law==GUARD?oldb:0)], &hb=gt[t][7+(law==GUARD?olda:0)];
        // Avoid splitting a factor if its two destinations are identical.
        for(int z=0;z<=(a!=fa);++z) {
            int va=z?a:fa;
            if(va>target[t])continue;
            auto nextA=a==fa?ga:ga.intersect(ha,z);
            if(!nextA.any()){++bill[EMPTY];continue;}
            for(int u=0;u<=(b!=fb);++u) {
                ++bill[SPLITS];
                int vb=u?b:fb;
                if(max(va,vb)!=target[t]){++bill[PRUNED];continue;}
                auto nextB=b==fb?gb:gb.intersect(hb,u);
                if(!nextB.any()){++bill[EMPTY];continue;}
                explore(t+1,va,vb,i,j,nextA,nextB);
            }
        }
    }

    void solve() {
        bool zeros=all_of(y,y+n,[](int a){return a==0;});
        for(int s=0;s<(zeros?1:2);++s) {
            int sign=s?-1:1;
            for(int t=0;t<n;++t)target[t]=sign*y[t];
            for(law=GUARD;law<=COPY;++law) {
                output=&feasible[law-1][s];stopped=false;budget=0;
                for(int i=0;i<int(p.size()) && !stopped;++i)for(int j=i;j<int(p.size()) && !stopped;++j) {
                    ++bill[PAIRS];
                    if(!possible(p[i].values,p[j].values)){++bill[PFAIL];continue;}
                    Mask a=all,b=all;
                    if(project(i,j,a,b))explore(0,0,0,i,j,a,b);
                }
                bill[ITER]+=budget;
                bill[CAPPED]+=stopped;
                bill[law==GUARD?GMASS:CMASS]+=output->total;
                bill[WITNESSES]+=output->choices;
            }
        }
    }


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
               lib.payloads[m.p].weight*lib.payloads[m.q].weight*
               (m.a==m.b && m.p==m.q?1:2);
    }

    void add(Model m,long double value) {
        m.canonical();
        ++bill[DRAWS];
        auto item=mass.emplace(m,value);
        if(!item.second) {++bill[MERGES];item.first->second+=value;}
    }

    void models(bool expand) {
        for(int type=GUARD;type<=COPY;++type)for(int s=0;s<2;++s) {
            auto &f=feasible[type-1][s];
            int sign=s?-1:1;
            if(expand || f.choices<=768) {
                for(auto &r:f.groups) {
                    r.a.each([&](int ia) {r.b.each([&](int ib) {
                        for(int a:g[ia].ids) for(int b:g[ib].ids)
                            for(int l:p[r.p].ids) for(int u:p[r.q].ids) {
                                int w=lib.gates[a].weight*lib.gates[b].weight*
                                      lib.payloads[l].weight*lib.payloads[u].weight;
                                add({type,sign,l,a,u,b},w*(r.p==r.q?1:2));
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
                    int l=from(r.p,p,lib.payloads),u=from(r.q,p,lib.payloads);
                    int a=gate(r.a,r.am),b=gate(r.b,r.bm);
                    add({type,sign,l,a,u,b},stop-start);
                }
            }
        }
    }

    int next(const Model &m,const int *row,int &a,int &b) const {
        if(m.law==RAW)return row[m.p];
        bool guard=m.law==GUARD;
        int left=lib.gates[m.a].eval(row)>(guard?b:0)?
                 lib.payloads[m.p].eval(row):(guard?a:b);
        int right=lib.gates[m.b].eval(row)>(guard?a:0)?
                  lib.payloads[m.q].eval(row):(guard?b:a);
        a=left;b=right;
        return max(a,b);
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
        for(int type=GUARD;type<=COPY;++type)for(int s=0;s<2;++s) {
            auto& f=feasible[type-1][s];
            counts[2*type+s]=f.total;
            counts[7]+=f.canonical_twice/2;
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
        vector<array<int8_t,PROBES>> profile(count);
        mt19937 draw{24972385};
        uniform_int_distribution<int> level(-3,3);
        for(int t=0;t<PROBES;++t) {
            int design[13][6];
            for(auto& row:design)for(int &v:row)v=level(draw);
            double votes[13]{};
            for(int i=0;i<count;++i) {
                auto m=candidates[i].m;
                int a=0,b=0,v=0;
                for(auto &row:design)v=next(m,row,a,b);
                int label=m.sign*v+6;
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
            inv.lib.gates[m.a].write(records+3);inv.lib.payloads[m.p].write(records+9);
            inv.lib.gates[m.b].write(records+12);inv.lib.payloads[m.q].write(records+18);
        }else records[3]=m.p;
        records+=21;
        *masses++=r.error?0:inv.prior(m);
        if(utility) {
            *utility++=r.agreement;
            *utility++=r.represented;
        }
    }
    copy(inv.bill.begin(),inv.bill.end(),usage);
    return int(answers.size());
}

extern "C" int capture_fit(int lots,const int *x,const int *y,int scale,
                           int *records,int64_t *masses,double *utility,int64_t *counts,
                           int64_t *usage) {
    return search(lots,x,y,scale,records,masses,utility,counts,usage,0);
}

extern "C" int capture_support(int lots,const int *x,const int *y,int scale,
                               int *records,int64_t *masses,int64_t *counts,int64_t *usage,
                               int max_all) {
    if(max_all<1 || max_all>65536)return -1;
    return search(lots,x,y,scale,records,masses,nullptr,counts,usage,max_all);
}
