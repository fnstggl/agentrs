// Importance sampling and single-graph decision for bounded prefill probes.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <numeric>
#include <random>
#include <unordered_map>
#include <vector>
using namespace std;
namespace {
constexpr int KEYS=21, SLOTS=7, ALL=127, OUT=128;
constexpr double READS=182509367040000., WRITES=414847224363337920.;
using Bits=uint32_t;
using Labels=array<uint8_t,KEYS>;
int pop(Bits v){return __builtin_popcount(v);}
int bit(Bits v){return __builtin_ctz(v);}
int pick(Bits set,int i){while(i-->0)set&=set-1;return bit(set);}
struct Random {
    mt19937_64 gen;
    explicit Random(int seed):gen(seed){}
    int below(uint64_t n){
        uint64_t a;
        do {a=gen();}while(a<(-n)%n);
        return int(a%n);
    }
};

struct Model {
    int kind=0; // zero is flat with no shift
    Labels w{},r{};
    array<Bits,7> slots{};
    void refresh() {
        slots.fill(0);
        if(kind)for(int k=0;k<KEYS;++k)slots[w[k]]|=1u<<k;
    }
    void emit(int *dst) const {
        *dst++=kind;
        for(auto x:w)*dst++=x;
        for(auto x:r)*dst++=x;
    }
};

int submit(int kind,int a,int b){return kind==1?b:min(6,a+b);}
struct Question {
    int reader,observed,n;
    int key[3],value[3];
    explicit Question(const int *row):reader(row[0]),observed(row[1]),n(row[2]) {
        for(int i=0;i<n;++i){key[i]=row[3+2*i];value[i]=row[4+2*i];}
    }
    bool accepts(int z) const {return observed==(reader%7==5?z/2:z);}
    bool verify(const Model& m) const {
        int z=0;
        if(m.kind)for(int i=0;i<n;++i)if(m.w[key[i]]==m.r[reader])
            z=submit(m.kind,z,value[i]);
        return accepts(z);
    }
};

// A cube prescribes presence and absence of selected writers for one read.
struct Cube {int yes,no;};
struct Factor {
    int reader;
    vector<Cube> boxes;
};
struct DSU {
    int p[42];
    DSU(){iota(p,p+42,0);}
    int find(int k){return p[k]==k?k:p[k]=find(p[k]);}
    void join(int i,int j){p[find(i)]=find(j);}
};

vector<Cube> partition_patterns(int patterns,int n) {
    int yes=(1<<n)-1, no=yes;
    for(int j=0;j<1<<n;++j)if(patterns>>j&1){yes&=j;no&=~j;}
    if(pop(patterns)==(1<<(n-pop(yes|no))))return {{yes,no}};
    vector<Cube> best;
    for(int pos=0;pos<n;++pos)if(!((yes|no)>>pos&1)) {
        int left=0;
        for(int j=0;j<1<<n;++j)if(j>>pos&1)left|=1<<j;
        auto x=partition_patterns(patterns&left,n), y=partition_patterns(patterns&~left,n);
        if(best.empty() || x.size()+y.size()<best.size()) {
            best=x;
            best.insert(best.end(),y.begin(),y.end());
        }
    }
    return best;
}

enum Receipt { POSSIBLE, HEAVY, FIXED, EXCLUDED, RESIDUAL, BOXES,
               ATTEMPTS, READ_FAIL, EMPTY_DOMAIN, BOX_FAIL, UNUSED_SLOT,
               PASSED, BOX_TESTS, ASSIGNMENTS, NCOUNTS };
struct Proposal {
    int kind;
    int64_t *bill;
    int owner[21]{},group[21]{},size[21]{},heavy=0,groups=0;
    Bits conflict[21]{},negative[21]{};
    vector<Factor> factors;
    double read_ratio=0;
    Proposal(int k,const vector<Question>& tape,int64_t *work):kind(k),bill(work) {
        DSU d;
        Bits forbidden[21]{};
        for(auto& q:tape) {
            int m=0,key[3]{},position[3]{};
            for(int i=0;i<q.n;++i) {
                int j=0;while(j<m && key[j]!=q.key[i])++j;
                if(j==m)key[m++]=q.key[i];
                position[i]=j;
            }
            int allowed=0,yes=(1<<m)-1,no=yes;
            for(int mask=0;mask<(1<<m);++mask) {
                int z=0;
                for(int j=0;j<q.n;++j)if(mask>>position[j]&1)
                    z=submit(kind,z,q.value[j]);
                if(q.accepts(z)){allowed|=1<<mask;yes&=mask;no&=~mask;}
            }
            if(!allowed)return;
            for(int j=0;j<m;++j) {
                if(yes>>j&1)d.join(q.reader,21+key[j]);
                if(no>>j&1)forbidden[key[j]]|=1u<<q.reader;
            }
            auto cubes=partition_patterns(allowed,m);
            if(cubes.size()<2)continue;
            Factor factor{q.reader,{}};
            for(auto box:cubes) {
                Cube c{0,0};
                for(int j=0;j<m;++j) {
                    if((box.yes&~yes)>>j&1)c.yes|=1<<key[j];
                    if((box.no&~no)>>j&1)c.no|=1<<key[j];
                }
                factor.boxes.push_back(c);
            }
            factors.push_back(factor);
            bill[BOXES]+=int64_t(cubes.size());
        }
        bill[RESIDUAL]=int64_t(factors.size());

        // Read groups linked through forced writer equalities occupy one color.
        int sizes[42]{},id[42];
        Bits edges[42]{};
        fill(id,id+42,-1);
        vector<int> components;
        for(int b=0;b<21;++b) {
            int a=d.find(b);
            if(!sizes[a]++)components.push_back(a);
            if(sizes[a]>3)return;
        }
        for(int i=0;i<21;++i) {
            int root=d.find(i+21);
            if(!sizes[root])continue;
            for(Bits z=forbidden[i];z;z&=z-1) {
                int j=d.find(bit(z));
                if(j==root)return;
                int u=int(find(components.begin(),components.end(),root)-components.begin());
                int v=int(find(components.begin(),components.end(),j)-components.begin());
                edges[root]|=1u<<v;edges[j]|=1u<<u;
            }
        }
        stable_sort(components.begin(),components.end(),[&](int a,int b){
            if(sizes[a]!=sizes[b])return sizes[a]>sizes[b];
            return pop(edges[a])>pop(edges[b]);
        });
        for(int c:components) {
            size[groups]=sizes[c];id[c]=groups++;heavy+=sizes[c]>1;
        }
        bill[HEAVY]=heavy;
        if(heavy>7)return;
        for(int b=0;b<21;++b)group[b]=id[d.find(b)];
        for(int i=0;i<21;++i) {
            owner[i]=id[d.find(i+21)];
            bill[FIXED]+=owner[i]>=0;
            for(Bits z=forbidden[i];z;z&=z-1) {
                int j=group[bit(z)];
                negative[i]|=1u<<j;
                if(owner[i]>=0)conflict[max(owner[i],j)]|=1u<<min(owner[i],j);
            }
            bill[EXCLUDED]+=pop(negative[i]);
        }

        // Count all balanced read assignments that satisfy the forced equalities.
        double ways=1;
        int singles=groups-heavy;
        for(int j=0;j<heavy;++j)ways*=7-j;
        for(int i=2;i<=singles;++i)ways*=i;
        for(int i=heavy;i<7;++i)ways/=6;
        read_ratio=ways/READS;
        bill[POSSIBLE]=1;
    }

    double draw(Random& rng,Model& model) {
        ++bill[ATTEMPTS];
        double weight=read_ratio;
        model.kind=kind;
        int available[7]={3,3,3,3,3,3,3},color[21];
        for(int j=0;j<heavy;++j){color[j]=j;available[j]-=size[j];}
        for(int j=heavy;j<groups;++j) {
            int exclude=0;
            for(Bits z=conflict[j];z;z&=z-1)exclude|=1<<color[bit(z)];
            int count=groups-j;
            for(Bits z=exclude;z;z&=z-1)count-=available[bit(z)];
            if(!count){++bill[READ_FAIL];return 0;}
            if(exclude)weight*=double(count)/(groups-j);
            int rank=rng.below(count);
            for(int u=0;u<7;++u)if(!((exclude>>u)&1) && (rank-=available[u])<0) {
                color[j]=u;--available[u];break;
            }
        }
        for(int b=0;b<21;++b)model.r[b]=color[group[b]];
        int domain[21];
        uint64_t width=1;
        for(int i=0;i<21;++i) {
            int d=ALL;
            if(owner[i]>=0)d=1<<color[owner[i]];
            else for(Bits z=negative[i];z;z&=z-1)d&=~(1<<color[bit(z)]);
            if(!d){++bill[EMPTY_DOMAIN];return 0;}
            domain[i]=d;
            width*=pop(d);
        }
        weight*=double(width)/WRITES;
        for(auto& factor:factors) {
            int u=1<<model.r[factor.reader],sum=0,weights[8]{},idx=0;
            Bits used=0;
            for(auto box:factor.boxes)used|=box.yes|box.no;
            int total=1;
            for(Bits z=used;z;z&=z-1)total*=pop(domain[bit(z)]);
            for(auto box:factor.boxes) {
                int ways=1;
                for(Bits z=used;z;z&=z-1) {
                    int i=bit(z);
                    int mask=box.yes>>i&1?u:box.no>>i&1?~u:ALL;
                    ways*=pop(domain[i]&mask);
                }
                ++bill[BOX_TESTS];sum+=ways;
                weights[idx++]=ways;
            }
            if(!sum){++bill[BOX_FAIL];return 0;}
            int ticket=rng.below(sum);
            weight*=double(sum)/total;
            idx=0;
            for(auto box:factor.boxes) {
                if((ticket-=weights[idx++])<0) {
                    for(Bits z=box.yes;z;z&=z-1)domain[bit(z)]&=u;
                    for(Bits z=box.no;z;z&=z-1)domain[bit(z)]&=~u;
                    break;
                }
            }
        }
        int occupied=0;
        for(int b=0;b<21;++b) {
            int d=domain[b];
            model.w[b]=pick(d,rng.below(pop(d)));
            occupied|=1<<model.w[b];
        }
        bill[ASSIGNMENTS]+=21;
        if(occupied!=ALL){++bill[UNUSED_SLOT];return 0;}
        ++bill[PASSED];
        model.refresh();
        return weight;
    }
};


// Integrate over uniform independent future keys and ratings exactly for
// each pair of memory models, conditional on the single final reader.
struct Agreement {
    double table[2][2][16][16][16][2]{};
    Agreement() {
        for(int x=0;x<2;++x)for(int y=0;y<2;++y)
        for(int a=0;a<=15;++a)for(int b=0;b<=15;++b)
        for(int c=max(0,a+b-21);c<=min(a,b);++c) {
            double p[7][7]{};
            p[0][0]=1;
            for(int step=1;step<=10;++step) {
                double next[7][7]{};
                for(int l=0;l<7;++l)for(int r=0;r<7;++r)if(p[l][r]) {
                    double w=p[l][r]/147.;
                    next[l][r]+=w*7*(21-a-b+c);
                    for(int v=0;v<7;++v) {
                        int u=submit(x+1,l,v),z=submit(y+1,r,v);
                        next[u][r]+=w*(a-c);
                        next[l][z]+=w*(b-c);
                        next[u][z]+=w*c;
                    }
                }
                for(int l=0;l<7;++l)for(int r=0;r<7;++r) {
                    p[l][r]=next[l][r];
                    if(step==5 || step==7 || step==9 || step==10) {
                        if(l==r)table[x][y][a][b][c][0]+=next[l][r]*.25;
                        if(l/2==r/2)table[x][y][a][b][c][1]+=next[l][r]*.25;
                    }
                }
            }
        }
    }
};
const Agreement& reference(){static const Agreement ref;return ref;}

enum Opt { REPS, SCORED, CELLS, TERMS, SEEDS, ROUNDS, TRIED, FAILS, VERIFY, STEPS, PROJECTED, SCANS, NOPT };
struct Observation {Bits mask;int mode,size,count;};
struct Decision {
    const Agreement& ref=reference();
    const vector<Question>& tape;
    vector<Observation> profiles[21];
    vector<Question> reader[21];
    unordered_map<Bits,double> cache[21];
    vector<Model> examples;
    int64_t *bill;
    double best=-1,initial=-1;
    Model winner;
    explicit Decision(const vector<Question>& q,vector<Model> p,int64_t *usage)
      :tape(q),examples(move(p)),bill(usage) {
        bill[REPS]=examples.size();
        for(auto& q:tape)reader[q.reader].push_back(q);
        for(int u=0;u<21;++u) {
            map<Bits,int> grouped;
            for(const auto& m:examples)grouped[m.slots[m.r[u]] | (Bits(m.kind==2)<<21)]++;
            for(auto [k,count]:grouped) {
                Bits mask=k&((1<<21)-1);
                profiles[u].push_back({mask,int(k>>21),pop(mask),count});
            }
        }
    }

    double term(int u,int kind,Bits mask) {
        int x=kind==2;
        Bits key=mask|(x<<21);
        auto& bucket=cache[u];
        auto found=bucket.find(key);
        if(found!=bucket.end())return found->second;
        for(const auto& q:reader[u]) {
            ++bill[VERIFY];
            int value=0;
            for(int t=0;t<q.n;++t)if((mask>>q.key[t])&1)
                value=submit(kind,value,q.value[t]);
            if(!q.accepts(value)){bucket[key]=-1;return -1.;}
        }
        int a=pop(mask),coarse=u%7==5;
        double sum=0;
        for(auto z:profiles[u])
            sum+=z.count*ref.table[x][z.mode][a][z.size][pop(mask&z.mask)][coarse];
        ++bill[CELLS];
        bill[TERMS]+=profiles[u].size();
        double value=sum/examples.size();
        bucket[key]=value;
        return value;
    }

    double quality(const Model& m) {
        ++bill[SCORED];
        double sum=0;
        for(int u=0;u<21;++u)sum+=term(u,m.kind,m.slots[m.r[u]]);
        return sum/21;
    }
    // For fixed writers, assign three readers to each memory cell by
    // minimum-cost matching. A negative score denotes an impossible edge.
    double assign(Model& model) {
        ++bill[PROJECTED];
        double cost[21][7];
        for(int u=0;u<21;++u) {
            bool possible=false;
            for(int j=0;j<7;++j) {
                double val=term(u,model.kind,model.slots[j]);
                possible|=val>=0.;
                cost[u][j]=val>=0.?1-val:1000.;
            }
            if(!possible)return -1.;
        }
        double row[22]{},col[22]{};
        int p[22]{},prev[22]{};
        for(int i=1;i<=21;++i) {
            double slack[22];
            fill(slack,slack+22,1e6);
            bool used[22]{};
            p[0]=i;
            int j=0;
            do {
                used[j]=true;
                int u=p[j],target=0;
                double best=1e6;
                for(int k=1;k<=21;++k)if(!used[k]) {
                    ++bill[SCANS];
                    double excess=cost[u-1][(k-1)/3]-row[u]-col[k];
                    if(excess<slack[k]){slack[k]=excess;prev[k]=j;}
                    if(slack[k]<best){best=slack[k];target=k;}
                }
                if(best>100.)return -1.;
                for(int k=0;k<=21;++k) {
                    if(used[k]){row[p[k]]+=best;col[k]-=best;}
                    else slack[k]-=best;
                }
                j=target;
            }while(p[j]);
            do{int h=prev[j];p[j]=p[h];j=h;}while(j);
        }
        ++bill[SCORED];
        double total=0;
        for(int j=1;j<=21;++j) {
            int u=p[j]-1,k=(j-1)/3;
            if(cost[u][k]>100.)return -1.;
            model.r[u]=k;
            total+=1-cost[u][k];
        }
        return total/21;
    }

    void improve(Model a,double value,int max_steps) {
        ++bill[SEEDS];
        for(int step=0;step<max_steps;++step) {
            ++bill[ROUNDS];
            Model next=a;
            double optimal=value;
            auto try_one=[&](Model trial){
                ++bill[TRIED];
                trial.refresh();
                double u=assign(trial);
                if(u<0){++bill[FAILS];return;}
                if(u>optimal+1e-13){optimal=u;next=trial;}
            };
            Model trial=a;trial.kind=3-a.kind;try_one(trial);
            for(int i=0;i<21;++i) {
                if(pop(a.slots[a.w[i]])>1)
                    for(int slot=0;slot<7;++slot)if(slot!=a.w[i]){
                        trial=a;trial.w[i]=slot;try_one(trial);
                    }
                for(int j=0;j<i;++j)if(a.w[i]!=a.w[j]){
                    trial=a;swap(trial.w[i],trial.w[j]);try_one(trial);
                }
            }
            if(optimal<=value+1e-13)break;
            ++bill[STEPS];a=next;value=optimal;
        }
        if(value>best+1e-13){winner=a;best=value;}
    }
    void run(int scale) {
        vector<pair<double,int>> order;
        for(int i=0;i<int(examples.size());++i) {
            auto& m=examples[i];
            double val=quality(m);
            if(val>best){winner=m;best=val;}
            if(m.kind)order.emplace_back(-val,i);
        }
        initial=best;
        stable_sort(order.begin(),order.end());
        if(order.size()>size_t(32*scale))order.resize(32*scale);
        for(auto& item:order)item.first=-assign(examples[item.second]);
        stable_sort(order.begin(),order.end());
        int visits=0;
        for(auto [neg,i]:order) {
            improve(examples[i],-neg,min(16,8*scale));
            if(++visits>=min(16,4*scale))break;
        }
    }
};

struct Weighted {
    vector<pair<double,Model>> states;
    double total=0;
    void add(double w,const Model& m) {
        if(w>0){total+=w;states.emplace_back(total,m);}
    }
    vector<Model> sample(int count,int seed) const {
        vector<Model> out;
        size_t pos=0;
        mt19937_64 rng(seed);
        double start=generate_canonical<double,53>(rng);
        for(int i=0;i<count;++i) {
            double cut=(i+start)*total/count;
            while(pos+1<states.size() && states[pos].first<=cut)++pos;
            out.push_back(states[pos].second);
        }
        return out;
    }
};
} // namespace

extern "C" double prefill_agreement(int x,int y,int a,int b,int c,int floor) {
    if(x<1 || x>2 || y<1 || y>2 || a<0 || b<0 || a>15 || b>15 ||
       c<max(a+b-21,0) || c>min(a,b) || floor<0 || floor>1)return -1;
    return reference().table[x-1][y-1][a][b][c][floor];
}

extern "C" int prefill_prior(int n,const int *rows,int flat,int scale,int optimize,
                             int *bank,int *winner,int64_t *bill,double *stats) {
    if(n<0 || n>30 || scale<1 || scale>10)return -1;
    vector<Question> tape;
    for(int i=0;i<n;++i)tape.emplace_back(rows+9*i);
    fill(bill,bill+NCOUNTS*2+NOPT,0);fill(stats,stats+8,0.);
    Weighted population;
    int used=0;
    if(flat){population.add(2,Model{});Model{}.emit(bank);++used;}
    const int count=32768*scale;
    for(int k=1;k<=2;++k) {
        auto counters=bill+NCOUNTS*(k-1);
        Proposal sampler(k,tape,counters);
        if(!counters[POSSIBLE])continue;
        Random rng(4786190+k);
        Weighted local;
        Model m;m.kind=k;
        double sum=0,squares=0,peak=0;
        for(int i=0;i<count;++i) {
            double w=sampler.draw(rng,m);
            if(w>0) {
                sum+=w;squares+=w*w;
                peak=max(peak,w);
                population.add(w/count,m);
                local.add(w,m);
            }
        }
        if(sum)for(auto& v:local.sample(OUT,5622111+k))v.emit(bank+43*used++);
        stats[3*(k-1)]=sum/count;
        stats[3*(k-1)+1]=squares?sum*sum/squares:0;
        stats[3*(k-1)+2]=sum?peak/sum:0;
    }
    if(population.states.empty())return 0;
    if(optimize && !flat) {
        Decision d(tape,population.sample(min(2048,1024*scale),1941453),bill+2*NCOUNTS);
        d.run(scale);
        d.winner.emit(winner);
        stats[6]=d.initial;stats[7]=d.best;
    }else Model{}.emit(winner);
    return used;
}
