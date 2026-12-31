#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

namespace {
using namespace std;
using U=uint64_t;
using B=uint8_t;
using I=uint32_t;
using R=uint16_t;
constexpr int N=12,K=220,L=165;
int size(int x){return __builtin_popcount(x);}
int low(int x){return __builtin_ctz(x);}
struct Mask{
    U bits[4]{};
    int count() const {return __builtin_popcountll(bits[0])+__builtin_popcountll(bits[1])+__builtin_popcountll(bits[2])+__builtin_popcountll(bits[3]);}
    bool empty() const{return !(bits[0]|bits[1]|bits[2]|bits[3]);}
    bool has(int x) const{return bits[x>>6]>>(x&63)&1;}
    void set(int x){bits[x>>6]|=U(1)<<(x&63);}
    void drop(int x){bits[x>>6]&=~(U(1)<<(x&63));}
    Mask operator&(const Mask &x)const{
        Mask z;
        for(int j=0;j<4;j++) z.bits[j]=bits[j]&x.bits[j];
        return z;
    }
    void retain(const Mask &x){
        for(int j=0;j<4;j++) bits[j]&=x.bits[j];
    }
    void erase(const Mask &x){
        for(int j=0;j<4;j++) bits[j]&=~x.bits[j];
    }
    int list(B *out)const{
        int e=0;
        for(int w=0;w<4;w++) for(U v=bits[w];v;v&=v-1)out[e++]=w*64+__builtin_ctzll(v);
        return e;
    }
};
struct Graph{
    B mode=0;
    array<B,12> t{},age{};
};
struct Triple{
    B v[3]{};
    R members=0;
};
I vote(I a,I b,I c){return (a&b)|((a|b)&c);}
struct Setup {
    Triple wire[K];
    Mask exclude[N]{},together[N][N]{};
    I x[N]{},y[N]{},z[K]{};
    int n=0;
    Setup(int n,const R* masks,const R* values):n(n){
        for(int i=0;i<n;i++) for(int j=0;j<N;j++) {
            x[j]|=I((masks[i]>>j)&1)<<i;
            y[j]|=I((values[i]>>j)&1)<<i;
        }
        int id=0;
        for(int a=0;a<N;a++)for(int b=a+1;b<N;b++)for(int c=b+1;c<N;c++){
            Triple &r=wire[id];r.v[0]=a;r.v[1]=b;r.v[2]=c;
            r.members=(1<<a)|(1<<b)|(1<<c);
            z[id]=vote(x[a],x[b],x[c]);
            for(int k=0;k<12;k++)if(!(r.members>>k&1))exclude[k].set(id);
            for(int i:{a,b,c})for(int j:{a,b,c})together[i][j].set(id);
            id++;
        }
    }
    int error(const Graph &g)const{
        I first[N];
        for(int i=0;i<N;i++)first[i]=g.mode?z[g.t[i]]:x[i];
        int r=0;
        for(int i=0;i<N;i++) {
            auto e=wire[g.t[i]].v;
            int j=g.age[i],a=e[j],b=e[(j+1)%3],c=e[(j+2)%3];
            I value=g.mode<2?first[i]:vote(g.mode==2?first[a]:x[a],first[b],first[c]);
            r+=__builtin_popcount(value^y[i]);
        }
        return r;
    }
};

struct Domain {
    Mask d[N];
    R remaining=4095;
    R constraints[N]{};
};
struct Constraint {
    Mask compatible[K],live,known[N];
    int openings=0;
    U triples=0;
    void init(const Setup& s,int i,int mode){
        Mask links[K]{};
        for(int a=0;a<K;a++){
            I need=s.z[a]^s.y[i];
            for(int b=0;b<K;b++)if(!(need&(s.z[b]^s.y[i])))links[a].set(b);
        }
        if(mode==2){
            for(int a=0;a<K;a++) {
                B list[K];
                int n=links[a].list(list);
                for(int k=0;k<n;k++){
                    int b=list[k];
                    auto third=links[a]&links[b];
                    if(!third.empty()){compatible[a].set(b);triples+=third.count();}
                }
                if(!compatible[a].empty())live.set(a);
            }
        }else{
            for(int j=0;j<N;j++)if(j!=i){
                Mask options;
                I need=s.x[j]^s.y[i];
                for(int b=0;b<K;b++)if(!(need&(s.z[b]^s.y[i])))options.set(b);
                B list[K];int n=options.list(list);
                for(int l=0;l<n;l++){
                    int a=list[l];
                    Mask second=options&links[a];
                    if(!second.empty()){
                        live.set(a);
                        known[j].set(a);
                        triples+=second.count();
                        for(int z=0;z<4;z++)compatible[a].bits[z]|=second.bits[z];
                    }
                }
                if(!known[j].empty())openings|=1<<j;
            }
        }
    }
};
struct Trial {
    const Setup& s;
    int mode;
    Constraint c[N];
    U steps=0,attempts=0,solutions=0,skipped=0,limit=0,cap=0;
    bool complete=true;
    Graph g;
    vector<Graph> pool;
    mt19937 rng;
    Trial(const Setup& q,int mode):s(q),mode(mode),rng(2765+mode+q.n){
        g.mode=mode;
        for(int j=0;j<N;j++) c[j].init(s,j,mode);
    }
    bool push(Domain& node,int k,int t,int age) {
        node.remaining^=1<<k;
        node.d[k]=Mask{};
        node.d[k].set(t);
        for(int v=node.constraints[k];v;v&=v-1){
            int label=low(v);
            int missing=s.wire[g.t[label]].members&node.remaining;
            if(mode==3)missing&=~(1<<s.wire[g.t[label]].v[g.age[label]]);
            for(int bits=missing;bits;bits&=bits-1){
                int i=low(bits);
                node.d[i].retain(c[label].compatible[t]);
                if(node.d[i].empty())return false;
            }
        }
        auto q=s.wire[t].v;
        int a=q[age],b=q[(age+1)%3],d=q[(age+2)%3];
        int bits=(1<<b)|(1<<d)|(mode==2?1<<a:0);
        Mask valid=mode==2?c[k].live:c[k].known[a];
        for(int v=bits&~node.remaining;v;v&=v-1){
            int id=g.t[low(v)];
            if(!valid.has(id))return false;
            valid.retain(c[k].compatible[id]);
        }
        int free=bits&node.remaining;
        for(int v=free;v;v&=v-1){
            int i=low(v);
            node.d[i].retain(valid);
            if(node.d[i].empty())return false;
            node.constraints[i]|=1<<k;
        }
        for(int v=node.remaining;v;v&=v-1) {
            int i=low(v);
            auto &test=c[i];
            bool old_ok=mode==3&&(test.openings>>k&1);
            if(!test.live.has(t)&&!old_ok)node.d[i].retain(s.exclude[k]);
            else {
                for(int r=4095&~node.remaining&~(1<<k);r;r&=r-1) {
                    int j=low(r);
                    int u=g.t[j];
                    if(!test.compatible[t].has(u)&&
                       !(mode==3&&(test.known[k].has(u)||test.known[j].has(t))))
                        node.d[i].erase(s.together[k][j]);
                }
            }
            if(node.d[i].empty())return false;
        }
        return true;
    }
    int choose(const Domain& node) {
        int who=-1;
        double best=1.e100;
        for(int bits=node.remaining;bits;bits&=bits-1) {
            int k=low(bits);
            double r=node.d[k].count()/(1.+.5*size(node.constraints[k]));
            if(!node.constraints[k])r*=1.4+.2*log(1.+c[k].triples);
            if(r<best){best=r;who=k;}
        }
        return who;
    }
    void dfs(const Domain& d) {
        if(!d.remaining){
            solutions++;
            pool.push_back(g);

            if(solutions>=cap)complete=false;
            return;
        }
        steps++;
        int k=choose(d);
        B list[K];
        int n=d.d[k].list(list);
        for(int p=0;p<n;p++){
            int j=p+rng()%(n-p);
            swap(list[p],list[j]);
            int t=list[p];g.t[k]=t;
            auto e=s.wire[t].v;
            int first=mode==3?rng()%3:0;
            for(int h=0;h<(mode==2?1:3);h++){
                int age=(first+h)%3;
                if(mode==3&&!(c[k].openings>>e[age]&1)){skipped++;continue;}
                if(attempts>=limit){complete=false;return;}
                attempts++;
                g.age[k]=age;
                Domain next=d;
                if(push(next,k,t,age)){
                    dfs(next);
                    if(!complete)return;
                }
            }
        }
    }
    void run(U leaves,U budget) {
        limit=budget;cap=leaves;
        Domain d;
        for(int i=0;i<N;i++){
            d.d[i]=s.exclude[i];
            if(c[i].live.empty())return;
            if(mode==3)for(int j=0;j<K;j++)if(!(c[i].openings&s.wire[j].members))d.d[i].drop(j);
        }
        dfs(d);
    }
};
}

// Unordered triples index first-round meanings. Age rotates Lag to put
// the older source first. Preserve two current parents in canonical order.
extern "C" int collect(int n,const R *x,const R *y,int limit,int cap,int divers,B *out,U *stats){
    Setup s(n,x,y);
    for(int m=2;m<=3;m++){
        Trial t(s,m);
        t.run(cap,limit);
        auto w=stats+12*(m-2);
        w[0]=t.complete;w[1]=t.steps;w[2]=t.attempts;w[3]=t.skipped;w[4]=t.pool.size();
        for(int i=0;i<N;i++)w[5]+=t.c[i].triples;
        // Keep a first pass for lower counts and cheap broad enumeration.
        // In incomplete cases sample additional independent variable orders.
        if(!t.complete&&divers){
            vector<Graph> first=std::move(t.pool);
            t.pool.clear();t.solutions=0;
            for(int j=0;j<48;j++) {
                t.complete=true;
                U a=t.attempts;
                t.run(t.solutions+32,a+40000);
                w[6]++;
                if(t.complete) break;
            }
            w[7]=t.pool.size();w[8]=t.attempts;w[9]=t.steps;w[10]=t.skipped;
            // Each restart is a partial traversal. Multiplicity in these
            // proposals is not an estimate of the exact count.
            if(t.pool.size()<128)t.pool.swap(first);
        }
        w[11]=t.pool.size();
        for(auto &g:t.pool){
            if(s.error(g))return 1;
            *out++=g.mode;
            for(int i=0;i<N;i++){
                int old=g.age[i];
                const B *z=s.wire[g.t[i]].v;
                *out++=z[old];
                for(int k=0;k<3;k++)if(k!=old)*out++=z[k];
            }
        }
    }
    return 0;
}

// Half of the 4096 input masks suffice by global complement equivariance.
// Column-major bitsets, least significant bit first within a word.
extern "C" void longer(int n,const B *models,U *out) {
    U input[12][32]{};
    for(int m=0;m<2048;m++)for(int i=0;i<12;i++)input[i][m/64]|=U((m>>i)&1)<<(m%64);
    for(int j=0;j<n;j++){
        int type=*models++;
        for(int k=0;k<32;k++){
            U hist[6][12];
            for(int i=0;i<12;i++)hist[0][i]=input[i][k];
            for(int p=1;p<=5;p++)for(int i=0;i<12;i++) {
                auto v=models+3*i;
                U value=hist[p-1][i];
                if(type && !(type==1 && p>1)){
                    U f=hist[(type==3 && p>=2)?p-2:p-1][v[0]];
                    U b=hist[p-1][v[1]],c=hist[p-1][v[2]];
                    value=(f&b)|((f|b)&c);
                }
                hist[p][i]=value;
            }
            for(int i=0;i<12;i++)for(int p=0;p<3;p++)
                out[(12*p+i)*32+k]=hist[p==0?2:p==1?3:5][i];
        }
        models+=36;out+=3*12*32;
    }
}

// Local relaxation for probe design only. One visible old signal in
// Lag, all other arguments are exchangeable majority signatures. Keep
// the 220 possible meanings, permitting repeated meanings.
extern "C" void local(int n,const R *x,const R *y,int count,R* out,U *masses){
    Setup s(n,x,y);
    mt19937 rng(78404068+n);
    for(int i=0;i<N;i++){
        Mask graph[K]{};
        for(int a=0;a<K;a++)for(int b=0;b<K;b++)
            if(!((s.z[a]^s.y[i])&(s.z[b]^s.y[i])))graph[a].set(b);
        for(int mode=2;mode<=3;mode++){
            vector<int> bounds;
            vector<R> pairs;
            Mask pref[K]{};
            int sum=0;
            for(int a=0;a<(mode==2?K:N);a++){
                if(mode==2)pref[a]=graph[a];
                else if(a!=i)for(int b=0;b<K;b++)
                    if(!((s.x[a]^s.y[i])&(s.z[b]^s.y[i])))pref[a].set(b);
                B list[K]; int end=pref[a].list(list);
                for(int l=0;l<end;l++){
                    int b=list[l];
                    int branches=(pref[a]&graph[b]).count();
                    if(!branches)continue;
                    sum+=branches;bounds.push_back(sum);pairs.push_back(a*K+b);
                }
            }
            *masses++=sum;
            for(int v=0;v<count;v++){
                if(!sum){*out++=0;*out++=0;*out++=0;continue;}
                int u=rng()%sum;
                int idx=upper_bound(bounds.begin(),bounds.end(),u)-bounds.begin();
                int first=pairs[idx]/K,b=pairs[idx]%K;
                int rank=u-(idx?bounds[idx-1]:0);
                B options[K];
                (pref[first]&graph[b]).list(options);
                *out++=first+(mode==3?K:0);
                *out++=b;*out++=options[rank];
            }
        }
    }
}
