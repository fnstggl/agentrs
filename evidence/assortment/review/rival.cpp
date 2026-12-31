// Direct conditioning of iid latent rankers by exact aggregate constraints.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numeric>
#include <random>
#include <unordered_map>
#include <vector>

namespace {
using B=std::uint8_t;
using I=std::uint32_t;
using U=std::uint64_t;
using R=std::array<B,8>;
using Q=std::array<B,3>;
using Six=std::array<int,6>;
using Gen=std::mt19937;
constexpr int W=40320;
struct Table {
    R perms[W];
    B fav[256][W];
    Table(){
        R p={0,1,2,3,4,5,6,7};
        int j=0;
        do {
            perms[j]=p;
            for(int v=1;v<256;v++)
                for(int z:p) if(v&(1<<z)) {fav[v][j]=z;break;}
            j++;
        } while(std::next_permutation(p.begin(),p.end()));
    }
    B pick(int mode,const B* a,int r) const {
        if(!mode) return fav[a[2]][r];
        int c=fav[a[0]][r];
        if(!(a[1]&(1<<c))) c=fav[a[1]][r];
        if(!(a[2]&(1<<c))) c=fav[a[2]][r];
        return c;
    }
    B fresh(int mode,const B* a,int r) const {
        int c=fav[a[mode?0:5]][r];
        if(mode) for(int j=1;j<6;j++) if(!(a[j]&(1<<c))) c=fav[a[j]][r];
        return c;
    }
};
struct Pattern {
    U a=0,b=0;
    bool operator==(const Pattern& p) const {return a==p.a&&b==p.b;}
};
struct Code {
    size_t operator()(const Pattern& v) const {
        return (v.a * 0x255c33c17ULL)^v.b;
    }
};
struct Group {
    std::array<B,32> slots{};
    std::vector<int> members;
};
struct Leaf {
    Six labels{};
    double weight=0;
};
struct Search {
    const Table& tab;
    Gen rng;
    int n,mode;
    std::vector<Group> groups;
    std::vector<Leaf> leaves;
    std::array<int,256> need{},freq{};
    std::vector<int> bins;
    std::vector<U> masks, live;
    int stride=0;
    Six path{};
    std::vector<Six> chain;
    U nodes=0,steps=0,candidates=0,cost=0;
    double mass=0;
    bool exhausted=true;
    U workcap,leafcap;
    Search(const Table& table,int m,int count,const B* x,const B* y,int budget=1):
        tab(table),rng(208370143u+count),n(count),mode(m),
        workcap(8000000ul*budget),leafcap(std::min<U>(30000ul*budget,120000ul)) {
        std::unordered_map<Pattern,int,Code> ids;
        ids.reserve(1024);
        for(int k=0;k<n*8;k++) {
            need[k]=y[k];
            if(need[k]) bins.push_back(k);
        }
        for(int j=0;j<W;j++){
            Pattern code;
            Group sample;
            int i=n-1;
            for(;i>=0;i--) {
                const int v=tab.pick(mode,x+i*3,j);
                ++steps;
                if(!need[i*8+v]) break;
                sample.slots[i]=i*8+v;
                if(i<16) code.a=code.a*8+v;
                else code.b=code.b*8+v;
            }
            if(i>=0) continue;
            auto found=ids.emplace(code,int(groups.size()));
            if(found.second) groups.push_back(std::move(sample));
            groups[found.first->second].members.push_back(j);
            candidates++;
        }
        std::shuffle(groups.begin(),groups.end(),rng);
        stride=(int(groups.size())+63)/64;
        masks.resize(256*stride);
        live.resize(7*stride);
        for(int j=0;j<int(groups.size());j++) {
            U bit=U(1)<<(j&63);
            live[j>>6]|=bit;
            for(int k=0;k<n;k++) {
                int v=groups[j].slots[k];
                masks[v*stride+(j>>6)]|=bit;
                ++freq[v];
            }
        }
        std::stable_sort(bins.begin(),bins.end(),[&](int a,int b){return freq[a]<freq[b];});
        if(stride) find(0,1.);
    }
    void find(int depth,double weight) {
        nodes++;
        if(depth==6) {
            leaves.push_back({path,weight});
            mass+=weight;
            if(leaves.size()>=leafcap) exhausted=false;
            return;
        }
        if(cost>workcap || nodes>350000) {exhausted=false;return;}
        U* cur=live.data()+depth*stride;
        U* next=cur+stride;
        int best=W+1, pivot=-1;
        for(int v:bins) {
            if(!need[v]) continue;
            const U* m=masks.data()+stride*v;
            int k=0;
            for(int j=0;j<stride;j++) {
                ++cost;
                k+=__builtin_popcountll(cur[j]&m[j]);
                if(k>=best) break;
            }
            if(!k) return;
            if(k<best) {best=k;pivot=v;}
        }
        if(pivot<0) return;
        const U* eligible=masks.data()+pivot*stride;
        for(int b=0;b<stride;b++) {
            U bits=cur[b]&eligible[b];
            while(bits) {
                const int j=__builtin_ctzll(bits);
                const int id=64*b+j;
                bits &= bits-1;
                auto &g=groups[id];
                path[depth]=id;
                int rep=1;
                for(int prev=0;prev<depth;prev++) rep+=path[prev]==id;
                std::copy_n(cur,stride,next);
                for(int i=0;i<n;i++) {
                    const int v=g.slots[i];
                    if(!--need[v]) {
                        auto *exclude=masks.data()+v*stride;
                        for(int u=0;u<stride;u++) next[u]&=~exclude[u];
                        cost+=stride;
                    }
                }
                find(depth+1,weight*g.members.size()/rep);
                for(int i=0;i<n;i++) ++need[g.slots[i]];
                if(!exhausted) return;
                // A completion that uses this pivot class has already been visited.
                cur[b]&=~(U(1)<<j);
            }
        }
    }
    std::vector<Six> sample(int count) {
        if(!chain.empty()) return chain;
        std::vector<Six> s;
        if(!leaves.size()) return s;
        size_t pos=0;
        double sum=leaves[0].weight;
        for(int i=0;i<count;i++) {
            double z=(i+std::generate_canonical<double,32>(rng))*mass/count;
            while(z>sum && pos+1<leaves.size()) sum+=leaves[++pos].weight;
            Six row=leaves[pos].labels;
            for(auto &j:row) {
                const auto &pool=groups[j].members;
                j=pool[rng()%pool.size()];
            }
            std::sort(row.begin(),row.end());
            s.push_back(row);
        }
        return s;
    }
    void stats(U* p) const {
        p[0]=steps;p[1]=candidates;p[2]=groups.size();p[3]=nodes;p[4]=cost;
        p[5]=leaves.size();p[6]=exhausted;
    }
};
struct Menu {
    const Table& t;
    Search& s;
    const B* history;
    std::vector<Q> offers;
    std::vector<Six> draws;
    std::vector<I> preds;

    int winner=-1;
    U inspected=0,duplicates=0;
    double max_h=-1;
    Menu(Search& search,const B* h): t(search.tab),s(search),history(h) {
        draws=s.sample(224);
        if(draws.empty()) return;
        for(int x=1;x<=255;x++) {
            if(__builtin_popcount(x)<2) continue;
            B b=x; add({b,b,b});
        }
        if(s.mode) {
            for(int j=0;j<384;j++){
                Q q;
                for(B& x:q) x=s.rng()%255+1;
                if(j%3==1) q[2]|=q[1]|q[0];
                if(j%3==2) q[2]|=q[1];
                add(q);
            }
        }
        preds.resize(draws.size());
        std::vector<double> entropy;
        std::vector<std::vector<I>> signatures;
        for(int j=0;j<int(offers.size());j++) {
            Q q=offers[j];
            for(size_t r=0;r<draws.size();r++){
                I sig=0;
                for(int v:draws[r]) sig+=1u<<(3*t.pick(s.mode,q.data(),v));
                preds[r]=sig;
            }
            signatures.push_back(preds);
            std::sort(preds.begin(),preds.end());
            double h=0;
            for(size_t a=0,b=0;a<preds.size();a=b) {
                while(b<preds.size() && preds[a]==preds[b]) ++b;
                const double p=(b-a)/double(preds.size());
                h-=p*std::log2(p);
            }
            entropy.push_back(h);
            if(h>max_h+1e-12) { max_h=h; winner=j; }
        }
        rank(entropy,signatures);
    }
    U risk_trials=0, risk_pairs=0, shortlisted=0;
    double reduction=0;
    void rank(const std::vector<double> &entropy,const std::vector<std::vector<I>>& signatures) {
        if(max_h<1.e-12) return;
        constexpr int size=224;
        std::vector<U> codes;
        const int count=s.mode?128:255;
        Gen gen(165460017u+s.n);
        std::vector<unsigned> weights;
        for(int j=0;j<count;j++) {
            std::array<B,6> w{};
            if(s.mode) for(auto &v:w) {
                if(j%2==0) {v=gen()%255+1; continue;}
                int k=2+gen()%3;
                while(__builtin_popcount(v)<k) v|=1u<<(gen()%8);
            } else w.fill(j+1);
            int k=__builtin_popcount(w[5]);
            weights.push_back(s.mode?1:840+255*(k==2?10:k==3?5:k==4?4:0));
            for(auto &r:draws) {
                U z=0;
                for(int v:r) {
                    int pos=t.fresh(s.mode,w.data(),v)*6;
                    U bit=U(1)<<pos;
                    while(z&bit) bit*=2;
                    z|=bit;
                }
                codes.push_back(z);
            }
        }
        risk_trials=count*size;
        std::vector<I> dist(size*size);
        U total=0;
        for(int j=0;j<count;j++) {
            const U* a=codes.data()+j*size;
            for(int u=0;u<size;u++) for(int v=0;v<u;v++) {
                unsigned cost=weights[j]*__builtin_popcountll(a[u]^a[v]);
                dist[u*size+v]+=cost;
                total+=cost;
            }
        }
        if(!total) return;
        double best=-1;
        const double gate=max_h-1./std::sqrt(size);
        for(int j=0;j<int(offers.size());j++) if(entropy[j]>=gate) {
            shortlisted++;
            double residual=0;
            std::array<int,size> ids{};
            std::iota(ids.begin(),ids.end(),0);
            const auto &v=signatures[j];
            std::stable_sort(ids.begin(),ids.end(),[&](int a,int b){return v[a]<v[b];});
            for(int a=0,b=0;a<size;a=b) {
                while(b<size && v[ids[a]]==v[ids[b]]) ++b;
                U d=0;
                for(int i=a;i<b;i++) for(int l=a;l<i;l++) {
                    d+=dist[ids[i]*size+ids[l]];
                    risk_pairs++;
                }
                residual+=double(d)/(b-a);
            }
            double gain=1.-residual*size/total;
            if(gain>best+1e-12 || (std::abs(gain-best)<=1e-12 && entropy[j]>entropy[winner])) {
                best=gain;winner=j;
            }
        }
        max_h=entropy[winner];
        reduction=best;
    }
    void add(Q q) {
        inspected++;
        for(int j=0;j<s.n;j++) {
            const B* a=history+3*j;
            if((s.mode && std::equal(q.begin(),q.end(),a)) || (!s.mode && q[2]==a[2])) {
                duplicates++;return;
            }
        }
        offers.push_back(q);
    }
};
}
extern "C" Table* start_rival() {
    try{return new Table();}catch(...){return nullptr;}
}
extern "C" void end_rival(Table* p) {delete p;}
extern "C" int next_rival(const Table* table,int mode,int n,
                          const B* x,const B* y,B* res,U *st,double *h) {
    try {
        Search s(*table,mode,n,x,y);
        s.stats(st);
        if(s.leaves.empty()) return -1;
        Menu m(s,x);
        if(m.winner<0) return -2;
        Q q=m.offers[m.winner];
        std::copy(q.begin(),q.end(),res);
        *h=m.max_h;
        st[240]=m.risk_trials; st[241]=m.risk_pairs; st[242]=m.shortlisted;
        st[243]=std::llround(1.e9*std::max(0.,m.reduction));
        st[7]=m.inspected;st[8]=m.duplicates;st[9]=m.draws.size();st[10]=m.winner;
        st[11]=0;
        for(auto &a:m.draws) {
            I v=0;
            for(auto j:a) v+=1u<<(3*table->pick(mode,q.data(),j));
            st[12+st[11]++]=v;
        }
    } catch(...) {return -3;}
    return 0;
}

namespace {
constexpr int draws=1024;
struct Goals {
    using Word=std::array<B,6>;
    const Table& table;
    int mode,n;
    std::vector<Word> words;
    std::vector<double> weight;
    std::vector<B> outcomes;
    std::vector<bool> seen;
    Goals(const Table& t,int sticky,int cap,bool training):table(t),mode(sticky),n(sticky||training?cap:255),
        words(n),weight(n,1./n),outcomes(),seen(W,false) {
        Gen g(training ? 73009210u : 97134982u);
        for(int i=0;i<n;i++){
            if(!mode && !training) {
                words[i].fill(i+1);
                int k=__builtin_popcount(i+1);
                weight[i]=.5/255+(k==2?1./168:k==3?1./336:k==4?1./420:0.);
            } else for(auto &v:words[i]) {
                if(i%2==0) {v=g()%255+1; continue;}
                v=0;
                int k=2+g()%3;
                while(__builtin_popcount(int(v))<k) v|=1u<<(g()%8);
            }
        }
    }
    const B* forecast(int id){
        B* q=outcomes.data()+size_t(id)*n;
        if(!seen[id]) {
            for(int j=0;j<n;j++) q[j]=table.fresh(mode,words[j].data(),id);
            seen[id]=true;
        }
        return q;
    }
};

struct Match {
    Search& s;
    std::vector<Pattern> code;
    std::unordered_map<Pattern,int,Code> index;
    std::vector<U> legal;
    std::vector<std::pair<int,int>> valid;
    std::array<int,256> residual;
    Six row{},best{};
    int loss=256;
    U tested=0,pairs=0,intersections=0,changes=0,response=0;
    bool solved=false;
    Match(Search& search):s(search),code(s.groups.size()),legal(s.stride) {
        index.reserve(s.groups.size()*2);
        for(int j=0;j<int(s.groups.size());j++) {
            for(int i=0;i<s.n;i++) {
                U a=s.groups[j].slots[i]%8;
                (i<16?code[j].a:code[j].b)|=a<<(4*(i%16));
            }
            index.emplace(code[j],j);
        }
        if(!s.leaves.empty()){
            row=s.leaves.front().labels;
            solved=true;loss=0;
        } else seek();
        if(!solved) row=best;
        // These updates preserve the current vector of predicted counts.
        // They target the iid law conditional on those predicted counts.
        std::vector<Six> out;
        for(int k=-256;k<draws*3;k++) {
            int a=s.rng()%6,b=(a+1+s.rng()%5)%6;
            const auto& u=s.groups[row[a]].slots;
            const auto& v=s.groups[row[b]].slots;
            int p=row[a],q=row[b];
            if(!pair(u,v,p,q)) throw 1;
            changes+=p!=row[a] || q!=row[b];
            row[a]=p; row[b]=q;
            if(k>=0 && k%3==0) {
                Six take=row;
                for(auto &j:take) {
                    auto &ids=s.groups[j].members;
                    j=ids[s.rng()%ids.size()];
                }
                std::sort(take.begin(),take.end());
                out.push_back(take);
            }
        }
        s.chain=std::move(out);
    }
    void log(U *p) const {
        p[14]=1;p[15]=solved;p[16]=loss;p[17]=response;p[18]=tested;
        p[19]=pairs;p[20]=intersections;p[21]=changes;
    }
    bool pair(const std::array<B,32>& u,const std::array<B,32>& v,int& p,int& q) {
        pairs++;
        Pattern sum;
        std::fill(legal.begin(),legal.end(),~U(0));
        for(int i=0;i<s.n;i++) {
            U a= (u[i]%8)+(v[i]%8);
            (i<16?sum.a:sum.b) |= a << (4*(i%16));
            U* x=s.masks.data()+s.stride*u[i];
            U* y=s.masks.data()+s.stride*v[i];
            for(int k=0;k<s.stride;k++) legal[k]&=x[k]|y[k];
            intersections+=s.stride;
        }
        valid.clear();
        U mass=0;
        for(int k=0;k<s.stride;k++){
            for(U z=legal[k];z;z&=z-1) {
                int j=k*64+__builtin_ctzll(z);
                tested++;
                auto found=index.find({sum.a-code[j].a,sum.b-code[j].b});
                if(found!=index.end()) {
                    int l=found->second;
                    valid.emplace_back(j,l);
                    mass+=s.groups[j].members.size()*s.groups[l].members.size();
                }
            }
        }
        if(!mass) return false;
        U draw=std::uniform_int_distribution<U>(1,mass)(s.rng);
        for(auto [j,l]:valid) {
            U m=s.groups[j].members.size()*s.groups[l].members.size();
            if(draw<=m) {p=j;q=l;return true;}
            draw-=m;
        }
        throw 2;
    }
    void alter(int id,int amount){
        auto &g=s.groups[id];
        for(int i=0;i<s.n;i++) residual[g.slots[i]]+=amount;
    }
    bool repair() {
        int err=0;
        for(auto a:s.bins) err+=std::max(0,residual[a]);
        if(err<loss) {loss=err;best=row;}
        if(!err) return true;
        for(int a=0;a<5;a++) for(int b=a+1;b<6;b++){
            alter(row[a],1);alter(row[b],1);
            std::array<B,32> u{},v{};
            bool ok=true;
            for(auto j:s.bins) {
                if(residual[j]<0) {ok=false;break;}
                int k=j/8;
                if(residual[j]>0) {
                    if(!u[k]) u[k]=B(j+1);
                    else v[k]=j;
                    if(residual[j]==2) v[k]=j;
                }
            }
            alter(row[a],-1);alter(row[b],-1);
            if(!ok) continue;
            for(int i=0;i<s.n;i++) --u[i];
            int p,q;
            if(pair(u,v,p,q)) {row[a]=p;row[b]=q;loss=0;return true;}
        }
        return false;
    }
    void seek(){
        auto pick=[&]{return int(s.rng()%s.groups.size());};
        for(int round=0;round<16;round++) {
            residual=s.need;
            for(auto &v:row){v=pick();alter(v,-1);}
            for(int j=0;j<24;j++){
                int slot=j%6;
                alter(row[slot],1);
                int top=-1,selected=-1;
                int start=pick();
                for(int k=0;k<int(s.groups.size());k++){
                    int id=start+k;
                    if(id>=int(s.groups.size())) id-=s.groups.size();
                    auto &g=s.groups[id];
                    int value=0;
                    for(int i=0;i<s.n;i++) value+=residual[g.slots[i]]>0;
                    response++;
                    if(value>top) {top=value;selected=id;}
                }
                row[slot]=selected;alter(selected,-1);
                if(j>=4 && repair()) {solved=true;return;}
                if(response>=6000000) return;
            }
        }
    }
};

struct Project {
    Search& s;
    Goals g;
    std::vector<Six> samples;
    using Reward=std::array<std::array<double,7>,8>;
    using Counts=std::vector<std::array<int,8>>;
    std::vector<Reward> reward;
    Six medoid{},edited{};
    double best=0,before=0;
    U projected=0,edits=0,alternatives=0,starts=0;
    bool direct=false;
    Project(Search& q):s(q),g(q.tab,q.mode,1024,false),samples(q.sample(draws)),reward(g.n){
        if(samples.empty()) return;
        g.outcomes.resize(size_t(W)*g.n);
        std::sort(samples.begin(),samples.end());
        Counts cnt(g.n);
        // If the law is memoryless and observations are all unanimous,
        // retain the shared single-ranker prior in addition to iid rankings.
        direct=!q.mode;
        for(int v:q.bins) if(q.need[v]!=6) direct=false;
        if(direct) {
            const auto &v=s.groups[s.leaves.front().labels[0]].members;
            for(int j:v) {
                const auto* a=g.forecast(j);
                for(int k=0;k<g.n;k++) {
                    for(int h=0;h<6;h++) reward[k][a[k]][h]+=1.;
                }
            }
            double single=1./(1.+std::pow(double(v.size())/W,5));
            for(auto &goal:reward) for(auto &item:goal) for(double &val:item)
                val *= single*draws/v.size();
            if(v.size()==1) {medoid.fill(v.front());edited=medoid;best=before=6.;return;}
        }
        double factor=direct? 1.-1./(1.+std::pow(double(q.candidates)/W,5)) : 1.;
        for(auto &row:samples) {
            std::fill(cnt.begin(),cnt.end(),std::array<int,8>{});
            for(int j:row) {
                const auto *f=g.forecast(j);
                for(int k=0;k<g.n;k++) reward[k][f[k]][cnt[k][f[k]]++]+=factor;
            }
        }
        for(int k=0;k<g.n;k++) for(auto &item:reward[k])
            for(double &val:item) val*=g.weight[k]/draws;
        samples.erase(std::unique(samples.begin(),samples.end()),samples.end());
        if(direct) {
            for(int i:s.groups[s.leaves.front().labels[0]].members) {
                Six r{};r.fill(i);samples.push_back(r);
            }
        }
        std::vector<std::pair<double,int>> scores;
        for(int i=0;i<int(samples.size());i++) {
            double q=value(samples[i],cnt);
            scores.emplace_back(q,i);
            if(q>before+1e-12){before=q;medoid=samples[i];}
        }
        std::sort(scores.rbegin(),scores.rend());
        best=before;edited=medoid;
        if(best>6.-1e-10) return;
        // Static has an inexpensive exact best-response dynamic program.
        // For Sticky use an exhaustive rank scan followed by local alternatives.
        if(g.mode) {
            for(int j=0;j<W;j++) g.forecast(j);
        }
        for(int init=0;init<(g.mode?1:5);init++) {
            auto row=init==0 ? medoid : samples[s.rng()%samples.size()];
            ++starts;
            value(row,cnt);
            for(int pass=0;pass<(g.mode?2:8);pass++) {
                int changed=0;
                for(int slot=0;slot<6;slot++) {
                    int i=(slot+init)%6;
                    const auto* old=g.forecast(row[i]);
                    for(int k=0;k<g.n;k++) cnt[k][old[k]]--;
                    int z=g.mode?scan(row[i],cnt,pass):dp(row[i],cnt);
                    changed+=z!=row[i]; edits+=z!=row[i];
                    row[i]=z;
                    const auto* now=g.forecast(row[i]);
                    for(int k=0;k<g.n;k++) cnt[k][now[k]]++;
                }
                if(!changed) break;
            }
            std::sort(row.begin(),row.end());
            double q=value(row,cnt);
            if(q>best+1e-12){best=q;edited=row;}
        }
    }
    double value(const Six &row,Counts &cnt) {
        std::fill(cnt.begin(),cnt.end(),std::array<int,8>{});
        double score=0;
        for(int j:row){
            const auto *f=g.forecast(j);
            for(int k=0;k<g.n;k++) score+=reward[k][f[k]][cnt[k][f[k]]++];
        }
        projected++;
        return score;
    }
    int scan(int keep,const Counts &cnt,int pass){
        // All rank candidates in pass one. Restrict a cleanup sweep to
        // rankings individually compatible with positive paid bins.
        std::vector<std::array<float,8>> a(g.n);
        for(int k=0;k<g.n;k++) for(int i=0;i<8;i++) a[k][i]=reward[k][i][cnt[k][i]];
        auto score=[&](int id){
            const auto *f=g.forecast(id);
            double q=0;
            for(int j=0;j<g.n;j++) q+=a[j][f[j]];
            ++alternatives;
            return q;
        };
        double top=score(keep);
        int out=keep;
        auto try_rank=[&](int j){
            double t=score(j);
            if(t>top+1e-10) {top=t;out=j;}
        };
        if(!pass) {for(int j=0;j<W;j++) try_rank(j);}
        else {for(auto &group:s.groups) for(int j:group.members) try_rank(j);}
        return out;
    }
    int dp(int keep,const Counts &cnt) {
        double w[256][8]{},val[256]{};
        int arg[256]{};
        for(int mask=1;mask<256;mask++) for(int i=0;i<8;i++)
            if(mask&(1<<i)) w[mask][i]=reward[mask-1][i][cnt[mask-1][i]];
        for(int bit=1;bit<256;bit*=2) for(int mask=1;mask<256;mask++) if(mask&bit)
            for(int i=0;i<8;i++) w[mask][i]+=w[mask^bit][i];
        for(int mask=1;mask<256;mask++) {
            val[mask]=-1;
            for(int i=0;i<8;i++) if(mask&(1<<i)) {
                double t=w[mask][i]+val[mask^(1<<i)];
                alternatives++;
                if(t>val[mask]+1e-12) {arg[mask]=i;val[mask]=t;}
            }
        }
        auto* f=g.forecast(keep);
        double old=0;
        for(int k=0;k<g.n;k++) old+=reward[k][f[k]][cnt[k][f[k]]];
        if(old+1e-12>=val[255]) return keep;
        int id=0;
        for(int mask=255,k=8;mask;k--) {
            int b=1<<arg[mask];
            id=id*k+__builtin_popcount(mask&(b-1));
            mask^=b;
        }
        return id;
    }
};
}

extern "C" int fit_rival(const Table* table,int mode,int n,const B* x,const B* y,
                         B* result,U* log,double* score) {
    try {
        Search search(*table,mode,n,x,y,40);
        search.stats(log);
        if(!search.exhausted) {
            Match extra(search);
            extra.log(log);
        }
        if(search.leaves.empty() && search.chain.empty()) return -1;
        Project proj(search);
        int k=0;
        for(auto word:{proj.medoid,proj.edited}) for(int i:word) for(auto v:table->perms[i]) result[k++]=v;
        log[7]=proj.projected;log[8]=proj.g.n;
        log[9]=proj.edits;log[10]=proj.alternatives;log[11]=proj.starts;
        log[12]=std::count(proj.g.seen.begin(),proj.g.seen.end(),true);
        log[13]=draws;
        score[0]=proj.before/6.;score[1]=proj.best/6.;score[2]=search.mass;
    } catch(...) {return -3;}
    return 0;
}
