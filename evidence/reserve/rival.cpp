// Anonymous assignment inference from full-word admission records only.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <numeric>
#include <map>
#include <sstream>
#include <stdexcept>
#include <unordered_set>
#include <vector>
using namespace std;
namespace {
using Bits=uint64_t;
using Row=array<int,24>;
using Order=array<int,14>;
constexpr int Single=0,Reserve=1,Fill=2,N=24,W=14,D=45;
constexpr const char* tag[]={"single","reserve","fill"};
struct Stream{
    Bits z;
    explicit Stream(Bits seed):z(seed){}
    Bits next(){
        z^=z<<13; z^=z>>7; z^=z<<17;
        return z;
    }
    int ix(int n){return int((__uint128_t(n)*next())>>64);}
    double u(){return (next()>>11)*0x1p-53;}
    template<class T>void permute(T& a,int n){
        for(int i=n;i>1;--i)swap(a[i-1],a[ix(i)]);
    }
};
struct Geometry{
    int a[D],b[D],label[10][10];
    Bits inside[1024]{};
    alignas(64) short lookup[256][8];
    Geometry(){
        int n=0;
        for(int i=0;i<10;i++)for(int j=i+1;j<10;j++,n++){
            a[n]=i; b[n]=j;label[i][j]=label[j][i]=n;
            for(int s=0;s<1024;s++)
                if((s>>i)&(s>>j)&1)inside[s]|=1ULL<<n;
        }
        for(int s=0;s<256;s++)for(int j=0;j<8;j++)lookup[s][j]=(s>>j)&1;
    }
} const geo;
struct Tissue{
    unsigned short group[10]={1,2,4,8,16,32,64,128,256,512};
    unsigned full=0;
    template<bool fill> bool join(int e){
        int a=geo.a[e],b=geo.b[e];
        unsigned l=group[a],r=group[b],u=l|r;
        if(l==r){
            if(!fill||(full&l))return false;
            full|=u;return true;
        }
        if(fill){
            if((l&full)&&(r&full))return false;
            if(full&u)full|=u;
        }
        for(unsigned v=u;v;v&=v-1)group[__builtin_ctz(v)]=u;
        return true;
    }
    Bits within(unsigned skip=0)const{
        Bits m=0;
        for(unsigned v=1023^skip;v;){
            unsigned g=group[__builtin_ctz(v)];
            m|=geo.inside[g];v&=~g;
        }
        return m;
    }
};
struct Program{
    Row e;
    int mode;
    int energy=0,violations=0;
};
struct Word{
    Order x;
    unsigned y;
};
template<int mode> unsigned output(const Row& e,const int* x,int n){
    Tissue t;
    unsigned used=0,z=0;
    for(int j=0;j<n;j++)if(x[j]>=0){
        int p=e[x[j]];
        if constexpr(mode==0){
            unsigned w=1u<<p;
            if(!(w&used))z|=1u<<j;
            used|=w;
        }else if(t.join<mode==2>(p))z|=1u<<j;
    }
    return z;
}
unsigned emitted(const Program& p,const int* x,int n){
    if(p.mode==Single)return output<0>(p.e,x,n);
    if(p.mode==Reserve)return output<1>(p.e,x,n);
    return output<2>(p.e,x,n);
}
struct Meter{
    Bits equalities=0,coloring=0,leaves=0,paths=0,sweeps=0,coordinates=0,
         scored_ranks=0,coordinates_ranks=0,slots=0,relocations=0,mutations=0,accepted=0,
         proposed=0,fit_frames=0,goal_frames=0,menu_frames=0,menu_words=0,problems=0;
    int caps=0;
    double extra=0;
    string report()const{
        ostringstream out;
        out<<"\"equality_nodes\":"<<equalities;
#define LOG(z) out<<",\"" #z "\":"<<z
        LOG(coloring);LOG(leaves);LOG(paths);LOG(sweeps);LOG(coordinates);
        LOG(scored_ranks);LOG(coordinates_ranks);LOG(slots);LOG(relocations);
        LOG(mutations);LOG(accepted);LOG(proposed);LOG(fit_frames);LOG(goal_frames);
        LOG(menu_frames);LOG(menu_words);LOG(problems);LOG(caps);
#undef LOG
        return out.str();
    }
};
struct Input{
    vector<Word> logs;
    int n,flip;
    bool possible[3]={true,true,true};
    int hits[N]{};
    explicit Input(int count,const int*x,const int*y):n(count),flip(y[0]){
        for(int i=0;i<count;i++){
            Word rec;
            unsigned mask=0,seen=0;
            int valid=0;
            for(int j=0;j<W;j++){
                int a=rec.x[j]=x[i*W+j]-1;
                bool bit=y[i*W+j]^flip;
                if(a<0){if(bit)throw invalid_argument("idle");continue;}
                hits[a]++;
                bool duplicate=seen>>a&1;
                if(bit){
                    if(duplicate)possible[Single]=possible[Reserve]=false;
                    seen|=1u<<a;
                    valid++;
                    mask|=1u<<j;
                }else{
                    if(!duplicate&&valid<2)possible[Reserve]=false;
                    if(valid<2||(!duplicate&&valid<3))possible[Fill]=false;
                }
            }
            if(valid>9)possible[Reserve]=false;
            rec.y=mask;logs.push_back(rec);
        }
    }
    int error(const Program& p,Meter& w) const{
        int e=0;
        for(auto& t:logs)e+=__builtin_popcount(t.y^emitted(p,t.x.data(),W));
        w.fit_frames+=n*W;
        return e;
    }
};
struct Clause{int r;unsigned candidates;};
struct Colors{
    Row comp{};
    array<unsigned,N> neq{};
    Colors(){iota(comp.begin(),comp.end(),0);}
    void fuse(int i,int j){
        unsigned adj=neq[i]|neq[j];
        for(int h=0;h<N;h++){
            if(comp[h]==j)comp[h]=i;
            if(adj>>h&1)neq[h]|=1u<<i;
        }
        neq[i]=adj;
    }
};
struct Singles{
    const Input& d;
    Stream& rng;
    Meter& bill;
    Colors initial;
    vector<Clause> clauses;
    int remain;
    explicit Singles(const Input& data,Stream& r,Meter& w,int maxsteps):
        d(data),rng(r),bill(w),remain(maxsteps){
        for(auto& log:d.logs){
            unsigned before=0;
            for(int j=0;j<W;j++){
                int role=log.x[j];
                if(role<0)continue;
                if(log.y>>j&1){
                    for(unsigned z=before;z;z&=z-1){
                        int b=__builtin_ctz(z);
                        initial.neq[b]|=1u<<role;
                        initial.neq[role]|=1u<<b;
                    }
                    before|=1u<<role;
                }else if(!(before>>role&1))clauses.push_back({role,before});
            }
        }
    }
    bool color(const Colors& h,Row& assignment,unsigned active,int used){
        if(--remain<0)return false;
        bill.coloring++;
        if(!active)return true;
        unsigned excluded=0;
        int a=-1,best=-1;
        for(unsigned r=active;r;r&=r-1){
            int j=__builtin_ctz(r);
            unsigned forbid=0;
            for(unsigned z=h.neq[j];z;z&=z-1){
                int q=assignment[h.comp[__builtin_ctz(z)]];
                if(q>=0)forbid|=1u<<q;
            }
            int key=__builtin_popcount(forbid)*1024+__builtin_popcount(h.neq[j]&active)*32+rng.ix(32);
            if(key>best)best=key,a=j,excluded=forbid;
        }
        array<int,10> options{};
        int n=0,free=10-used;
        for(int k=0;k<used;k++)if(!(excluded>>k&1))options[n++]=k;
        rng.permute(options,n);
        if(free){
            options[n]=used;
            if(rng.ix(n+free)<free)swap(options[0],options[n]);
            n++;
        }
        for(int i=0;i<n&&remain>0;i++){
            int k=assignment[a]=options[i];
            if(color(h,assignment,active^(1u<<a),max(used,k+1)))return true;
        }
        assignment[a]=-1;
        return false;
    }
    bool solve(Colors h,Row& out){
        if(--remain<0)return false;
        bill.equalities++;
        int a=-1,best=N+1;
        unsigned viable=0;
        for(auto q:clauses){
            int u=h.comp[q.r];
            unsigned v=0;
            for(unsigned z=q.candidates;z;z&=z-1)v|=1u<<h.comp[__builtin_ctz(z)];
            if(v>>u&1)continue;
            v&=~h.neq[u];
            int n=__builtin_popcount(v);
            if(!n)return false;
            if(n<best)best=n,a=u,viable=v;
        }
        if(a<0){
            Row colors;
            colors.fill(-1);
            unsigned active=0;
            for(int c:h.comp)active|=1u<<c;
            if(!color(h,colors,active,0))return false;
            for(int j=0;j<N;j++)out[j]=colors[h.comp[j]];
            return true;
        }
        Row order;
        int n=0;
        for(unsigned z=viable;z;z&=z-1)order[n++]=__builtin_ctz(z);
        rng.permute(order,n);
        for(int i=0;i<n&&remain>0;i++){
            Colors next=h;
            next.fuse(a,order[i]);
            if(solve(next,out))return true;
        }
        return false;
    }
};

struct Subset{
    int len=0,weight=0,duplicates=0;
    Order entry{};
    template<bool fill> int rank(const Row& e)const{
        Tissue s;
        int r=0;
        for(int j=0;j<len;j++)r+=s.join<fill>(e[entry[j]]);
        return r;
    }
};
struct Objective {
    vector<Subset> rows;
    vector<Subset> deletes[N];
    int origin=0;
    Meter& w;
    Objective(const Input& data,Meter& charges,int mode):w(charges){
        map<vector<int>,int> terms;
        const int cap=mode==Fill?10:9;
        auto inc=[&](vector<int> a,int sign){
            if(a.empty())return;
            sort(a.begin(),a.end());
            terms[a]+=sign;
        };
        for(auto& t:data.logs){
            vector<int> a;
            for(int j=0;j<W;j++){
                int e=t.x[j];
                if(e<0)continue;
                if(t.y>>j&1)a.push_back(e);
                else if(a.size()<size_t(cap)){
                    inc(a,-1);a.push_back(e);inc(a,1);a.pop_back();
                }
            }
            origin+=2*int(a.size());
            inc(a,-2);
        }
        for(auto& [a,c]:terms)if(c){
            Subset s;
            s.weight=c;s.len=int(a.size());
            copy(a.begin(),a.end(),s.entry.begin());
            rows.push_back(s);
            for(int role=0;role<N;role++){
                int n=count(a.begin(),a.end(),role);
                if(n){
                    Subset x;
                    x.weight=c;x.duplicates=n;
                    for(int r:a)if(r!=role)x.entry[x.len++]=r;
                    deletes[role].push_back(x);
                }
            }
        }
        w.problems+=rows.size();
    }
    template<bool fill> int value(const Row& e)const{
        w.scored_ranks+=rows.size();
        int energy=origin;
        for(auto& t:rows)energy+=t.weight*t.rank<fill>(e);
        return energy;
    }
    static inline void add(short* scores,Bits mask,int amount){
        if(!mask)return;
        for(int i=0;mask;mask>>=8,i+=8){
            auto src=geo.lookup[mask&255];
            for(int j=0;j<8;j++)scores[i+j]+=short(amount*src[j]);
        }
    }
    template<bool fill> void candidates(const Row& e,int role,short* scores)const{
        // Negative change in rank relative to full unconstrained gain.
        w.coordinates++;
        w.coordinates_ranks+=deletes[role].size();
        fill_n(scores,48,short(0));
        for(const auto& s:deletes[role]){
            Tissue links;
            for(int j=0;j<s.len;j++)links.join<fill>(e[s.entry[j]]);
            if constexpr(fill){
                add(scores,geo.inside[links.full],-s.weight);
                if(s.duplicates>=2){
                    Bits lost=geo.inside[1023]^geo.inside[1023^links.full];
                    add(scores,lost|links.within(links.full),-s.weight);
                }
            }else add(scores,links.within(),-s.weight);
        }
    }
};
struct Pool{
    const Input& data;
    Meter& bill;
    Stream& rng;
    vector<Program> saved;
    int best=1000000;
    unordered_set<string> seen;
    Pool(const Input& d,Meter& b,Stream& r):data(d),bill(b),rng(r){}
    void add(const Row& e,int mode,int energy){
        if(energy>best+3)return;
        int occupied[10];
        fill_n(occupied,10,-1);int n=0;
        string key(1,char(mode));
        auto include=[&](int x){if(occupied[x]<0)occupied[x]=n++;key.push_back(char(occupied[x]));};
        for(int x:e){
            if(mode==Single)include(x);
            else include(geo.a[x]),include(geo.b[x]);
        }
        if(!seen.insert(key).second)return;
        Program g{e,mode,energy,0};
        g.violations=data.error(g,bill);
        if((g.violations==0)!=(energy==0))throw logic_error("certificate disagreement");
        saved.push_back(g);
        best=min(best,energy);
    }
    void trim(int count){
        stable_sort(saved.begin(),saved.end(),[](auto& a,auto& b){
            return make_pair(a.energy,a.violations)<make_pair(b.energy,b.violations);
        });
        if(saved.size()>size_t(count))saved.resize(count);
    }
};
struct Config{
    int paths=8,passes=48,flips=4;
};
struct Search{
    Objective problem;
    Pool& pool;
    Stream& r;
    Meter& meter;
    int rule;
    Config cfg;
    Search(Pool& p,int m,Config f):
        problem(p.data,p.bill,m),pool(p),r(p.rng),meter(p.bill),rule(m),cfg(f){}
    Row random(){
        array<int,D> all;
        iota(all.begin(),all.end(),0);r.permute(all,D);
        Row v;
        copy_n(all.begin(),N,v.begin());
        return v;
    }
    bool perturb(Row& e){
        int k=r.ix(N),j=(k+1+r.ix(N-1))%N;
        int kind=r.ix(4);
        if(kind==0){
            int u=geo.a[e[k]],v=geo.b[e[k]],w=geo.a[e[j]],z=geo.b[e[j]];
            if(r.ix(2))swap(w,z);
            if(u==z||v==w)return false;
            int s=geo.label[u][z],t=geo.label[v][w];
            if(find(e.begin(),e.end(),s)!=e.end()||find(e.begin(),e.end(),t)!=e.end())return false;
            e[k]=s;e[j]=t;
        }else if(kind==1){
            int u=r.ix(10),v=(u+1+r.ix(9))%10;
            bool changed=false;
            for(auto& p:e){
                int a=geo.a[p],b=geo.b[p];
                if((a==u||a==v)&&(b==u||b==v))continue;
                if(a==u||a==v)a^=u^v;
                else if(b==u||b==v)b^=u^v;
                else continue;
                int next=geo.label[a][b];
                if(r.ix(2)&&find(e.begin(),e.end(),next)==e.end())p=next,changed=true;
            }
            return changed;
        }else swap(e[k],e[j]);
        return true;
    }
    template<bool fill> int sample(int g,Row& e,const array<double,1024>& expval,int& energy){
        alignas(64) short costs[48];
        problem.candidates<fill>(e,g,costs);
        int original=costs[e[g]];
        int best=original;
        for(int j=0;j<N;j++)if(j!=g)costs[e[j]]=10000;
        for(int j=0;j<D;j++)best=min(best,int(costs[j]));
        array<double,D> prob;
        double z=0;
        for(int j=0;j<D;j++){
            int b=costs[j]-best;
            z+=prob[j]=b>=1024?0:expval[b];
        }
        double u=r.u()*z;
        int chosen=e[g];
        for(int j=0;j<D;j++)if((u-=prob[j])<0){chosen=j;break;}
        meter.slots+=D-N+1;
        if(chosen!=e[g])meter.relocations++;
        energy+=costs[chosen]-original;
        return e[g]=chosen;
    }
    template<bool fill>void run(){
        Row order;
        iota(order.begin(),order.end(),0);
        vector<Row> elite;
        vector<array<double,1024>> schedules(cfg.passes);
        for(int i=0;i<cfg.passes;i++){
            double heat=1.45*pow(.048,(i+.5)/cfg.passes);
            for(int j=0;j<1024;j++)schedules[i][j]=exp(-j/heat);
        }
        for(int round=0;round<cfg.paths;round++){
            meter.paths++;
            Row e=random();
            bool restart=!elite.empty()&&(round%3==2);
            if(restart){
                e=elite[r.ix(int(elite.size()))];
                for(int j=0;j<3;j++)perturb(e);
            }
            int value=problem.value<fill>(e);
            int best=value;
            Row top=e;
            pool.add(e,rule,value);
            for(int k=restart?cfg.passes/3:0;k<cfg.passes;k++){
                auto& weights=schedules[k];
                meter.sweeps++;
                r.permute(order,N);
                for(int role:order){
                    sample<fill>(role,e,weights,value);
                    if(value<best){top=e;best=value;}
                    if(value==0)pool.add(e,rule,0);
                }
                for(int j=0;j<cfg.flips;j++){
                    Row candidate=e;
                    if(!perturb(candidate))continue;
                    meter.mutations++;
                    int t=problem.value<fill>(candidate);
                    if(t<=value||r.u()<weights[min(1023,t-value)]){
                        e=candidate;value=t;meter.accepted++;
                        if(t<best){top=e;best=t;}
                    }
                }
                if(k>=cfg.passes/2&&k%3==0)pool.add(e,rule,value);
            }
            if(value!=problem.value<fill>(e))throw logic_error("local rank difference");
            pool.add(e,rule,value);pool.add(top,rule,best);
            if(best==pool.best)elite.push_back(top);
        }
    }
};
struct Solver{
    Input d;
    Stream rng;
    Meter meter;
    Pool pool;
    bool modulo=false,fallback=false;
    Config config;
    Solver(int n,const int*x,const int*y,bool buyer,Config f):d(n,x,y),rng(48199710137ULL+713*n+buyer),
        pool(d,meter,rng),config(f){}
    void build(){
        Row public_rule;
        for(int i=0;i<N;i++)public_rule[i]=i%10;
        if(!d.error({public_rule,Single},meter))pool.add(public_rule,Single,0),modulo=true;
        if(d.possible[Single]){
            Singles search(d,rng,meter,20000);
            Row v;
            for(int i=0;i<128&&search.remain>0;i++){
                if(!search.solve(search.initial,v))break;
                meter.leaves++;
                pool.add(v,Single,0);
            }
            if(search.remain<=0)meter.caps++;
        }
        bool ambiguous=pool.best==0;
        if(!ambiguous||d.n<8){
            if(d.possible[Reserve])Search(pool,Reserve,config).run<false>();
            if(d.possible[Fill])Search(pool,Fill,config).run<true>();
        }
        if(pool.saved.empty()){
            // A capped colouring search can fail before its first witness.
            fallback=true;
            pool.add(public_rule,Single,d.error({public_rule,Single},meter));
        }
        pool.trim(72);
    }
    vector<double> masses(double decay) const{
        vector<double> weights;
        for(auto& p:pool.saved){
            double c=exp(-decay*(p.energy-pool.best));
            if(modulo&&weights.empty())c*=4*pool.saved.size();
            weights.push_back(c);
        }
        double s=accumulate(weights.begin(),weights.end(),0.);
        for(auto& q:weights)q/=s;
        return weights;
    }
    int representative(){
        if(modulo||pool.saved.size()==1)return 0;
        Stream gen(4421735557ULL);
        auto weights=masses(1.8);
        constexpr int M=192;
        vector<array<int,24>> orders(M);
        for(int j=0;j<M;j++){
            Row labels;
            iota(labels.begin(),labels.end(),0);gen.permute(labels,24);
            for(auto& c:orders[j])c=labels[gen.ix(j%2?7:24)];
        }
        double costs[M][24]{};
        vector<array<unsigned,M>> predictions(pool.saved.size());
        for(int i=0;i<int(weights.size());i++){
            auto& g=pool.saved[i];
            meter.goal_frames+=M*24;
            for(int j=0;j<M;j++){
                unsigned z=emitted(g,orders[j].data(),24);
                predictions[i][j]=z;
                for(int t=0;t<24;t++)if(z>>t&1)costs[j][t]+=weights[i];
            }
        }
        double record=1e100;
        int selected=0;
        for(int i=0;i<int(weights.size())&&pool.saved[i].energy==pool.best;i++){
            double loss=0;
            for(int j=0;j<M;j++)for(int t=0;t<24;t++)
                loss+=(predictions[i][j]>>t&1)?1-costs[j][t]:costs[j][t];
            if(loss<record-1.e-10)record=loss,selected=i;
        }
        return selected;
    }
};
void serialize(ostream& out,const Program& g){
    out<<"{\"kind\":\""<<tag[g.mode]<<"\",\"jobs\":[";
    for(int e=0;e<N;e++){
        if(e)out<<',';
        int x=g.e[e];
        out<<'[';
        if(g.mode==Single)out<<x;
        else out<<geo.a[x]<<','<<geo.b[x];
        out<<']';
    }
    out<<"]}";
}
struct Campaign{
    Solver& a;
    vector<double> weights;
    struct Choice{Order word;double score;};
    int seeds=720,neighbors=460;
    array<unsigned,16384> version{};
    array<double,16384> number{};
    unsigned step=0;
    Campaign(Solver& engine):a(engine),weights(engine.masses(0.85)){}
    Order random(){
        Row v;
        iota(v.begin(),v.end(),0);
        a.rng.permute(v,N);
        Order trial;
        int doubled=a.d.possible[Fill]&&a.rng.ix(3)?a.rng.ix(8):0;
        int pos=0;
        for(int j=0;j<W;j++){
            trial[j]=v[pos];
            if(j>=2*doubled||(j%2))pos++;
        }
        return trial;
    }
    Order change(Order v){
        int b=a.rng.ix(W),c=a.rng.ix(W);
        if(a.rng.ix(2))swap(v[b],v[c]);
        else{
            int role=a.rng.ix(N);
            while(!a.d.possible[Fill]&&find(v.begin(),v.end(),role)!=v.end())role=a.rng.ix(N);
            v[b]=role;
        }
        return v;
    }
    double eval(const Order& x,double* probability=nullptr){
        step++;
        a.meter.menu_words++;
        double p[W]{};
        int seen[128],count=0;
        for(int i=0;i<int(weights.size());i++){
            unsigned z=emitted(a.pool.saved[i],x.data(),W);
            if(version[z]!=step){seen[count++]=z;number[z]=0;version[z]=step;}
            number[z]+=weights[i];
            for(int j=0;j<W;j++)if(z>>j&1)p[j]+=weights[i];
        }
        a.meter.menu_frames+=weights.size()*W;
        double entropy=0,spread=0,novel=0;
        for(int i=0;i<count;i++){
            double mass=number[seen[i]];
            entropy-=mass*log(mass);
        }
        unsigned labels=0;
        for(int j=0;j<W;j++){
            if(probability)probability[j]=clamp(a.d.flip?1-p[j]:p[j],0.,1.);
            spread+=p[j]*(1-p[j]);
            if(!(labels>>x[j]&1))
                novel+=(W-j)*.05/(1.+a.d.hits[x[j]]);
            labels|=1u<<x[j];
        }
        return entropy+1.35*spread+.16*novel;
    }
    void propose(ostream& out){
        vector<Choice> bank;
        int product=0;
        if(a.d.n==2){
            Order trial={0,0,10,20,1,11,21,2,12,22,3,13,23,4};
            bank.push_back({trial,eval(trial)});
        }else{
            for(int i=0;i<seeds+neighbors;i++){
                Order trial;
                if(i<seeds)trial=random();
                else trial=change(bank[a.rng.ix(int(bank.size()))].word);
                double value=eval(trial);
                auto k=find_if(bank.begin(),bank.end(),[&](auto& t){return value>t.score;});
                if(k!=bank.end()||bank.size()<20){
                    bank.insert(k,{trial,value});
                    if(bank.size()>20)bank.pop_back();
                }
                product++;
            }
        }
        auto choice=bank[0];
        double p[W];
        eval(choice.word,p);
        out<<"\"word\":[";
        for(int j=0;j<W;j++){if(j)out<<',';out<<choice.word[j]+1;}
        out<<"],\"p\":[";
        for(int j=0;j<W;j++){if(j)out<<',';out<<p[j];}
        out<<"],\"menu_best\":"<<choice.score<<",\"offers\":"<<max(product,1);
    }
};
string call(int n,const int* x,const int* y,bool buyer,Config config){
    Solver r(n,x,y,buyer,config);
    r.build();
    ostringstream out;out<<setprecision(17)<<'{';
    if(buyer)Campaign(r).propose(out);
    else{
        int pick=r.representative();
        out<<"\"chosen\":";serialize(out,r.pool.saved[pick]);
        out<<",\"choice_index\":"<<pick<<",\"paid_errors\":"<<r.pool.saved[pick].violations;
    }
    out<<",\"first\":";serialize(out,r.pool.saved[0]);
    out<<",\"search\":{"<<r.meter.report()<<"},\"invert\":"<<r.d.flip<<",\"prefix\":"<<n
       <<",\"modulo\":"<<int(r.modulo)<<",\"best\":"<<r.pool.best<<",\"fits\":"<<r.pool.seen.size()
       <<",\"retained\":"<<r.pool.saved.size()<<",\"exact\":"
       <<count_if(r.pool.saved.begin(),r.pool.saved.end(),[](auto& p){return p.energy==0;})
       <<",\"fallback\":"<<int(r.fallback)<<",\"paths_limit\":"<<config.paths<<",\"passes_limit\":"<<config.passes<<'}';
    return out.str();
}
} // anonymous
extern "C" int rival(int n,const int* x,const int* y,int buyer,int paths,int passes,int flips,
                     char* text,int length){
    try{
        if(n<2||n>32||paths<1||passes<1||flips<0)return 1;
        for(int j=0;j<n*W;j++)if(x[j]<0||x[j]>24||y[j]<0||y[j]>1)return 2;
        auto s=call(n,x,y,buyer,{paths,passes,flips});
        if(int(s.size())>=length)return 3;
        copy(s.begin(),s.end(),text);text[s.size()]=0;
        return 0;
    }catch(const exception& e){
        snprintf(text,length,"%s",e.what());
        return 4;
    }
}
