// Reverse upper envelopes for pooled alignment inference.
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <unordered_set>
#include <numeric>
namespace {
using U=std::uint64_t;
using B=unsigned char;
using V=__m128i;
using Ref=std::array<B,8>;
using Counts=std::array<int,10>;
using Word=std::array<B,12>;
enum Work{
    control_ticks,calibration_ticks,count_trials,count_vectors,starts,nodes,spec_tests,
    count_rejects,vector_tests,vector_updates,bound_kills,exact_leaves,walk_steps,
    walk_fits,walk_accepted,duplicates,predictions,projections,probes,forward_ticks,
    restarts,mutations,aux_ticks,observations,accepted,walk_ticks,comparisons,NWORK
};
struct Rng{
    U s;
    unsigned next(){
        s^=s>>12;s^=s<<25;s^=s>>27;
        return (s*0x2545F4914F6CDD1DULL)>>32;
    }
    int pick(int n){return (U(next())*n)>>32;}
    double draw(){return (double(next())+.5)*0x1p-32;}
    template<class T>
    void permute(T &x){for(int i=x.size();i>1;--i)std::swap(x[i-1],x[pick(i)]);}
};
struct Layout{
    B first[45],second[45],match[45][10]{},index[10][10]{};
    Layout(){
        int k=0;
        for(int a=0;a<10;++a)for(int b=a+1;b<10;++b){
            first[k]=a;second[k]=b;
            match[k][a]=match[k][b]=1;
            index[a][b]=index[b][a]=k++;
        }
    }
};
const Layout rules;
struct Input{
    int n;
    Word w[32]{};
    int y[32][12]{};
    U *cost;
    Input(int length,const int *x,const int *ans,U *work):n(length),cost(work){
        for(int i=0;i<n;++i)for(int t=0;t<12;++t){
            w[i][t]=x[12*i+t];y[i][t]=ans[i*12+t];
        }
    }
};
struct Item{
    Ref p{};
    int law=0;
    int sign=1;
    int loss=99999;
    int excess=0;
    U id()const{
        U h=law+3*(sign<0);
        for(int v:p)h=h*45+v;
        return h;
    }
};
struct CountCase{
    Counts c;
    double prior=0;
    int sign;
};
struct Hypotheses{
    std::vector<Item> bank;
    std::unordered_set<U> memo;
    U *work;
    int hard=999999;
    Hypotheses(U *w):work(w){}
    void add(Item z){

        if(!memo.insert(z.id()).second){++work[duplicates];return;}
        hard=std::min(hard,z.loss);
        bank.push_back(z);
        ++work[accepted];
    }
};
struct Catalog{
    int score[10][9]{};
    int low[10]{},high[10]{};
    int polarity;
    bool valid=true;
    std::vector<CountCase> cases;
    U *work;
    Catalog(const Input &d,int sign):polarity(sign),work(d.cost){
        for(int i=0;i<d.n;++i){
            int symbol=d.w[i][0];
            for(int j=0;j<12;++j){
                int y=sign*d.y[i][j];++work[observations];
                if(y< -1||y>std::min(j+1,8)+1)valid=false;
            }
            for(int j=0;j<12&&d.w[i][j]==symbol;++j){
                for(int v=0;v<=8;++v){
                    int error=std::abs(sign*d.y[i][j]-std::min(j+1,v));
                    score[symbol][v]+=error>1?1024:error;
                    ++work[calibration_ticks];
                }
            }
        }
        int a=0,b=0;
        for(int j=0;j<10;++j){
            int k=0,t=8;
            while(k<=8&&score[j][k]>=1024)++k;
            while(t>=0&&score[j][t]>=1024)--t;
            if(k>t)valid=false;
            a+=low[j]=k;b+=high[j]=t;
        }
        if(a>16||b<16)valid=false;
    }
    void create(Counts &z,int i,int left,double prior,int limit){
        if(int(cases.size())>=limit)return;
        ++work[count_trials];
        if(i==10){
            if(!left){
                cases.push_back({z,prior,polarity});
                ++work[count_vectors];
            }
            return;
        }
        int left_min=0,left_max=0;
        for(int j=i+1;j<10;++j){left_min+=low[j];left_max+=high[j];}
        if(left<low[i]+left_min||left>high[i]+left_max)return;
        for(int q=low[i];q<=std::min(left,high[i]);++q)if(score[i][q]<1024){
            z[i]=q;
            create(z,i+1,left-q,prior-std::lgamma(q+1)-.6931471805599453*score[i][q],limit);
        }
    }
    void fill(int limit){
        Counts x;
        if(valid)create(x,0,16,0,limit);
        std::stable_sort(cases.begin(),cases.end(),[](auto &a,auto &b){return a.prior>b.prior;});
    }
};
inline V splat(int n){return _mm_set1_epi8(char(n));}
inline V amin(V u,V v){return _mm_min_epi8(u,v);}
inline V amax(V u,V v){return _mm_max_epi8(u,v);}
inline V minus_u(V u,int v){return _mm_subs_epu8(u,splat(v));}
inline V tadd(V u,V v){return _mm_add_epi8(u,v);}
template<int j> inline V left(V u){return _mm_slli_si128(u,j);}
template<int j> inline V right(V u){return _mm_alignr_epi8(splat(30),u,j);}
inline V clip(V u){
    return _mm_blendv_epi8(u,splat(30),_mm_setr_epi8(0,0,0,0,0,0,0,0,0,0,0,0,0,-1,-1,-1));
}
template<int pen>
inline V tighten(V x){
    x=amin(x,tadd(right<1>(x),splat(pen)));
    x=amin(x,tadd(right<2>(x),splat(2*pen)));
    x=amin(x,tadd(right<4>(x),splat(4*pen)));
    x=amin(x,tadd(right<8>(x),splat(8*pen)));
    x=amin(x,tadd(left<1>(x),splat(1)));
    x=amin(x,tadd(left<2>(x),splat(2)));
    x=amin(x,tadd(left<4>(x),splat(4)));
    x=amin(x,tadd(left<8>(x),splat(8)));
    return clip(x);
}
template<int pen>
inline V advance(V u,V m){
    V x=amax(u,tadd(left<1>(u),m));
    x=amax(x,minus_u(left<1>(x),pen));
    x=amax(x,minus_u(left<2>(x),pen*2));
    x=amax(x,minus_u(left<4>(x),pen*4));
    x=amax(x,minus_u(left<8>(x),pen*8));
    return x;
}
inline V load(const B *z){return _mm_loadu_si128((const V*)z);}
struct Instance{
    V gate[45],remove[10][9],lo,hi,y;
    int id;
    void setup(const Input &data,int h,int sign){
        B floor[16]{},roof[16]{},obs[16]{};
        for(int j=1;j<=12;++j){
            int n=sign*data.y[h][j-1];
            floor[j]=std::max(0,n-1);
            roof[j]=std::min({8,j,n+1});
            // Encode data with an offset to keep the absolute differences unsigned.
            obs[j]=n+1;
        }
        obs[0]=1;
        lo=load(floor);
        hi=clip(load(roof));
        y=load(obs);
        id=h;
        for(int p=0;p<45;++p){
            B q[16]{};
            for(int j=0;j<12;++j)q[j+1]=rules.match[p][data.w[h][j]];
            gate[p]=load(q);
        }
        for(int k=0;k<10;++k)for(int t=1;t<=8;++t){
            int count=0;
            B sub[16]{};
            for(int j=0;j<12;++j){
                if(data.w[h][j]==k)++count;
                sub[j+1]=count>=t;
            }
            remove[k][t]=load(sub);
        }
    }
    V bound(const Counts &c,const Word &w)const{
        int counts[10]{};
        B b[16]{};
        for(int j=0;j<12;++j){
            int k=w[j];
            b[j+1]=b[j]+int(++counts[k]<=c[k]);
        }
        return load(b);
    }
};
inline int misses(V raw,V obs){
    auto eq=_mm_cmpeq_epi8(tadd(raw,splat(1)),obs);
    return __builtin_popcount((~_mm_movemask_epi8(eq))&8190);
}
struct Partial{
    V envelope[32],cap[32];
};
template<int pen>
struct Tree{
    const Input &data;
    Hypotheses &keep;
    U *meter;
    Instance sequence[32];
    int order[32]{},alive=0;
    Partial stack[9];
    int sign;
    U stop,visit_stop;
    bool finished=true,pooled;
    U *histogram=nullptr;
    U supported=0;
    Item best;
    int offset=0;
    Tree(const Input &d,Hypotheses &storage,int polarity,U budget,U checks,bool generic):
        data(d),keep(storage),meter(d.cost),sign(polarity),stop(budget),visit_stop(checks),pooled(generic){
        for(int i=0;i<data.n;++i){
            auto &w=d.w[i];
            if(pooled||!std::all_of(w.begin(),w.end(),[&](B v){return v==w[0];})){
                sequence[alive].setup(data,i,sign);
                order[alive]=alive;
                ++alive;
            }
        }
    }
    bool root(const Counts &counts){
        offset=0;
        for(int i=0;i<data.n;++i){
            auto &w=data.w[i];
            if(!pooled&&std::all_of(w.begin(),w.end(),[&](B v){return v==w[0];})){
                for(int j=0;j<12;++j){
                    int e=std::abs(sign*data.y[i][j]-std::min(counts[w[0]],j+1));
                    if(e>1)return false;
                    offset+=e;
                }
            }
        }
        for(int i=0;i<alive;++i){
            auto &c=sequence[i];
            V max=c.bound(counts,data.w[c.id]);
            stack[8].cap[i]=max;
            auto h=tighten<pen>(clip(amin(c.hi,max)));
            if(_mm_movemask_epi8(_mm_cmpgt_epi8(c.lo,h)))return false;
            stack[8].envelope[i]=h;
        }
        return true;
    }
    bool apply(const Counts &c,int j,const Item &p,int &loss){
        int id=p.p[j];
        int a=rules.first[id],b=rules.second[id];
        Partial &parent=stack[j+1],&child=stack[j];
        loss=offset;
        for(int k=0;k<alive;++k){
            ++meter[vector_tests];
            int i=order[k];
            auto &q=sequence[i];
            V room=_mm_sub_epi8(parent.cap[i],tadd(q.remove[a][c[a]],q.remove[b][c[b]]));
            V top=parent.envelope[i];
            V via=right<1>(_mm_sub_epi8(top,q.gate[id]));
            V z=amin(amin(via,top),amin(room,splat(j)));
            if(_mm_movemask_epi8(z)){
                if(k)std::swap(order[k],order[k-1]);
                return false;
            }
            z=tighten<pen>(clip(z));
            child.envelope[i]=z;
            child.cap[i]=room;
            for(int d=j;d<8;++d)z=advance<pen>(z,q.gate[p.p[d]]);
            meter[vector_updates]+=8-j;
            if(_mm_movemask_epi8(_mm_cmpgt_epi8(q.lo,z))){
                ++meter[bound_kills];
                if(k)std::swap(order[k],order[k-1]);
                return false;
            }
            if(!j)loss+=misses(z,q.y);
        }
        return true;
    }
    void visit(Counts &c,int j,Item &p){
        ++meter[nodes];
        int need=0;
        if(!pooled)for(int v:c)need+=v==j+1;
        for(int id=0;id<45;++id){
            int a=rules.first[id],b=rules.second[id];
            ++meter[spec_tests];
            if(!c[a]||!c[b]||need>int(c[a]==j+1)+int(c[b]==j+1)){
                ++meter[count_rejects];
                continue;
            }
            if(meter[vector_updates]>=stop||meter[spec_tests]>=visit_stop||keep.bank.size()>=120000){
                finished=false;return;
            }
            p.p[j]=id;
            int loss;
            if(!apply(c,j,p,loss))continue;
            if(!j){
                ++supported;
                ++meter[exact_leaves];
                p.loss=loss;
                if(loss<best.loss)best=p;
                if(histogram)++histogram[loss];
                else keep.add(p);
            }else{
                --c[a];--c[b];visit(c,j-1,p);++c[a];++c[b];
                if(!finished)return;
            }
        }
    }
    bool start(Counts c){
        ++meter[starts];
        if(root(c)){
            Item q;
            q.law=pen;
            q.sign=sign;
            visit(c,7,q);
        }
        return finished;
    }
};
// A proposal-rescue chain when the exact search is truncated.
// Every mutation is evaluated against the same pooled transcript.
struct Walk{
    const Input &d;
    const Catalog &cat;
    Hypotheses &h;
    Instance seq[32];
    Rng rng;
    int law;
    bool count_free;
    Walk(const Input &data,const Catalog &c,Hypotheses &store,int kind,bool generic):
        d(data),cat(c),h(store),rng{U(0x1786528+23*data.n+kind)},law(kind),count_free(generic){
        for(int i=0;i<d.n;++i)seq[i].setup(data,i,c.polarity);
    }
    template<int cost>
    void rate(Item &trial){
        ++d.cost[walk_fits];
        d.cost[walk_ticks]+=12*d.n;
        int energy=0,extra=0;
        for(int i=0;i<d.n;++i){
            auto &q=seq[i];
            auto z=_mm_setzero_si128();
            for(int p:trial.p)z=advance<cost>(z,q.gate[p]);
            int miss=misses(z,q.y);
            auto v=tadd(z,splat(1));
            auto diff=_mm_abs_epi8(_mm_sub_epi8(v,q.y));
            diff=_mm_and_si128(diff,_mm_setr_epi8(0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,0,0,0));
            V sum=_mm_sad_epu8(diff,_mm_setzero_si128());
            int dist=_mm_cvtsi128_si32(sum)+_mm_extract_epi16(sum,4);
            energy+=miss+12*(dist-miss);
            extra+=dist-miss;
        }
        trial.loss=energy;
        trial.excess=extra;
    }
    bool change(Ref &p){
        int a=rng.pick(8),b=rng.pick(7);b+=b>=a;
        int op=rng.pick(10);
        if(op<2){
            std::swap(p[a],p[b]);return p[a]!=p[b];
        }
        if(op==2){
            if(a>b)std::swap(a,b);
            while(a<b){std::swap(p[a++],p[b--]);}return true;
        }
        int i=p[a],j=p[b],x=rules.first[i],y=rules.second[i],u=rules.first[j],v=rules.second[j];
        if(rng.pick(2))std::swap(x,y);
        if(count_free && op<8){
            int z=rng.pick(10);
            if(z==x||z==y)return false;
            p[a]=rules.index[z][y];return true;
        }
        if(rng.pick(2))std::swap(u,v);
        if(x==u||u==y||x==v)return false;
        p[a]=rules.index[u][y];p[b]=rules.index[x][v];
        return true;
    }
    Item initial(int start){
        Item z;
        z.law=law;z.sign=cat.polarity;
        if(count_free){
            for(auto &a:z.p)a=rng.pick(45);
        }else{
            Counts c=cat.cases[start%cat.cases.size()].c;
            for(int t=0;t<8;++t){
                int x=std::max_element(c.begin(),c.end())-c.begin();
                int n=c[x];c[x]=0;
                int y=std::max_element(c.begin(),c.end())-c.begin();
                c[x]=n-1;--c[y];z.p[t]=rules.index[x][y];
            }
            rng.permute(z.p);
            for(int t=0;t<48;++t){++d.cost[mutations];change(z.p);}
        }
        return z;
    }
    template<int cost>
    void run(int rounds,int steps){
        for(int a=0;a<rounds;++a){
            ++d.cost[restarts];
            auto p=initial(a);
            rate<cost>(p);
            auto best=p;
            for(int t=0;t<steps;++t){
                ++d.cost[walk_steps];++d.cost[mutations];
                auto z=p;
                if(!change(z.p)||z.p==p.p)continue;
                rate<cost>(z);
                if(!z.excess)h.add(z);
                if(z.loss<best.loss)best=z;
                double r=1.-double(t)/steps;
                double T=0.65+(2.1*d.n+10)*r*r*r;
                if(z.loss<=p.loss||rng.draw()<std::exp((p.loss-z.loss)/T)){
                    ++d.cost[walk_accepted];p=z;
                }
            }
            h.add(best);
        }
    }
};
void control(const Input &d,Hypotheses &h,U *hist){
    for(int key=0;key<10;++key)for(int sign:{1,-1}){
        Item q;
        q.law=2;q.p[0]=key;q.sign=sign;q.loss=0;
        for(int i=0;i<d.n;++i)for(int j=0;j<12;++j){
            int err=std::abs(d.y[i][j]-sign*(d.w[i][j]==key));
            q.loss+=err;q.excess+=std::max(0,err-1);
            ++d.cost[control_ticks];
        }
        if(!q.excess){h.add(q);if(hist)++hist[(key?385:0)+q.loss];}
    }
}
template<int pen>
bool search(const Input &d,const Catalog &catalog,Hypotheses &h,bool pooled,int use,U limit,U *info,U *hist){
    bool buyer=use==1;
    Tree<pen> tree(d,h,catalog.polarity,d.cost[vector_updates]+limit,d.cost[spec_tests]+limit,pooled);
    if(use==2)tree.histogram=hist;
    if(pooled){
        Counts cap;
        std::copy(catalog.high,catalog.high+10,cap.begin());
        tree.start(cap);
    }else{
        for(const auto &c:catalog.cases)if(!tree.start(c.c))break;
    }
    *info=tree.supported;
    if(!tree.finished&&use!=2){
        Walk walker(d,catalog,h,pen,pooled);
        walker.run<pen>(buyer?4:24,buyer?1400:4800);
    }
    return tree.finished;
}
struct Population{
    std::vector<Item> h;
    std::vector<double> w;
    bool exact_hit=false;
    Item peak;
    double peak_mass=0,pre_mass=0;
    int count=0;
    Population(Hypotheses &search,int size){
        std::vector<double> mass;
        auto &v=search.bank;
        for(auto &p:v)if(!p.excess)exact_hit=true;
        if(v.empty())return;
        for(auto &p:v){
            double a=0;
            if(exact_hit==!bool(p.excess)){
                // Matched class prior, conditional signs and uniform ordered positions.
                a=std::ldexp(p.law==2?(p.p[0]?1./18:1.):1./(2.*16815125390625.),-p.loss);
                if(!exact_hit)a=std::exp((search.hard-p.loss)/3.);
                if(a>peak_mass){peak=p;peak_mass=a;}
                ++count;
            }
            mass.push_back(a);pre_mass+=a;
        }
        if(!pre_mass)return;
        peak_mass/=pre_mass;
        if(count<=size){
            for(unsigned i=0;i<v.size();++i)if(mass[i]){
                h.push_back(v[i]);w.push_back(mass[i]/pre_mass);
            }
        }else{
            int last=-1,j=0;
            double c=mass[0];
            for(int k=0;k<size;++k){
                double r=pre_mass*(k+.5)/size;
                while(c<=r&&j+1<int(v.size()))c+=mass[++j];
                if(j!=last){h.push_back(v[j]);w.push_back(0);last=j;}
                w.back()+=1./size;
            }
        }
    }
    int choose(Rng &g)const{
        double x=g.draw();
        for(int i=0;i<int(h.size());++i)if((x-=w[i])<0)return i;
        return int(h.size())-1;
    }
};
// Score the pure single program. This second implementation works for arbitrary word lengths.
void emit(const Item &p,const B *x,int n,int *y){
    if(p.law==2){
        for(int t=0;t<n;++t)y[t]=(x[t]==p.p[0])*p.sign;
        return;
    }
    int u[9]{};
    for(int t=0;t<n;++t){
        int a=0;
        for(int j=1;j<=8;++j){
            int b=u[j];
            u[j]=std::max({u[j-1],u[j]-p.law,a+rules.match[p.p[j-1]][x[t]]});
            a=b;
        }
        y[t]=u[8]*p.sign;
    }
}
// Select one retained candidate by posterior exact agreement on synthetic practice words.
Item pick(const Input &d,const Population &v,double *risk){
    if(v.h.size()<2){risk[0]=risk[1]=1.;return v.peak;}
    constexpr int words=96,width=22;
    B samples[words][width];
    Rng g{4951057};
    for(auto &s:samples)for(int k=0;k<width;++k)
        s[k]=(k&&g.pick(5)==0)?s[k-1]:g.pick(10);
    double mass[words][width][17]{};
    int pred[width];
    for(int a=0;a<int(v.h.size());++a)for(int i=0;i<words;++i){
        ++d.cost[predictions];d.cost[forward_ticks]+=width;
        emit(v.h[a],samples[i],width,pred);
        for(int j=0;j<width;++j)mass[i][j][8+pred[j]]+=v.w[a];
    }
    auto test=[&](Item p){
        ++d.cost[projections];
        int dot=0;p.sign=1;
        for(int i=0;i<d.n;++i){
            d.cost[aux_ticks]+=12;
            emit(p,d.w[i].data(),12,pred);
            for(int j=0;j<12;++j)dot+=pred[j]*d.y[i][j];
        }
        p.sign=dot<0?-1:1;
        double score=0;
        for(int i=0;i<words;++i){
            d.cost[forward_ticks]+=width;
            emit(p,samples[i],width,pred);
            for(int j=0;j<width;++j)score+=mass[i][j][8+pred[j]];
        }
        return score/(double(words)*width);
    };
    auto best=v.peak;
    risk[1]=risk[0]=test(best);
    for(auto p:v.h){
        auto z=test(p);
        if(z>risk[1]+1e-12){best=p;risk[1]=z;}
    }
    return best;
}
Word experiment(const Input &d,const Population &v,double &value,U *hist){
    Rng g{U(17985723+37*d.n)};
    int rows=v.h.size();
    int pred[96][12];
    double weight[49]{};
    for(int j=0;j<=48;++j)weight[j]=1.-std::exp2(-.5*j);
    Word top{};value=-1;
    int tries=rows<2?1:176;
    for(int attempt=0;attempt<tries;++attempt){
        ++d.cost[probes];
        Word w;
        if(attempt>=84){
            w=top;
            int k=1+g.pick(3);
            d.cost[mutations]+=k;
            while(k--)w[g.pick(12)]=g.pick(10);
        }else{
            for(auto &z:w)z=g.pick(10);
            const auto &p=v.h[v.choose(g)];
            if((attempt%3)&&p.law<2){
                int j=g.pick(5);
                for(int id:p.p)w[j++]=g.pick(2)?rules.first[id]:rules.second[id];
            }
        }
        double separation=0;
        for(int i=0;i<rows;++i){
            emit(v.h[i],w.data(),12,pred[i]);
            ++d.cost[predictions];d.cost[forward_ticks]+=12;
            d.cost[comparisons]+=i;
            for(int j=0;j<i;++j){
                int k=0;
                for(int t=0;t<12;++t){
                    int a=std::abs(pred[i][t]-pred[j][t]);
                    if(a>2){k=49;break;}
                    k+=a*a;
                }
                separation+=2*v.w[i]*v.w[j]*(k==49?1.:weight[k]);
            }
        }
        if(separation>value+1e-14){value=separation;top=w;}
    }
    // The forecast check uses the representative sample with fixed integer weights.
    for(int a=0;a<rows;++a){
        emit(v.h[a],top.data(),12,pred[a]);
        ++d.cost[predictions];d.cost[forward_ticks]+=12;
        for(int t=0;t<12;++t)hist[t*17+8+pred[a][t]]+=std::llround(1.e9*v.w[a]);
    }
    return top;
}
void write(int *z,const Item &p){
    z[0]=p.law;z[1]=p.sign;z[2]=p.loss;z[3]=p.excess;
    for(int i=0;i<8;++i)z[4+i]=p.p[i];
}
}
extern "C" int alignsearch(int n,const int *x,const int *y,int use,U limit,int *out,
                           U *work,U *data,double *stats,U *hist){
    Input d(n,x,y,work);
    Hypotheses bank(work);
    control(d,bank,use==2?hist+1540:nullptr);
    data[0]=bank.bank.size();
    bool complete=true;
    for(int i=0;i<2;++i){
        U *info=data+1+i*6;
        Catalog catalog(d,i?-1:1);
        catalog.fill(33);
        info[0]=catalog.cases.size();
        info[1]=catalog.cases.size()==33;
        if(!info[0])continue;
        info[2]=!search<0>(d,catalog,bank,info[1],use,limit,info+4,hist+770*i);
        info[3]=!search<1>(d,catalog,bank,info[1],use,limit,info+5,hist+770*i+385);
        if(info[2]||info[3])complete=false;
    }
    data[13]=complete;
    if(use==2)return 0;
    Population v(bank,use==1?96:256);
    data[14]=v.h.size();data[15]=v.count;data[16]=v.exact_hit;
    stats[0]=v.peak_mass;stats[1]=v.pre_mass;
    if(v.h.empty())return 0;
    write(out,v.peak);
    if(use==1){
        Word w=experiment(d,v,stats[2],hist);
        for(int i=0;i<12;++i)out[12+i]=w[i];
    }else{
        auto p=pick(d,v,stats+2);
        write(out+12,p);
    }
    return 1;
}
