// Interval-free search directly on permutations of the thirty assertions.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>
using U=std::uint64_t;
using W=std::uint32_t;
using Byte=unsigned char;
using Perm=std::array<Byte,30>;
using Word=std::array<Byte,24>;
namespace {
constexpr U ONES=0x010101010101ULL;
struct Random{
    U state;
    W next(){
        state^=state>>12;state^=state<<25;state^=state>>27;
        return (state*0x2545F4914F6CDD1DULL)>>32;
    }
    int pick(int n){return int((U(next())*n)>>32);}
    double real(){return (next()+.5)*0x1p-32;}
    template<class T> void shuffle(T &z){
        for(int i=int(z.size());i>1;--i)std::swap(z[i-1],z[pick(i)]);
    }
};
int src(int k){return k/5;}
int dst(int k){return k%5+(k%5>=k/5);}
int edge(int a,int b){return a*5+b-(b>a);}
int opposite(int k){return edge(dst(k),src(k));}
struct Arc{
    int from,other;
    U me,him;
    explicit Arc(int k=0):from(src(k)),other(dst(k)*8),
       me(U(1)<<(src(k)*8)),him(U(1)<<dst(k)){}
};
template<bool promote>
inline W insert(U &q,Arc z){
    U row=(q>>z.other)&63;
    W conflict=(row>>z.from)&1;
    U mask=U(0)-conflict;
    U before=((q>>z.from)&ONES)|z.me;
    if(promote){
        q&=~(mask&(ONES<<z.from));
        before&=~mask|z.me;
    }else before&=~mask;
    q|=before*(row|z.him);
    return conflict;
}
using Signals=std::array<W,32>;
struct Graph{
    Perm dict;
    int mode=0,loss=9999;
    Signals signals{};
    U hash=0;
};
enum Work{tested,words,keys,starts,inverse_starts,alignments,crossed,exchanges,ordinary,
          reversed,three,neighbors,hits,clusters,repeated,stored,dropped,trial,sim,synthetic,
          transitions,candidates,projections,NWORK};
struct Group{
    Perm p;
    int first[9],second[9];
};
struct Geometry{
    std::array<Perm,720> symmetry;
    std::vector<Group> blocks;
    int pair[15][2]{};
    Geometry(){
        std::array<int,6> a{0,1,2,3,4,5};
        int z=0;
        do{
            for(int i=0;i<30;++i)symmetry[z][i]=edge(a[src(i)],a[dst(i)]);
            ++z;
        }while(std::next_permutation(a.begin(),a.end()));
        int k=0;
        for(int i=0;i<6;++i)for(int j=i+1;j<6;++j){
            pair[k][0]=edge(i,j);pair[k][1]=edge(j,i);++k;
            Group g{};
            int n=0;
            std::swap(a[i],a[j]);
            for(int d=0;d<30;++d){
                int f=edge(a[src(d)],a[dst(d)]);
                g.p[d]=f;
                if(d<f){g.first[n]=d;g.second[n++]=f;}
            }
            std::swap(a[i],a[j]);
            blocks.push_back(g);
        }
    }
};
Perm inverse(const Perm &p){
    Perm q;
    for(int j=0;j<30;++j)q[p[j]]=j;
    return q;
}
struct Ledger{
    int n;
    Word x[32]{};
    Signals y{};
    int freq[30]{},exposure[30]{};
    double link[30][30]{};
    double protect=0;
    U *cost;
    Ledger(int h,const int *a,const int *b,int sign,U *usage):n(h),cost(usage){
        // Protect's committed orientation remains fixed. Opposite commands
        // occurring in any one word have opposite noiseless responses.
        for(int j=0;j<n;++j){
            Deduced(j,a+24*j,b+24*j,sign);
        }
    }
    void Deduced(int j,const int *a,const int *b,int sign){
        int seen[30]{};
        for(int i=0;i<24;++i){
            int k=a[i],v=b[i]^sign;
            x[j][i]=k;
            y[j]|=W(v)<<i;
            seen[k]+=v?1:-1;
            if(j>=2){
                ++freq[k];
                exposure[k]+=i;
                if(i&&k==a[i-1]){
                    int last=b[i-1]^sign;
                    // Soft heuristic for search allocation only.
                    protect+=last?(v?1.9:-1.5):(v?.34:-.08);
                }
            }
        }
        for(int u=0;u<30;++u)if(seen[u])for(int v=0;v<30;++v)if(u!=v&&seen[v]){
            bool diff=(seen[u]>0)!=(seen[v]>0);
            link[u][v]+=diff?.49:-1.0;
        }
    }
    template<bool promote>
    void rate(Graph &g)const{
        Arc profile[30];
        for(int i=0;i<30;++i)profile[i]=Arc(g.dict[i]);
        int loss=0;
        U key=0;
        for(int h=0;h<n;h+=4){
            U a=0,b=0,c=0,d=0;
            W u=0,v=0,w=0,z=0;
            for(int t=0;t<24;++t){
                u|=insert<promote>(a,profile[x[h][t]])<<t;
                v|=insert<promote>(b,profile[x[h+1][t]])<<t;
                w|=insert<promote>(c,profile[x[h+2][t]])<<t;
                z|=insert<promote>(d,profile[x[h+3][t]])<<t;
            }
            g.signals[h]=u;g.signals[h+1]=v;g.signals[h+2]=w;g.signals[h+3]=z;
            loss+=__builtin_popcount(u^y[h])+__builtin_popcount(v^y[h+1])
                +__builtin_popcount(w^y[h+2])+__builtin_popcount(z^y[h+3]);
            key=(key^((U(u)<<24)+v)) * 0xe17bcba37f221b1bULL;
            key=(key^((U(w)<<24)+z)) * 0xe17bcba37f221b1bULL;
        }
        g.hash=key;g.loss=loss;
        ++cost[tested];cost[words]+=(n+3)&~3;cost[keys]+=24*((n+3)&~3);
    }
    int distance(const Graph &s,const Graph &t)const{
        int d=0;
        for(int j=0;j<n;++j)d+=__builtin_popcount(s.signals[j]^t.signals[j]);
        return d;
    }
};
bool less_loss(const Graph &a,const Graph &b){return a.loss<b.loss;}
// Full-word conditional moments under independent, uniform command maps.
int which(int u,int v){
    int a=src(u),b=dst(u),c=src(v),d=dst(v);
    if(a==d&&b==c)return 0;
    if(a==c)return 1;
    if(b==d)return 2;
    if(a==d)return 3;
    if(b==c)return 4;
    return 5;
}
struct Relations{
    short kind[30][30]{};
    int value[30][30][6]{};
    std::vector<Perm> pool;
    const Ledger &e;
    Random &rng;
    int mode;
    Relations(const Ledger &r,int m,Random &g):e(r),rng(g),mode(m){
        for(int i=0;i<30;++i)for(int j=0;j<30;++j)kind[i][j]=which(i,j);
    }
    void init(int size){
        static const int flip[]={0,1,2,4,3,5};
        double scores[30][30][6]{};
        double weights[25];
        for(int t=0;t<=24;++t)weights[t]=std::exp(-1.12*t);
        Perm p;
        std::iota(p.begin(),p.end(),0);
        for(int j=2;j<e.n;++j){
            double local[30][30][6]{};
            int keys[24],nk=0;
            std::array<int,30> map;
            map.fill(-1);
            Word shape;
            for(int i=0;i<24;++i){
                int k=e.x[j][i];
                if(map[k]<0){map[k]=nk;keys[nk++]=k;}
                shape[i]=map[k];
            }
            double mass=0,sq=0;
            for(int draw=0;draw<size;++draw){
                rng.shuffle(p);
                U ord=0;
                W prediction=0;
                for(int t=0;t<24;++t){
                    Arc z(p[shape[t]]);
                    prediction|=(mode==3?insert<true>(ord,z):insert<false>(ord,z))<<t;
                }
                int loss=__builtin_popcount(prediction^e.y[j]);
                double w=weights[loss];
                mass+=w;sq+=w*w;
                for(int a=0;a<nk;++a){
                    const short *row=kind[p[a]];
                    for(int b=0;b<a;++b)
                        local[a][b][row[p[b]]]+=w;
                }
            }
            e.cost[sim]+=size;
            e.cost[transitions]+=U(24)*size;
            e.cost[candidates]+=U(size)*nk*(nk-1)/2;
            double mix=mass*mass/(mass*mass+40*sq);
            for(int a=0;a<nk;++a)for(int b=0;b<a;++b){
                double *q=local[a][b];
                if(mode==2){
                    q[1]=q[2]=(q[1]+q[2])*.5;
                    q[3]=q[4]=(q[3]+q[4])*.5;
                }
                for(int k=0;k<6;++k){
                    double factor=(1-mix)+mix*q[k]/mass*29/(k==0?1:k==5?12:4);
                    double score=std::log(factor);
                    scores[keys[a]][keys[b]][k]+=score;
                    scores[keys[b]][keys[a]][flip[k]]+=score;
                }
            }
        }
        for(int i=0;i<30;++i)for(int j=0;j<30;++j)for(int k=0;k<6;++k)
            value[i][j][k]=int(std::lround(100*scores[i][j][k]));
    }
    int score(const Perm &p)const{
        int s=0;
        for(int i=0;i<30;++i)for(int j=0;j<i;++j)
            s+=value[i][j][kind[p[i]][p[j]]];
        return s;
    }
    int change(const Perm &p,int i,int j)const{
        int x=p[i],y=p[j];
        int diff=value[i][j][kind[y][x]]-value[i][j][kind[x][y]];
        for(int k=0;k<30;++k)if(k!=i&&k!=j){
            int a=kind[x][p[k]],b=kind[y][p[k]];
            diff+=value[i][k][b]-value[i][k][a]+value[j][k][a]-value[j][k][b];
        }
        return diff;
    }
    void match(int rounds){
        std::vector<std::pair<int,Perm>> solutions;
        for(int i=0;i<rounds;++i){
            Perm p;
            std::iota(p.begin(),p.end(),0);
            rng.shuffle(p);
            int g=score(p);
            Perm record=p;
            int best=g;
            int delay[30]{};
            for(int t=0;t<38;++t){
                int val=-100000000,k=0,m=0;
                for(int a=0;a<30;++a)for(int b=0;b<a;++b){
                    int q=change(p,a,b);
                    if((t>=delay[a]&&t>=delay[b])||g+q>best)
                        if(q>val){val=q;k=a;m=b;}
                }
                std::swap(p[k],p[m]);g+=val;
                delay[k]=delay[m]=t+3+rng.pick(6);
                if(g>best){record=p;best=g;}
            }
            solutions.push_back({best,record});
            e.cost[projections]+=38*435;
        }
        std::stable_sort(solutions.begin(),solutions.end(),[](auto &a,auto &b){return a.first>b.first;});
        for(auto &q:solutions)pool.push_back(q.second);
    }
};

struct Evolution{
    const Geometry &geo;
    const Ledger &e;
    int mode,size;
    Random &rng;
    U *bill;
    std::vector<Graph> parents;
    int best=9999,rounds=0;
    Evolution(const Geometry &g,const Ledger &l,int m,int h,Random &r):
        geo(g),e(l),mode(m),size(h),rng(r),bill(l.cost){}
    void rate(Graph &p){
        p.mode=mode;
        if(mode==2)e.rate<false>(p);else e.rate<true>(p);
    }
    Graph seed(bool link){
        ++bill[starts];
        Graph r;
        std::iota(r.dict.begin(),r.dict.end(),0);
        rng.shuffle(r.dict);
        if(link&&mode==2){
            ++bill[inverse_starts];
            Perm order=r.dict;
            for(int t=0;t<30;t+=2){
                int a=order[t],win=t+1;
                double high=-1.e9;
                for(int j=t+1;j<30;++j){
                    double score=e.link[a][order[j]]+rng.real()*2;
                    if(score>high){high=score;win=j;}
                }
                std::swap(order[win],order[t+1]);
                int q=rng.pick(2);
                r.dict[a]=geo.pair[t/2][q];r.dict[order[t+1]]=geo.pair[t/2][1-q];
            }
        }
        rate(r);
        return r;
    }
    Perm align(const Perm &p,const Perm &b){
        int back[2][6][6]{},agree[2][30][30]{};
        for(int flip=0;flip<=(mode==2);++flip)for(int j=0;j<30;++j){
            int k=flip?opposite(b[j]):b[j];
            ++back[flip][src(k)][src(p[j])];
            ++back[flip][dst(k)][dst(p[j])];
            agree[flip][k][p[j]]=1;
        }
        int best=-1;
        Perm q{};
        for(auto &s:geo.symmetry)for(int flip=0;flip<=(mode==2);++flip){
            ++bill[alignments];
            int v=0;
            for(int j=0;j<6;++j)v+=back[flip][j][src(s[j*5])];
            for(int j=0;j<30;++j)v+=3*agree[flip][j][s[j]];
            if(v>best){
                best=v;
                for(int j=0;j<30;++j)q[j]=s[flip?opposite(b[j]):b[j]];
            }
        }
        return q;
    }
    void mate(Graph &r,const Graph &other){
        ++bill[crossed];
        Perm b=align(r.dict,other.dict);
        auto inv=inverse(r.dict);
        Perm order;
        std::iota(order.begin(),order.end(),0);
        rng.shuffle(order);
        int p=5+rng.pick(18);
        for(int k=0;k<p;++k){
            int j=order[k],dest=b[j],from=r.dict[j];
            std::swap(r.dict[j],r.dict[inv[dest]]);
            std::swap(inv[from],inv[dest]);
        }
    }
    void block(Graph &q,int g,int pattern){
        ++bill[exchanges];
        auto &group=geo.blocks[g];
        auto inv=inverse(q.dict);
        for(int j=0;j<9;++j)if(pattern&(1<<j)){
            int x=inv[group.first[j]],y=inv[group.second[j]];
            std::swap(q.dict[x],q.dict[y]);
        }
    }
    void move(Graph &p){
        int k=rng.pick(10),a=rng.pick(30),b=(a+1+rng.pick(29))%30;
        if(k<2)block(p,rng.pick(15),1+rng.pick(255));
        else if(k==2){
            std::swap(p.dict[a],p.dict[b]);
            std::swap(p.dict[b],p.dict[rng.pick(30)]);
            ++bill[three];
        }else if(k==3){
            auto inv=inverse(p.dict);
            int c=inv[opposite(p.dict[a])],d=inv[opposite(p.dict[b])];
            std::swap(p.dict[a],p.dict[b]);
            if(c!=b)std::swap(p.dict[c],p.dict[d]);
            ++bill[reversed];
        }else{
            std::swap(p.dict[a],p.dict[b]);
            ++bill[ordinary];
        }
    }
    void admit(const Graph &g){
        for(auto &p:parents)if(p.hash==g.hash&&p.signals==g.signals){
            ++bill[repeated];return;
        }
        if(int(parents.size())>=size&&g.loss>=parents.back().loss){++bill[dropped];return;}
        int radius=std::max(4,e.n/2);
        for(int j=int(parents.size())-1;j>=0;--j){
            if(e.distance(g,parents[j])<radius){
                ++bill[clusters];
                if(g.loss>=parents[j].loss)return;
                parents.erase(parents.begin()+j);
                break;
            }
        }
        ++bill[stored];
        parents.insert(std::upper_bound(parents.begin(),parents.end(),g,less_loss),g);
        if(int(parents.size())>size)parents.pop_back();
        best=parents[0].loss;
    }
    void descend(Graph &g,int length){
        int failed=0;
        for(int t=0;t<length;++t){
            Graph row=g;
            move(row);
            rate(row);
            ++bill[neighbors];
            if(row.loss<g.loss||(row.loss==g.loss&&rng.pick(5)==0)){
                if(row.loss<g.loss){++bill[hits];failed=0;}
                g=row;
            }
            if(++failed>=128)break;
        }
    }
    Graph top(){
        int i=rng.pick(parents.size()),j=rng.pick(parents.size());
        return parents[std::min(i,j)];
    }
    void run(int limit,bool polish){
        int start=bill[tested];
        int finish=start+limit;
        int phase=polish?limit*4/5:limit;
        while(int(bill[tested])<start+phase){
            ++rounds;
            Graph kid;
            if(int(parents.size())<size/2||rng.pick(100)<15){
                kid=seed(rng.pick(3)!=0);
                for(int i=0;i<5;++i){
                    auto z=seed(rng.pick(3)!=0);
                    if(z.loss<kid.loss)kid=z;
                }
            }else{
                kid=top();
                if(rng.pick(2)){
                    auto other=top();
                    mate(kid,other);
                }
                int edits=1+rng.pick(5);
                for(int i=0;i<edits;++i)move(kid);
                rate(kid);
            }
            descend(kid,220+rng.pick(260));
            admit(kid);
        }
        int iteration=0;
        while(int(bill[tested])+435<finish){
            int num=std::min<int>(parents.size(),6);
            Graph kid=parents[iteration++%num];
            Graph pick=kid;
            for(int i=0;i<30;++i)for(int j=0;j<i;++j){
                Graph q=kid;
                ++bill[ordinary];
                std::swap(q.dict[i],q.dict[j]);
                rate(q);
                if(q.loss<pick.loss)pick=q;
            }
            if(pick.loss==kid.loss){
                int j=rng.pick(15);
                for(int pattern=1;pattern<=255;++pattern){
                    Graph q=kid;
                    block(q,j,pattern);rate(q);
                    if(q.loss<pick.loss)pick=q;
                }
            }
            if(pick.loss<kid.loss)admit(pick);
        }
    }
};
} // anonymous
extern "C" int recover(int n,const int *x,const int *y,int sign,int warm,const int *saved,
                       int cap,int live,int *out,U *work,double *counts){
    if(n<2||n>32)return -1;
    static const Geometry geo;
    Ledger observed(n,x,y,sign,work);
    Random rng{0x204adf1761c22c09ULL^(U(n)*0xe1a71d1ULL)^U(live)};
    double share=.25+.5/(1+std::exp(-observed.protect/3));
    counts[0]=observed.protect;
    counts[1]=share;
    int total=0;
    for(int mode:{2,3}){
        Evolution e(geo,observed,mode,live?20:48,rng);
        for(int t=0;t<warm;++t)if(saved[31*t]==mode){
            Graph g;
            for(int j=0;j<30;++j)g.dict[j]=saved[31*t+j+1];
            e.rate(g);
            e.admit(g);
        }
        int limit=int(cap*(mode==2?share:1-share));
        if(!live){
            Relations links(observed,mode,rng);
            links.init(12000);
            links.match(32);
            int minlife=9999;
            for(auto &p:links.pool){
                Graph z;z.dict=p;
                e.rate(z);
                minlife=std::min(minlife,z.loss);
                e.admit(z);e.descend(z,360);e.admit(z);
            }
            counts[mode]=minlife;
        }
        e.run(limit,!live);
        for(auto &p:e.parents){
            int *row=out+32*total;
            row[0]=mode;
            for(int i=0;i<30;++i)row[i+1]=p.dict[i];
            row[31]=p.loss;
            ++total;
        }
    }
    return total;
}

extern "C" int elicit(int n,const int *x,const int *y,int sign,int size,const int *bank,
                        int *answer,double *statistics,U *work){
    if(n<2||n>=32||size<0||size>96)return -1;
    Ledger per(n,x,y,sign,work);
    Random rng{0xf261c50742ea52ebULL ^ (U(n)*0x4193a77ULL)};
    int width=std::min(30,15+std::max(0,n-9));
    int age[30]{};
    for(int j=2;j<n;++j)for(int h=0;h<24;++h)age[x[24*j+h]]++;
    double weights[96]{};
    Arc maps[96][30];
    double den=0;
    int best=9999;
    for(int i=0;i<size;++i)best=std::min(best,bank[i*32+31]);
    for(int i=0;i<size;++i){
        const int *record=bank+32*i;
        for(int j=0;j<30;++j)maps[i][j]=Arc(record[j+1]);
        weights[i]=std::exp((best-record[31])/(5.+.16*n));
        den+=weights[i];
    }
    if(den)for(double &z:weights)z/=den;
    int tries=size&&n%5?192:1;
    double high=-1.e6;
    for(int q=0;q<tries;++q){
        Word candidate;
        Perm a{};
        std::iota(a.begin(),a.end(),0);
        for(int i=0;i<width;++i)std::swap(a[i],a[i+rng.pick(width-i)]);
        for(int i=0;i<24;++i){
            if(i==width)for(int j=0;j<width;++j)std::swap(a[j],a[j+rng.pick(width-j)]);
            candidate[i]=a[i%width];
        }
        if(n<6){
            for(int j=0;j<4;++j){
                int index=16+2*j;
                candidate[index+1]=candidate[index];
            }
        }
        // Two complete peripheral sweeps by the first deadline.
        if(n>=6&&n<16)for(int j=0;j<3;++j)candidate[21+j]=15+((n-6)*3+j)%15;
        ++work[trial];
        double prob[24]{};
        for(int i=0;i<size;++i){
            bool protect=bank[32*i]==2;
            U r=0;
            for(int j=0;j<24;++j){
                auto rule=maps[i][candidate[j]];
                W v=protect?insert<false>(r,rule):insert<true>(r,rule);
                prob[j]+=v*weights[i];
            }
        }
        work[transitions]+=U(24)*size;
        double quality=0;
        for(int j=0;j<24;++j){
            double p=prob[j];
            // Reward separated predictions, with extra coverage for new keys.
            quality+=4*p*(1-p)+2.5/(3+age[candidate[j]]);
        }
        if(q==0||quality>high){
            high=quality;
            for(int j=0;j<24;++j){
                answer[j]=candidate[j];
                statistics[j]=size?std::min(1.,prob[j]):.5;
            }
        }
    }
    statistics[24]=high;
    return tries;
}
