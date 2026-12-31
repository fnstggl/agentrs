// Work-bounded induction of signed temporal expressions, from public rows only.
// g++ -std=c++17 -O3 -march=native -shared -fPIC search.cpp -o search.so
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>
#include <utility>
#include <limits>
using namespace std;

namespace {
constexpr int WIDTH=256, MAX=15, V=6, ADD=6, SUB=7, MIN=8, HI=9;
constexpr int LAG=10, DELTA=11, ROLL=12, LOW3=13, HIGH3=14;
constexpr int POP=52, BANK=240, OUTPUT=16;

enum Work {ATTEMPTS, REJECTED, DUPLICATE, EVALUATED, HIST, NODES, TEMPORAL,
    ENUMERATED, MERGED, RANDOM, MUTATED, CROSSED, LOCAL, REPLACED,
    RETAINED, PROFILES, PROBENODES, PERFECT, RESTARTS, ROUNDS, CONTEXTS,
    COUNT};

struct Draw {
    uint64_t s=0x5dd102b49f6039c1ULL;
    unsigned bits() {
        s^=s<<13; s^=s>>7; s^=s<<17;
        return unsigned(s>>32);
    }
    int operator()(int n) {return int((uint64_t(bits())*n)>>32);}
    int other(int n,int i) {int k=(*this)(n-1);return k+(k>=i);}
    template<typename T> void shuffle(T* a, int n) {
        for(int i=n-1;i>=1;--i)swap(a[i],a[(*this)(i+1)]);
    }
};

// Prefix strings. Exactly four bits per token including an end sentinel.
struct Tree {
    int n=0;
    uint8_t a[MAX]{};
    uint64_t key() const {
        uint64_t r=0;
        for(int i=0;i<n;++i)r=(r<<4)|(a[i]+1);
        return r;
    }
    int end(int i) const {
        int need=1;
        do {int t=a[i++];need+=(t<V?-1:t<LAG?1:0);}while(need);
        return i;
    }
    void append(const Tree& v,int b=0,int e=-1) {
        if(e<0)e=v.n;
        if(n+e-b<=MAX)for(int i=b;i<e;++i)a[n++]=v.a[i];
        else n=MAX+1;
    }
    void put(int t) {
        if(n<MAX)a[n++]=uint8_t(t);else n=MAX+1;
    }
    Tree piece(int b,int e=-1) const {
        Tree t;t.append(*this,b,e);return t;
    }
    Tree with(int i,const Tree& other) const {
        Tree out;out.append(*this,0,i);out.append(other);out.append(*this,end(i));return out;
    }
};
Tree leaf(int i){Tree t;t.put(i);return t;}
Tree one(int op,const Tree& a){Tree t;t.put(op);t.append(a);return t;}
Tree two(int op,const Tree& a,const Tree& b){Tree t;t.put(op);t.append(a);t.append(b);return t;}
struct Shape {
    int leaves=0, unary=0, mask=0, stacked=0;
    explicit Shape(const Tree &t) {
        for(int i=0;i<t.n;++i) {
            int a=t.a[i];
            if(a<V){++leaves;mask|=1<<a;}
            if(a>=LAG){++unary;if(i>0 && t.a[i-1]>=LAG)++stacked;}
        }
    }
    bool valid() const{return leaves<=7 && unary<=2;}
    bool prior() const{return leaves==7 && unary==2 && mask==63 && !stacked;}
};

struct alignas(64) Values {int16_t x[WIDTH];};

inline void apply(int op,Values &out,const Values &a,const Values &b,int n) {
    switch(op) {
        case ADD: for(int i=0;i<n;++i)out.x[i]=a.x[i]+b.x[i];break;
        case SUB: for(int i=0;i<n;++i)out.x[i]=a.x[i]-b.x[i];break;
        case MIN: for(int i=0;i<n;++i)out.x[i]=min(a.x[i],b.x[i]);break;
        case HI: for(int i=0;i<n;++i)out.x[i]=max(a.x[i],b.x[i]);break;
        case LAG:
            for(int i=0;i<n;i+=8) {
                out.x[i]=0;
                for(int j=1;j<8;++j)out.x[i+j]=a.x[i+j-1];
            }break;
        case DELTA:
            for(int i=0;i<n;i+=8) {
                out.x[i]=a.x[i];
                for(int j=1;j<8;++j)out.x[i+j]=a.x[i+j]-a.x[i+j-1];
            }break;
        case ROLL:
            for(int i=0;i<n;i+=8) {
                out.x[i]=a.x[i];out.x[i+1]=a.x[i]+a.x[i+1];
                for(int j=2;j<8;++j)out.x[i+j]=a.x[i+j]+a.x[i+j-1]+a.x[i+j-2];
            }break;
        case LOW3:
            for(int i=0;i<n;i+=8) {
                out.x[i]=a.x[i];out.x[i+1]=min(a.x[i],a.x[i+1]);
                for(int j=2;j<8;++j)out.x[i+j]=min(a.x[i+j],min(a.x[i+j-1],a.x[i+j-2]));
            }break;
        case HIGH3:
            for(int i=0;i<n;i+=8) {
                out.x[i]=a.x[i];out.x[i+1]=max(a.x[i],a.x[i+1]);
                for(int j=2;j<8;++j)out.x[i+j]=max(a.x[i+j],max(a.x[i+j-1],a.x[i+j-2]));
            }break;
    }
}

struct Frame {
    Values row[MAX];
    const Values* a[MAX];
    int next[MAX];
    const Values& run(const Tree& t,const Values *inputs,int n) {
        for(int i=t.n-1;i>=0;--i) {
            int op=t.a[i];
            if(op<V){a[i]=&inputs[op];next[i]=i+1;}
            else {
                int right=(op>=LAG?i+1:next[i+1]);
                apply(op,row[i],*a[i+1],*a[right],n);
                next[i]=next[right];a[i]=row+i;
            }
        }
        return *a[0];
    }
};

struct Result {
    Tree tree;
    int error, misses, sign, rough, priority;
    uint64_t behavior;
};
bool best(const Result& a,const Result& b) {
    if(a.error!=b.error)return a.error<b.error;
    if(a.misses!=b.misses)return a.misses<b.misses;
    if(a.priority!=b.priority)return a.priority<b.priority;
    return a.tree.n<b.tree.n;
}

struct Term {
    Tree tree;
    int mask;
    Values values;
};

// Bounded, syntax-exact duplicate detection within each restart.
struct Cache {
    vector<uint64_t> tab;
    int count=0;
    Cache():tab(1<<19){}
    void clear(){fill(tab.begin(),tab.end(),0);count=0;}
    bool repeat(uint64_t k) {
        if(count>350000)clear();
        int h=int((k*0x9e3779b97f4a7c15ULL)>>(64-19));
        while(tab[h] && tab[h]!=k) h=(h+1)&((1<<19)-1);
        if(tab[h])return true;
        ++count;tab[h]=k;return false;
    }
};

struct Solver {
    int n, scale;
    Draw rng;
    Values inputs[V],target;
    Cache cache;
    Frame frame;
    vector<Term> library;
    vector<int> sizes[4][3];
    vector<Result> pool, archive, alternate, initial, by_shape[4][3];
    array<int64_t,COUNT> work{};
    int island=0;
    Solver(int count,const int *x,const int *y,int factor):n(8*count),scale(factor) {
        for(int i=0;i<n;++i) {
            for(int j=0;j<V;++j)inputs[j].x[i]=*x++;
            target.x[i]=*y++;
        }
        pool.reserve(6000);
        archive.reserve(BANK+1);
        library.reserve(105000);
    }

    Result grade(const Tree& t,const Shape& h,const Values& pred) {
        ++work[EVALUATED];
        int a=0,b=0,ma=0,mb=0,sa=0,sb=0;
        for(int i=0;i<n;++i) {
            int d=int(pred.x[i])-target.x[i],e=int(pred.x[i])+target.x[i];
            a+=abs(d); b+=abs(e);
            ma+=d!=0;mb+=e!=0;
            sa+=d*d;sb+=e*e;
        }
        uint64_t sem=0xeab934c14c601d51ULL;
        for(int i=0;i<n;i+=4) {
            uint64_t v;
            memcpy(&v,pred.x+i,sizeof(v));
            sem=(sem^v)*0x9e3779b97f4a7c15ULL;
        }
        bool positive=a<=b;
        int priority=(t.n==1?(t.a[0]==0?0:1):h.prior()?2:3);
        Result r={t,min(a,b),positive?ma:mb,positive?1:-1,positive?sa:sb,priority,sem};
        if(!r.error)++work[PERFECT];
        return r;
    }

    void remember(const Result &r) {
        // Also preserve a low-cost candidate for each of several distinct paid behaviors.
        if(alternate.size()<48 || best(r,alternate.front())) {
            auto it=find_if(alternate.begin(),alternate.end(),[&](auto& q){return q.behavior==r.behavior;});
            if(it==alternate.end()) {
                if(alternate.size()>=48){pop_heap(alternate.begin(),alternate.end(),best);alternate.pop_back();}
                alternate.push_back(r);push_heap(alternate.begin(),alternate.end(),best);
            } else if(best(r,*it)) {
                *it=r;make_heap(alternate.begin(),alternate.end(),best);
            }
        }
        if(archive.size()>=BANK && !best(r,archive.front()))return;
        for(auto &e:archive)if(e.tree.key()==r.tree.key())return;
        if(archive.size()>=BANK) {
            pop_heap(archive.begin(),archive.end(),best);
            archive.pop_back();
        }
        archive.push_back(r);
        push_heap(archive.begin(),archive.end(),best);
    }

    void save(const Tree &t,const Shape& h,const Values &out,bool small) {
        Result r=grade(t,h,out);
        remember(r);
        if(small) {
            auto& list=by_shape[h.leaves][h.unary];
            list.push_back(r);
            auto& ids=sizes[h.leaves][h.unary];
            ids.push_back(int(library.size()));
            library.emplace_back();
            auto& term=library.back();
            term.tree=t;term.mask=h.mask;
            memcpy(term.values.x,out.x,n*sizeof(int16_t));
        } else pool.push_back(r);
    }

    void inspect(const Tree& t,int source,bool small=false) {
        ++work[ATTEMPTS];++work[source];
        if(t.n>MAX){++work[REJECTED];return;}
        Shape h(t);
        if(!h.valid()){++work[REJECTED];return;}
        if(cache.repeat(t.key())){++work[DUPLICATE];return;}
        const Values &out=frame.run(t,inputs,n);
        work[NODES]+=t.n;work[TEMPORAL]+=h.unary;
        save(t,h,out,small);
    }

    void build() {
        int limit=3;
        if(n>32)for(auto &input:inputs) {
            bool positive=true,negative=true;
            for(int i=0;i<n;++i) {
                positive&=input.x[i]==target.x[i];
                negative&=input.x[i]==-target.x[i];
            }
            if(positive || negative)limit=2;
        }
        for(int l=1;l<=limit;++l)for(int u=0;u<=((l<=2)?2:1);++u) {
            if(l==1 && !u)for(int j=0;j<V;++j)inspect(leaf(j),ENUMERATED,true);
            if(u)for(int child:sizes[l][u-1])for(int op=LAG;op<=HIGH3;++op)
                inspect(one(op,library[child].tree),ENUMERATED,true);
            for(int left=1;left<l;++left)for(int a=0;a<=u;++a) {
                for(int i:sizes[left][a])for(int j:sizes[l-left][u-a])
                    for(int op=ADD;op<=HI;++op)if(op==SUB || i<=j)
                        inspect(two(op,library[i].tree,library[j].tree),ENUMERATED,true);
            }
            auto& set=by_shape[l][u];
            sort(set.begin(),set.end(),best);
            vector<Result> tries;
            for(const auto& r:set) {
                if(any_of(tries.begin(),tries.end(),[&](auto& s){return s.behavior==r.behavior;}))
                    continue;
                tries.push_back(r);
                if(tries.size()>=36)break;
            }
            set=tries;
            initial.insert(initial.end(),set.begin(),set.end());
        }
    }


    Tree prior() {
        Tree terms[7];
        for(int i=0;i<7;++i)terms[i]=leaf(i<V?i:rng(V));
        rng.shuffle(terms,7);
        for(int k=7;k>1;--k) {
            int i=rng(k-1);
            terms[i]=two(ADD+rng(4),terms[i],terms[i+1]);
            for(int j=i+1;j<k-1;++j)terms[j]=terms[j+1];
        }
        int a=rng(13),b=rng.other(13,a);
        Tree t;
        for(int i=0;i<13;++i) {
            if(i==a || i==b)t.put(LAG+rng(5));
            t.put(terms[0].a[i]);
        }
        return t;
    }

    Tree grow(Tree t,int variable) {
        int j=rng(t.n);
        Tree a=t.piece(j,t.end(j)), b=leaf(variable);
        if(rng(2))swap(a,b);
        return t.with(j,two(ADD+rng(4),a,b));
    }

    Tree wrap(const Tree& t,int op) {
        int choices[MAX],k=0;
        for(int i=0;i<t.n;++i)
            if(t.a[i]<LAG && (!i || t.a[i-1]<LAG))choices[k++]=i;
        if(!k)return t;
        int j=choices[rng(k)];
        Tree result=t.piece(0,j);
        result.put(op);result.append(t,j);
        return result;
    }

    // Project viable partial trees onto the supplied exact count/occurrence prior.
    Tree complete(Tree t) {
        if(t.n>MAX)return t;
        Shape h(t);
        if(!h.valid())return t;
        while(h.leaves<7) {
            int missing=63^h.mask;
            int value=missing?__builtin_ctz(missing):rng(V);
            t=grow(t,value);
            h=Shape(t);
        }
        int idx[7],m=0,mask=0;
        for(int i=0;i<t.n;++i)if(t.a[i]<V)idx[m++]=i;
        rng.shuffle(idx,m);
        for(int k=0;k<m;++k) {
            int i=idx[k];
            if((mask>>t.a[i])&1 && (h.mask|mask)!=63) {
                int free_mask=63^(h.mask|mask);
                t.a[i]=__builtin_ctz(free_mask);
            }
            mask|=1<<t.a[i];
        }
        if(h.stacked) {
            Tree bare;
            for(int i=0;i<t.n;++i)if(t.a[i]<LAG)bare.put(t.a[i]);
            t=bare;h.unary=0;
        }
        for(int j=h.unary;j<2;++j)t=wrap(t,LAG+rng(5));
        return t;
    }

    Tree exchange(const Tree& t,int a,int b) {
        if(a>b)swap(a,b);
        int q=t.end(a),r=t.end(b);
        if(q>b)return t;
        Tree result=t.piece(0,a);
        result.append(t,b,r);result.append(t,q,b);result.append(t,a,q);result.append(t,r);
        return result;
    }

    Tree mutate(Tree t) {
        int i=rng(t.n), op=t.a[i],mode=rng(12),end=t.end(i);
        Shape h(t);
        if(mode==0 || mode==1) {
            if(op<V)t.a[i]=rng.other(V,op);
            else if(op<LAG)t.a[i]=ADD+rng.other(4,op-ADD);
            else t.a[i]=LAG+rng.other(5,op-LAG);
        } else if(mode<=3) {
            int which=rng.other(t.n+int(t.n==1),i);
            if(which<t.n) {
                if(op<V && t.a[which]<V)swap(t.a[i],t.a[which]);
                else if(op>=V && op<LAG && t.a[which]>=V && t.a[which]<LAG && rng(2))
                    swap(t.a[i],t.a[which]);
                else return exchange(t,i,which);
            }
        } else if(mode==4) {
            int nodes[2],k=0;
            for(int j=0;j<t.n;++j) if(t.a[j]>=LAG)nodes[k++]=j;
            if(k) {
                int m=nodes[rng(k)];
                int u=t.a[m];
                Tree bare=t.piece(0,m);bare.append(t,m+1);
                return wrap(bare,rng(2)?u:LAG+rng(5));
            }
            return wrap(t,LAG+rng(5));
        } else if(mode==5 && op>=V) {
            if(op>=LAG)return t.with(i,t.piece(i+1,end));
            int mid=t.end(i+1);
            if(rng(2))return t.with(i,two(ADD+rng(4),t.piece(mid,end),t.piece(i+1,mid)));
            return t.with(i,rng(2)?t.piece(i+1,mid):t.piece(mid,end));
        } else if(mode==6 && h.unary<2) {
            return wrap(t,LAG+rng(5));
        } else if(mode<=8 && h.leaves<7) {
            return grow(t,rng(V));
        } else {
            Tree a=t.piece(i,end);
            Shape z(a);
            int l=min(3,7-h.leaves+z.leaves);
            if(rng(2))l=1+rng(l);
            int u=rng(1+min(l==3?1:2,2-h.unary+z.unary));
            auto& choices=sizes[l][u];
            int term=choices[rng(int(choices.size()))];
            if(rng(5)==0) {
                auto &group=by_shape[l][u];
                a=group[rng(int(group.size()))].tree;
            }else a=library[term].tree;
            return t.with(i,a);
        }
        return t;
    }

    // Move a whole branch to any other edge and refit its connector.
    void regraft(const Tree& t) {
        for(int i=0;i<t.n;++i) {
            if(t.a[i]<ADD || t.a[i]>=LAG)continue;
            int r=t.end(i+1),q=t.end(i);
            Tree x=t.piece(i+1,r), y=t.piece(r,q);
            for(int side=0;side<2;++side) {
                Tree stem=t.with(i,x);
                for(int j=0;j<stem.n;++j) {
                    Tree old=stem.piece(j,stem.end(j));
                    for(int op=ADD;op<=HI;++op)inspect(stem.with(j,two(op,old,y)),LOCAL);
                    inspect(stem.with(j,two(SUB,y,old)),LOCAL);
                }
                swap(x,y);
            }
        }
        // Explore all paired replacements of two internal operations of fixed arity.
        for(int i=0;i<t.n;++i)if(t.a[i]>=V)
            for(int j=0;j<i;++j)if(t.a[j]>=V) {
                Tree m=t;
                int a=t.a[i]<LAG?ADD:LAG,b=t.a[j]<LAG?ADD:LAG;
                for(int p=a;p<(a==ADD?LAG:15);++p)if(p!=t.a[i])
                    for(int q=b;q<(b==ADD?LAG:15);++q)if(q!=t.a[j]) {
                        m.a[i]=p;m.a[j]=q;
                        inspect(m,LOCAL);
                    }
            }
    }

    // Expand all small single-site neighbors of an incumbent.
    void neighborhood(const Tree& t) {
        Shape h(t);
        for(int i=0;i<t.n;++i) {
            int op=t.a[i];
            int a=op<V?0:op<LAG?ADD:LAG;
            int b=op<V?V:op<LAG?LAG:HIGH3+1;
            for(int v=a;v<b;++v)if(v!=op) {
                Tree r=t;r.a[i]=v;
                inspect(r,LOCAL);
            }
            if(op>=LAG) {
                Tree bare=t.piece(0,i);bare.append(t,i+1);
                inspect(bare,LOCAL);
                for(int j=0;j<bare.n;++j) {
                    Tree u=bare.piece(0,j);u.put(op);u.append(bare,j);inspect(u,LOCAL);
                }
            } else if(op>=ADD) {
                int j=t.end(i+1), k=t.end(i);
                auto left=t.piece(i+1,j), right=t.piece(j,k);
                inspect(t.with(i,left),LOCAL);
                inspect(t.with(i,right),LOCAL);
                inspect(t.with(i,two(SUB,right,left)),LOCAL);
                // Both directions of reassociation with fresh connector choices.
                for(int side=0;side<2;++side) {
                    Tree u=side?right:left,w=side?left:right;
                    if(u.a[0]<V || u.a[0]>=LAG)continue;
                    int pos=u.end(1);
                    Tree r=u.piece(1,pos), s=u.piece(pos);
                    for(int k=0;k<2;++k) {
                        for(int p=ADD;p<=HI;++p)
                            inspect(t.with(i,two(u.a[0],r,two(p,s,w))),LOCAL);
                        swap(r,s);
                    }
                }
            }
            if(h.unary<2)for(int v=LAG;v<=HIGH3;++v) {
                Tree r=t.piece(0,i);r.put(v);r.append(t,i);
                inspect(r,LOCAL);
            }
            if(h.leaves<7) {
                auto group=t.piece(i,t.end(i));
                for(int v=0;v<V;++v) {
                    for(int binary=ADD;binary<=HI;++binary)
                        inspect(t.with(i,two(binary,group,leaf(v))),LOCAL);
                    inspect(t.with(i,two(SUB,leaf(v),group)),LOCAL);
                }
            }
            for(int j=t.end(i);j<t.n;++j)
                if(t.a[i]!=t.a[j] || t.a[i]>=V)inspect(exchange(t,i,j),LOCAL);
        }
    }

    // Substitute cached complete small subtrees into a selected hole.
    // Ancestors see the true value vector of the changed child, including all resets.
    void replace_site(const Tree &t,int i,bool strict) {
        auto z=t.piece(i,t.end(i));
        Shape h(t),f(z);
        auto outside=t.piece(0,i);outside.append(t,t.end(i));
        int missing=63^Shape(outside).mask;
        ++work[CONTEXTS];
        frame.run(t,inputs,n);
        work[NODES]+=t.n;work[TEMPORAL]+=h.unary;
        int path[MAX],k=0;
        for(int j=i-1;j>=0;--j)if(frame.next[j]>i)path[k++]=j;
        Values row[2];
        int l=min(3,7-h.leaves+f.leaves);
        if(strict)l=f.leaves;
        if(l>3)return;
        int uLimit=min(l==3?1:2,2-h.unary+f.unary);
        int uStart=strict?f.unary:0;
        for(int u=uStart;u<=uLimit;++u) {
            auto &ids=sizes[l][u];
            int size=int(ids.size()),limit=min(size,l==3?4200:1600);
            int offset=rng(size);
            for(int r=0;r<limit;++r) {
                int j=limit==size?r:(offset+int(int64_t(r)*size/limit))%size;
                auto &term=library[ids[j]];
                ++work[ATTEMPTS];++work[REPLACED];
                if(strict && (term.mask&missing)!=missing){++work[REJECTED];continue;}
                Tree m=t.with(i,term.tree);
                Shape shape(m);
                if(strict && !shape.prior()){++work[REJECTED];continue;}
                if(cache.repeat(m.key())){++work[DUPLICATE];continue;}
                const Values *q=&term.values;
                int child=i;
                for(int v=0;v<k;++v) {
                    int b=path[v],op=t.a[b];
                    const Values *left=q,*right=q;
                    if(op<LAG) {
                        if(child==b+1)right=frame.a[frame.next[b+1]];
                        else left=frame.a[b+1];
                    }
                    apply(op,row[v&1],*left,*right,n);
                    q=row+(v&1);child=b;
                    work[TEMPORAL]+=(op>=LAG);
                }
                work[NODES]+=k;
                save(m,shape,*q,false);
            }
        }
    }

    int fitness(const Result& r) const {
        switch(island%4) {
            case 0:return 5*r.error+2*r.misses;
            case 1:return 5*r.error+2*r.misses+n*(r.priority!=2)/2;
            case 2:return 3*r.error+r.rough;
            default:return 2*r.error+5*r.misses;
        }
    }

    void prune(vector<Result>& population) {
        auto rank=[&](const Result& a,const Result& b) {
            int x=fitness(a),y=fitness(b);
            return x==y?best(a,b):x<y;
        };
        int limit=min(int(pool.size()),10*POP);
        partial_sort(pool.begin(),pool.begin()+limit,pool.end(),rank);
        population.clear();
        for(int i=0;i<limit && population.size()<POP;++i) {
            const Result& r=pool[i];
            if(any_of(population.begin(),population.end(),[&](const Result& e){
                    return e.behavior==r.behavior;})) {++work[HIST];continue;}
            population.push_back(r);
        }
        if(population.empty())population.push_back(archive.front());
        work[RETAINED]+=population.size();
        pool.clear();
    }

    void evolve() {
        ++work[RESTARTS];
        cache.clear();pool.clear();
        vector<Result> population;
        bool strict=(island%4)==1;
        if(!strict)pool=initial;
        int a=int(initial.size());
        if(island%4==0) {
            for(int i=0;i<a;++i)for(int j=0;j<a;++j)if(!(j%3))
                for(int op=ADD;op<=HI;++op)if(op==SUB || j<=i)
                    inspect(two(op,initial[i].tree,initial[j].tree),MERGED);
        }
        for(int i=0;i<3000;++i) {
            if(i%2)inspect(prior(),RANDOM);
            else {
                auto left=initial[rng(a)].tree;
                auto right=initial[rng(a)].tree;
                Tree r=two(ADD+rng(4),left,right);
                inspect(complete(r),MERGED);
            }
        }
        prune(population);
        for(int g=0;g<24;++g) {
            ++work[ROUNDS];
            pool=population;
            int num=int(population.size());
            auto parent=[&](){return population[min(rng(num),rng(num))].tree;};
            for(int i=0;i<1100;++i) {
                Tree s=parent();
                int method=MUTATED;
                if(rng(4)==0) {
                    auto v=parent();
                    int k=rng(v.n),p=rng(s.n);
                    s=s.with(p,v.piece(k,v.end(k)));
                    method=CROSSED;
                } else {
                    s=mutate(s);
                    if(s.n<=MAX && rng(4)==0)s=mutate(s);
                }
                if(strict || (rng(6)==0 && g<20))s=complete(s);
                inspect(s,method);
            }
            if(!(g%2))neighborhood(population[0].tree);
            if(g%4==1)regraft(population[0].tree);
            if((g%3)==0) {
                for(int j=0;j<2;++j) {
                    auto t=population[j? rng(num):0].tree;
                    int choose[MAX],m=0;
                    for(int i=1;i<t.n;++i) {
                        int l=Shape(t.piece(i,t.end(i))).leaves;
                        if(l==2 || l==3)choose[m++]=i;
                    }
                    if(m)replace_site(t,choose[rng(m)],strict);
                }
            }
            prune(population);
            if(work[PERFECT] && g>=8)break;
        }
    }


    vector<Result> search() {
        build();
        // Do not expand a fitted raw channel except on short ambiguous transcripts.
        bool channel=any_of(archive.begin(),archive.end(),[](const Result& a){
            return a.tree.n==1 && a.error==0;});
        if(!channel || n<=32) {
            for(island=0;island<4*scale;++island) {
                evolve();
                if(work[PERFECT] && island>=1)break;
            }
        }
        archive.insert(archive.end(),alternate.begin(),alternate.end());
        stable_sort(archive.begin(),archive.end(),best);
        vector<Result> diverse;
        Draw probes{0x3923bf79d8e595efULL};
        Values extra[V];
        for(auto& col:extra)for(int i=0;i<128;++i)col.x[i]=probes(7)-3;
        vector<array<int16_t,128>> seen;
        for(auto& r:archive) {
            const auto &a=frame.run(r.tree,extra,128);
            ++work[PROFILES];work[PROBENODES]+=r.tree.n;
            array<int16_t,128> p;
            for(int i=0;i<128;++i)p[i]=r.sign*a.x[i];
            if(find(seen.begin(),seen.end(),p)!=seen.end())continue;
            seen.push_back(p);diverse.push_back(r);
            if(diverse.size()==OUTPUT)break;
        }
        return diverse;
    }
};
}

extern "C" int rollup_fit(int n,const int *x,const int *y,int scale,int *trees,
                          int64_t *usage) {
    if(n<1 || n>32 || scale<1 || scale>10)return -1;
    Solver s(n,x,y,scale);
    vector<Result> keep=s.search();
    for(auto& q:keep) {
        *trees++=q.error;*trees++=q.sign;*trees++=q.tree.n;
        for(int i=0;i<MAX;++i)*trees++=int(q.tree.a[i]);
    }
    copy(s.work.begin(),s.work.end(),usage);
    return int(keep.size());
}
