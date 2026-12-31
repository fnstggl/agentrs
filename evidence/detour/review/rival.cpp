// Replayable adaptive exact posterior search on a directed opening.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>
namespace {
using L=std::uint64_t;
using B=std::uint8_t;
using Engine=std::mt19937;
constexpr int P=10077696, F=1953125;
constexpr L MODE=L(1)<<63;
int backup(int i) {return i%5+(i%5>=i/5);}
using A=std::array<B,4>;

void ident(B *p) {
    p[0]=0;
    for(int i=0;i<24;i++) p[i+1]=i%4;
}

void tournament(B *p,Engine& g) {
    A v={0,1,2,3};
    std::shuffle(v.begin(),v.end(),g);
    p[0]=g()%4;
    unsigned k=g()%5;
    for(int i=0;i<6;i++) {
        B *a=p+4*i+1;
        int z=g()%8<k ? 0 : g()%4;
        a[v[0]]=v[(z&1)?2:1]; a[v[1]]=v[(z&2)?3:2];
        a[v[2]]=v[3]; a[v[3]]=v[0];
    }
}

struct NoReject {
    B start, t[6][16];
    void load(const B* p){
        start=4*p[0]+(p[0]+1)%4;
        for(int i=0;i<6;i++) {
            const B* q=p+4*i+1;
            for(int j=0;j<16;j++) t[i][j]=q[j%4]+4*q[j/4];
        }
    }
    B run(L z,B r) const {
        for(int j=0;j<9;j++,z>>=3) r=t[z&7][r];
        return r;
    }
};

struct Page {
    B start, t[2][30][16];
    void load(const B *p) {
        start=p[0];
        for(int i=0;i<30;i++) for(int r=0;r<4;r++) {
            B x=p[1+4*(i/5)+r],y=p[1+4*backup(i)+r];
            for(int h=0;h<4;h++) {
                t[0][i][4*h+r]=4*r+(x==r?y:x);
                t[1][i][4*h+r]=4*r+(x==h?y:x);
            }
        }
    }
    B run(L z,B r) const {
        const auto &u=t[z>>63];
        B x=5*r;
        for(int j=0;j<9;j++,z>>=5) x=u[z&31][x];
        return x%4;
    }
    B both(L z,B r) const {
        const auto &u=t[z>>63];
        B x=5*(r>>2), y=5*(r&3);
        for(int j=0;j<9;j++,z>>=5) {
            const auto &row=u[z&31]; x=row[x]; y=row[y];
        }
        return 4*(x&3)+(y&3);
    }
};
struct Query {
    Page a,b;
    B first;
    void load(const B *p){a.load(p); b.load(p+25); first=4*p[0]+(p[0]+1)%4;}
    int eval(L z) const { return b.both(z,a.both(z,first)); }
};
struct Simple {
    NoReject a,b;
    void load(const B *p){a.load(p); b.load(p+25);}
    int eval(L z) const { return b.run(z,a.run(z,a.start)); }
};

void general(B *p, Engine &g, int kind, L exemplar) {
    p[0]=g()%4;
    int j=g()%9;
    int first=(exemplar>>(5*j)&31)/5;
    int other=(exemplar>>(5*(j?j-1:0))&31)/5;
    for(int c=0;c<6;c++) {
        A q={0,1,2,3};
        if(kind==0) for(auto &x:q) x=g()%4;
        if(kind==1 || kind==2 || (kind==3 && c!=first)) {
            do { std::shuffle(q.begin(),q.end(),g); }
            while(kind!=1 && (q[0]==0||q[1]==1||q[2]==2||q[3]==3));
        }
        if(kind==4) {
            int d=g()%2;
            for(int i=0;i<4;i++) q[i]=(i+d)%4;
        }
        if(kind==5) {
            int d=g()%4;
            for(int i=0;i<4;i++) q[i]=(i+d)%4;
        }
        if(kind==6) {
            int k=g()%4;
            for(int i=0;i<4;i++) q[i]=k;
        }
        if(kind==7) std::shuffle(q.begin(),q.end(),g);
        std::copy(q.begin(),q.end(),p+1+4*c);
    }
    if(kind==7) {
        auto f=p+1+4*first;
        const auto a=p+1+4*other;
        if(first==other) {for(int i=0;i<4;i++) f[i]=i^1;}
        else {for(int i=0;i<4;i++) f[a[i]]=i;}
    }
}

struct Pool {
    std::vector<L> keys;
    bool primary=true;
    int n=0, steps=0;
    L expanded=0,probes=0,simulated=0,paid=0;
    Pool() {keys.reserve(P); populate<9>(0);}
    template<int depth> void populate(L z){
        if constexpr (depth==0) keys.push_back(z);
        else for (int i=0;i<6;i++) populate<depth-1>(8*z+i);
    }
    template<int depth> void expand(L p,L z) {
        if constexpr (depth==0) {
            keys.push_back(z); keys.push_back(z|MODE);
        } else {
            for (int k=0;k<5;k++) expand<depth-1>(p>>3,z|((5*(p&7)+k)<<(5*(9-depth))));
        }
    }
    void materialize() {
        auto old=keys.size();
        L temp[4]{};
        std::copy_n(keys.data(),old,temp);
        keys.clear();
        keys.reserve(2*F*old);
        for(unsigned i=0;i<old;i++) expand<9>(temp[i],0);
        primary=false;
        expanded=keys.size();
    }
    template<class Model> void filter(const B* p, int obs){
        Model q; q.load(p);
        size_t w=0;
        for(L z:keys) if(q.eval(z)==obs) keys[w++]=z;
        keys.resize(w);
    }
    void append(const B* p,int obs,L *info){
        paid+=keys.size();
        if(primary) {
            filter<Simple>(p,obs); steps++;
            if(keys.size()==1 || (keys.size()<=4 && steps>=13)) materialize();
        } else filter<Query>(p,obs);
        n++;
        output(info);
    }
    void output(L *p) const {
        p[0]=primary; p[1]=keys.size(); p[2]=steps; p[3]=expanded;
        p[4]=paid; p[5]=probes; p[6]=simulated; p[7]=keys.capacity()*8;
    }
    template<class Model> double score(const B *p,const std::vector<L> &s,int *hist) {
        Model q; q.load(p);
        for(L z:s) ++hist[q.eval(z)];
        double value=0;
        for(int j=0;j<16;j++) if(hist[j]) value-=hist[j]*std::log2(double(hist[j])/s.size())/s.size();
        return value;
    }
    void choose(B *out,L *trace) {
        Engine g(153716111u+n);
        std::vector<L> s;
        if (keys.size()<=640) s=keys;
        else for(int i=0;i<640;i++) s.push_back(keys[g()%keys.size()]);
        double best=-1;
        int menu=keys.size()==1 ? 1 : 1024;
        int seen=0;
        for(int i=0;i<menu;i++) {
            B p[50]{};
            int hist[16]{};
            if (primary) {
                tournament(p,g);
                if(g()%2) tournament(p+25,g); else ident(p+25);
            } else {
                L exemplar=s[g()%s.size()];
                general(p,g,g()%8,exemplar);
                if(g()%4) general(p+25,g,g()%8,exemplar); else ident(p+25);
            }
            const double val=primary?score<Simple>(p,s,hist):score<Query>(p,s,hist);
            if(val>best+1e-12) {
                std::copy_n(p,50,out);
                std::copy_n(hist,16,trace);
                trace[16]=i; best=val;
            }
            ++seen;
            if(i==menu-1 && best==0 && keys.size()>1 && menu<4096) menu=4096;
        }
        probes+=seen; simulated+=seen*s.size();
        trace[17]=seen; trace[18]=s.size(); trace[19]=primary; trace[20]=keys.size();
    }
};
}

extern "C" void* begin_search() {
    try {return new Pool();} catch (...) {return nullptr;}
}
extern "C" void release_search(Pool *p) {delete p;}
extern "C" int feed_order(Pool *p,const B *x,int y,L *out) {
    try { p->append(x,y,out); return p->keys.empty()?1:0;} catch(...){return 2;}
}
extern "C" void order_at(Pool *p,B *x,L *out){p->choose(x,out);}

extern "C" int survivors(Pool *p, B *out, int cap) {
    Engine g(2170058u+p->n);
    int k=std::min<int>(cap,p->keys.size());
    if(p->primary) k=cap;
    for(int j=0;j<k;j++){
        auto z=p->keys[!p->primary && int(p->keys.size())==k?j:g()%p->keys.size()];
        out[10*j]=p->primary ? g()%2 : z>>63;
        for(int i=0;i<9;i++) {
            out[10*j+i+1]=p->primary ? (5*(z&7)+g()%5) : z&31;
            z >>= p->primary ? 3 : 5;
        }
    }
    return k;
}
