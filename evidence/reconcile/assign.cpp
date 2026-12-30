// Exact one- and two-permutation subset dynamic programs, dimensions 1..9.
// g++ -std=c++17 -O3 -fPIC -shared assign.cpp -o libassign.so
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <vector>

namespace {
constexpr double neg = -std::numeric_limits<double>::infinity();
struct Edge { std::uint16_t next, cell; };
struct Graph {
    std::vector<int> begin;
    std::vector<Edge> edges;
    Graph(int n,bool two) {
        const int N=1<<n;
        const int width=two?N:1;
        std::vector<int> rank(N*width,-1), states;
        for(int k=0;k<=n;++k) {
            for(int p=0;p<N;++p) if(__builtin_popcount(unsigned(p))==k) {
                for(int q=0;q<width;++q) if(!two || __builtin_popcount(unsigned(q))==k) {
                    rank[p*width+q]=int(states.size());
                    states.push_back(p*width+q);
                }
            }
        }
        for(int state:states) {
            begin.push_back(int(edges.size()));
            int p=state/width,q=state%width;
            int k=__builtin_popcount(unsigned(p));
            for(int a=0;a<n;++a) if(!(p>>a&1)) {
                int base=(p|(1<<a))*width;
                for(int b=0;b<(two?n:1);++b) if(!(q>>b&1)) {
                    int to=base+(two?(q|(1<<b)):0);
                    int index=(k*n+a)*(two?n:1)+b;
                    edges.push_back({std::uint16_t(rank[to]),std::uint16_t(index)});
                }
            }
        }
        // The full state is the sink and has no outgoing edges.
    }
};

const Graph& topology(int n,bool two) {
    static std::array<std::once_flag,18> ready;
    static std::array<std::unique_ptr<Graph>,18> graphs;
    int index=2*(n-1)+int(two);
    std::call_once(ready[index],[=] { graphs[index]=std::make_unique<Graph>(n,two); });
    return *graphs[index];
}

int solve(int n,bool two,const double *input,int *p,int *q,double *summary,double *post) {
    const Graph &g=topology(n,two);
    const int last=int(g.begin.size())-1, width=n*(two?n:1);
    std::array<double,729> local;
    // Subtract the same constant from every possible choice on each row.
    for(int j=0;j<n;++j) {
        double largest=neg;
        for(int i=j*width;i<(j+1)*width;++i) {
            if(!std::isfinite(input[i]) && input[i]!=neg) return 2;
            largest=std::max(largest,input[i]);
        }
        if(largest==neg) return 1;
        for(int i=j*width;i<(j+1)*width;++i) {
            local[i]=input[i]-largest;
            if(local[i]==neg && input[i]!=neg) return 2;
        }
    }
    std::vector<double> best(last+1,neg);
    best[last]=0;
    for(int u=last-1;u>=0;--u) {
        double value=neg;
        for(int j=g.begin[u];j<g.begin[u+1];++j) {
            const Edge e=g.edges[j];
            value=std::max(value,local[e.cell]+best[e.next]);
        }
        best[u]=value;
    }
    if(best[0]==neg) return 1;
    // Trace the lexicographically first interleaved optimum.
    long double optimum=0;
    int u=0;
    for(int k=0;k<n;++k) {
        int j=g.begin[u],end=g.begin[u+1];
        for(;j<end;++j) {
            const Edge e=g.edges[j];
            if(local[e.cell]+best[e.next]==best[u]) {
                int offset=e.cell-k*width;
                p[k]=two?offset/n:offset;
                if(two) q[k]=offset%n;
                optimum+=input[e.cell];
                u=e.next;
                break;
            }
        }
        if(j==end) return 3;
    }
    summary[0]=double(optimum);
    if(!std::isfinite(summary[0])) return 2;
    if(!post) return 0;

    // Potential reweighting telescopes along every complete assignment.
    // All factors are <= 1. Each reachable suffix mass lies in [1,(n!)^2].
    std::vector<double> factor(g.edges.size()),suffix(last+1),prefix(last+1);
    suffix[last]=1;
    for(int i=last-1;i>=0;--i) {
        if(best[i]==neg) continue;
        double total=0;
        for(int j=g.begin[i];j<g.begin[i+1];++j) {
            const Edge e=g.edges[j];
            double d=(local[e.cell]+best[e.next])-best[i];
            double r=d==0 ? 1.0 : std::exp(d);
            factor[j]=r;
            total+=r*suffix[e.next];
        }
        suffix[i]=total;
    }
    summary[1]=double(optimum+std::log(suffix[0]));
    prefix[0]=1;
    std::fill(post,post+n*width,0.);
    for(int i=0;i<last;++i) {
        if(prefix[i]==0) continue;
        for(int j=g.begin[i];j<g.begin[i+1];++j) {
            const Edge e=g.edges[j];
            double path=prefix[i]*factor[j];
            prefix[e.next]+=path;
            post[e.cell]+=path*suffix[e.next];
        }
    }
    if(std::abs(prefix[last]-suffix[0])>1.e-10*suffix[0]) return 3;
    for(int i=0;i<n*width;++i) post[i]/=suffix[0];
    return 0;
}
}

extern "C" int reconcile_assign(int n,int dimension,const double *input,int *p,int *q,
                                double *summary,double *post) {
    if(n<1 || n>9 || (dimension!=2 && dimension!=3)) return 2;
    try { return solve(n,dimension==3,input,p,q,summary,post); }
    catch(...) { return 3; }
}
