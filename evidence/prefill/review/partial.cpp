// Reader-wise optimization against a conditional sample of shared-slot models.
// The 49-state transition integrates the same goal law as review/prior.cpp.
// Extend the candidate side to every subset of 21 writers, including empty.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <queue>
#include <tuple>
#include <vector>
using namespace std;
namespace {
using Bits=uint32_t;
constexpr int N=21;
constexpr Bits ALL=(1u<<N)-1;
constexpr double EPS=2.e-12;
int pop(Bits x){return __builtin_popcount(x);}
int bit(Bits x){return __builtin_ctz(x);}
int update(int law,int old,int v){return law?min(6,old+v):v;}
struct Line {double intercept,slope,slack;};

struct Overlap {
    double value[16]{};
    Line line[16][16]{};
    void prepare(int first,int last) {
        for(int i=first;i<=last;++i)for(int j=i;j<=last;++j) {
            double m=j>i?(value[j]-value[i])/(j-i):0;
            double hi=value[i]-m*i,lo=hi;
            for(int k=i+1;k<=j;++k) {
                hi=max(hi,value[k]-m*k);
                lo=min(lo,value[k]-m*k);
            }
            line[i][j]={hi,m,hi-lo};
        }
    }
};
struct Integrated {
    Overlap cells[2][2][2][22][16];
    Integrated() {
        for(int x=0;x<2;++x)for(int y=0;y<2;++y)
        for(int a=0;a<=21;++a)for(int b=0;b<=15;++b) {
            int first=max(0,a+b-21),last=min(a,b);
            for(int c=first;c<=last;++c) {
                double p[7][7]{};
                p[0][0]=1.;
                for(int t=1;t<=10;++t) {
                    double q[7][7]{};
                    for(int i=0;i<7;++i)for(int j=0;j<7;++j)if(p[i][j]) {
                        double unit=p[i][j]/147.;
                        q[i][j]+=7*(21-a-b+c)*unit;
                        for(int v=0;v<7;++v) {
                            int u=update(x,i,v),w=update(y,j,v);
                            q[u][j]+=(a-c)*unit;
                            q[i][w]+=(b-c)*unit;
                            q[u][w]+=c*unit;
                        }
                    }
                    for(int i=0;i<7;++i)for(int j=0;j<7;++j){
                        p[i][j]=q[i][j];
                        if((t==5 || t==7 || t==9 || t==10) && i/2==j/2) {
                            cells[1][x][y][a][b].value[c]+=.25*p[i][j];
                            if(i==j)cells[0][x][y][a][b].value[c]+=.25*p[i][j];
                        }
                    }
                }
            }
            for(int f=0;f<2;++f)cells[f][x][y][a][b].prepare(first,last);
        }
    }
};
const Integrated& kernel(){static const Integrated k;return k;}

enum Meter { ATOMS, EVALUATED, TERMS, ROOTS, VISITS, BOUND_TERMS, CLOSED,
             FIXED, BRANCHES, LEAVES, UNSOLVED, NMETER };
struct Atom {
    int law,size;
    Bits mask;
    double weight;
};
struct Candidate {
    int law=0;
    Bits mask=0;
    double value=-1.;
};
struct Node {
    int law,size;
    Bits fixed,open;
    double upper;
    bool operator<(const Node& other) const {
        return tie(upper,size,law,fixed,open) <
               tie(other.upper,other.size,other.law,other.fixed,other.open);
    }
};
struct Search {
    int reader;
    int64_t *bill;
    const Integrated& reference=kernel();
    vector<Atom> posterior;
    Candidate best,from_sample;
    priority_queue<Node> frontier;
    explicit Search(int r,int64_t *b):reader(r),bill(b){}

    const Overlap& cell(int law,int size,const Atom& z) const {
        return reference.cells[reader%7==5][law][z.law][size][z.size];
    }
    void evaluate(int law,Bits mask) {
        int size=pop(mask);
        double value=0;
        ++bill[EVALUATED];
        bill[TERMS]+=posterior.size();
        for(const auto& z:posterior)
            value+=z.weight*cell(law,size,z).value[pop(mask&z.mask)];
        if(value>best.value+1e-15)best={law,mask,value};
    }
    void expand(const Node& node) {
        ++bill[VISITS];
        Bits fixed=node.fixed,open=node.open;
        int size=node.size,law=node.law;
        int remaining=pop(open),need=size-pop(fixed);
        if(!need || need==remaining) {
            ++bill[LEAVES];
            evaluate(law,fixed|(need?open:0));
            return;
        }
        // For each possible target writer set the score depends on overlap only.
        // A secant, shifted up to cover every feasible integer overlap, yields
        // a linear majorant over the unresolved writer inclusion bits.
        double gains[N]{},slack[N]{},base=0;
        bill[BOUND_TERMS]+=posterior.size();
        for(const auto& z:posterior) {
            Bits active=open&z.mask;
            int common=pop(fixed&z.mask),available=pop(active);
            int lo=common+max(0,need-remaining+available);
            int hi=common+min(need,available);
            const auto& bound=cell(law,size,z).line[lo][hi];
            base+=z.weight*(bound.intercept+common*bound.slope);
            double slope=bound.slope*z.weight,gap=bound.slack*z.weight;
            for(Bits u=active;u;u&=u-1) {
                int j=bit(u);
                gains[j]+=slope;
                slack[j]+=gap;
            }
        }
        int order[N],pos=0;
        for(Bits u=open;u;u&=u-1)order[pos++]=bit(u);
        sort(order,order+remaining,[&](int a,int b){
            return gains[a]==gains[b]?a<b:gains[a]>gains[b];
        });
        Bits candidate=fixed;
        double bound=base;
        for(int j=0;j<need;++j) {
            bound+=gains[order[j]];
            candidate|=1u<<order[j];
        }
        if(bound>best.value+EPS)evaluate(law,candidate);
        if(bound<=best.value+EPS){++bill[CLOSED];return;}

        // Fix a writer only if the best linear bound for the opposite decision
        // cannot beat the incumbent. All decisions are valid simultaneously.
        int pivot=-1;
        for(int j=0;j<remaining;++j) {
            int u=order[j];
            double drop=j<need ? gains[u]-gains[order[need]] : gains[order[need-1]]-gains[u];
            if(bound-drop<=best.value+EPS) {
                ++bill[FIXED];
                open^=1u<<u;
                if(j<need)fixed|=1u<<u;
            }else if(pivot<0 || slack[u]>slack[pivot])pivot=u;
        }
        if(open!=node.open) {
            frontier.push({law,size,fixed,open,bound});
        }else {
            ++bill[BRANCHES];
            Bits b=1u<<pivot;
            frontier.push({law,size,fixed,open^b,bound});
            frontier.push({law,size,fixed|b,open^b,bound});
        }
    }

    double run(int cap,Bits allow) {
        bill[ATOMS]=posterior.size();
        for(const auto& z:posterior)if(!(z.mask&~allow))evaluate(z.law,z.mask);
        from_sample=best;
        evaluate(0,0);
        for(int law=0;law<2;++law) {
            // Candidate guesses include the posterior masks under the other law.
            for(const auto& z:posterior)if(z.law!=law)evaluate(law,z.mask&allow);
            for(int size=1;size<=pop(allow);++size) {
                ++bill[ROOTS];
                frontier.push({law,size,0,allow,1.});
            }
        }
        while(!frontier.empty() && bill[VISITS]<cap && frontier.top().upper>best.value+EPS){
            auto node=frontier.top();frontier.pop();expand(node);
        }
        double gap=frontier.empty()?0:max(0.,frontier.top().upper-best.value);
        bill[UNSOLVED]=gap>EPS;
        return gap;
    }
};
} // namespace

// Ordered arguments are the posterior law, 21 reader masks, and normalized
// weight of each atom. Outputs include a backup choice from the same bank.
extern "C" int partial_decide(int n,const int *laws,const int *masks,const double *weights,
                             int cap,int allow,int *choices,double *scores,int64_t *usage) {
    if(n<1 || n>257 || cap<1 || allow<0 || allow>int(ALL))return -1;
    double sum=0.;
    for(int i=0;i<n;++i) {
        if(laws[i]<0 || laws[i]>1 || !isfinite(weights[i]) || weights[i]<0.)return -1;
        sum+=weights[i];
    }
    if(abs(sum-1.)>1e-10)return -1;
    for(int r=0;r<N;++r) {
        map<pair<int,Bits>,double> active;
        for(int i=0;i<n;++i) {
            Bits m=masks[N*i+r];
            if(m>ALL || pop(m)>15)return -1;
            active[{laws[i],m}]+=weights[i]/sum;
        }
        int64_t *bill=usage+r*NMETER;
        fill(bill,bill+NMETER,0);
        Search search(r,bill);
        for(auto [k,w]:active)search.posterior.push_back({k.first,pop(k.second),k.second,w});
        double gap=search.run(cap,allow);
        auto a=search.best,b=search.from_sample;
        choices[4*r]=a.law;choices[4*r+1]=a.mask;
        choices[4*r+2]=b.law;choices[4*r+3]=b.mask;
        scores[3*r]=a.value;scores[3*r+1]=b.value;scores[3*r+2]=gap;
    }
    return 0;
}

extern "C" double partial_value(int l,int r,int a,int b,int c,int floor) {
    if(l<0 || r<0 || l>1 || r>1 || a<0 || b<0 || a>21 || b>15 ||
       c<max(0,a+b-21) || c>min(a,b) || floor<0 || floor>1)return -1.;
    return kernel().cells[floor][l][r][a][b].value[c];
}
