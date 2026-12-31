// Priority sampling on the canonical partial-assignment tree.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <vector>
using Byte=uint8_t;
using Count=uint64_t;
using RNG=std::mt19937_64;
using namespace std;

static inline int fare(const Byte* model,const Byte* x,int n) {
    if (model[0]<2) {
        int cost=n;
        if (model[0]) for(int j=0;j<n;j++) cost-=model[1]==(x[j]>>2);
        return cost;
    }
    int till[4]={0,0,0,0},time=0,cost=0;
    const bool extend=model[0]==3;
    for(int j=0;j<n;j++) {
        time+=1+(x[j]&3);
        int c=model[1+(x[j]>>2)];
        const bool issue=time>till[c];
        cost+=issue;
        if (issue||extend) till[c]=time+3;
    }
    return cost;
}

extern "C" void matrix(int m,int n,int d,const Byte* grid,const Byte* x,Byte* out) {
    for(int i=0;i<m;i++)
        for(int t=0;t<n;t++) *out++=fare(grid+25*i,x+d*t,d);
}

struct Marginal {
    vector<int> keys;
    vector<vector<double>> change;
    double root;
    int forced;
    // For every prefix of locally relevant variables compute the ratio
    // between the two conditional likelihoods with iid missing labels.
    void build(const Byte* ord,const Byte* x,int y,int mode,Count* bill) {
        bool use[24]={};
        // A boarding with no delay<=3 on either side always costs one.
        for (int j=1;j<8;j++) if((x[j]&3)!=3) use[x[j]>>2]=use[x[j-1]>>2]=true;
        for (int i=0;i<24;i++) if(use[ord[i]]) keys.push_back(ord[i]);
        const int k=keys.size(),total=1<<(2*k);
        vector<int> ok(total);
        Byte v[25]={};
        v[0]=mode;
        for(int pattern=0;pattern<total;pattern++){
            for(int j=0;j<k;j++) v[keys[j]+1]=(pattern>>(2*(k-1-j)))&3;
            ok[pattern]=fare(v,x,8)==y;
        }
        bill[0]+=total;
        change.resize(k);
        double completions=1;
        for(int j=k;j>0;j--){
            auto& z=change[j-1];
            z.resize(ok.size());
            bill[1]+=ok.size();
            for(size_t b=0;b<ok.size();b+=4){
                int count=ok[b]+ok[b+1]+ok[b+2]+ok[b+3];
                double denom=completions+.25*71*count;
                for(int c=0;c<4;c++)
                    z[b+c]=log((completions+71*ok[b+c])/denom);
                ok[b/4]=count;
            }
            ok.resize(ok.size()/4);
            completions*=4;
        }
        forced=!ok[0];
        root=log((1+71.*ok[0]/completions)/72.);
    }
};
struct Node {
    double mass;
    Count labels;
    uint16_t digits[32];
    Byte count[4],used;
};
struct Advance {
    double priority, mass;
    int index, label;
    bool operator<(const Advance& other)const {
        if(priority!=other.priority) return priority>other.priority;
        if(index!=other.index)return index<other.index;
        return label<other.label;
    }
};
struct Term {int index;const double* p;};
extern "C" int filter(int mode,int n,const Byte* x,const Byte* y,const Byte* order,int depth,
                      int width,Count seed,Byte* grid,double* weights,int* losses,Count* bill) {
    RNG gen(seed);
    vector<Marginal> m(n);
    vector<Term> look[24];
    double base=0;
    int forced=0;
    for(int j=0;j<n;j++){
        m[j].build(order,x+8*j,y[j],mode,bill);
        base+=m[j].root;
        forced+=m[j].forced;
        for(size_t p=0;p<m[j].keys.size();p++)
            look[m[j].keys[p]].push_back({j,m[j].change[p].data()});
    }
    bill[2]=forced;
    vector<Node> a(width),b(width);
    a[0]={};
    a[0].mass=base;
    int rows=1;
    vector<Advance> z;
    z.reserve(4*width);
    double prior[25][5][7]={};
    for(int i=0;i<24;i++)for(int k=1;k<=4;k++)for(int h=0;h<6;h++)
        prior[i][k][h]=log(k*(6.-h)/(24.-i));
    for(int j=0;j<depth;j++) {
        int key=order[j];
        z.clear();
        for(int f=0;f<rows;f++) {
            const auto& p=a[f];
            double delta[4]={};
            for(auto& e:look[key]) {
                const auto* q=e.p+4*p.digits[e.index];
                for(int c=0;c<4;c++) delta[c]+=q[c];
            }
            for(int c=0;c<=p.used&&c<4;c++) {
                int left=p.count[c];
                if(left>=6) {bill[3]++; continue;}
                int multiplicity=c==p.used?4-c:1;
                double v=p.mass+prior[j][multiplicity][left]+delta[c];
                z.push_back({v,v,f,c});
            }
        }
        bill[4]+=z.size();
        bill[5]+=4*look[key].size()*rows;
        double cutoff=-numeric_limits<double>::infinity();
        if(int(z.size())>width) {
            // Draw a fresh priority. For current weight w and random U,
            // retain top w/U. In log space w is a log weight.
            for(auto& u:z) u.priority-=log(((gen()>>12)+.5)*0x1p-52);
            nth_element(z.begin(),z.begin()+width,z.end());
            cutoff=z[width].priority;
            bill[6]+=z.size()-width;
            bill[7]++;
            bill[8]+=z.size();
            z.resize(width);
        }
        rows=z.size();
        for(int h=0;h<rows;h++) {
            const auto& next=z[h];
            auto& u=b[h];
            u=a[next.index];
            int c=next.label;
            u.mass=max(next.mass,cutoff);
            u.used+=c==u.used;
            u.count[c]++;
            u.labels|=Count(c)<<(2*key);
            for(const auto& q:look[key]) u.digits[q.index]=4*u.digits[q.index]+c;
        }
        a.swap(b);
    }
    for(int i=0;i<rows;i++){
        const auto& p=a[i];
        auto* dst=grid+25*i;
        dst[0]=mode;
        for(int k=0;k<24;k++) dst[k+1]=(p.labels>>(2*k))&3;
        if(depth<24) {
            Byte unseen[24];
            int pos=0;
            for(int k=0;k<4;k++)for(int t=p.count[k];t<6;t++) unseen[pos++]=k;
            shuffle(unseen,unseen+pos,gen);
            for(int t=depth;t<24;t++)dst[1+order[t]]=unseen[t-depth];
            bill[9]+=pos;
        }
        // Canonicalize before exposing the model across different orders.
        int rename[4]={-1,-1,-1,-1},q=0;
        for(int k=1;k<=24;k++){
            int& c=rename[dst[k]];
            if(c<0)c=q++;
            dst[k]=c;
        }
        int loss=0;
        for(int j=0;j<n;j++)loss+=fare(dst,x+8*j,8)!=y[j];
        weights[i]=p.mass;
        losses[i]=loss;
    }
    bill[10]+=Count(n)*rows;
    bill[11]+=rows;
    return rows;
}
