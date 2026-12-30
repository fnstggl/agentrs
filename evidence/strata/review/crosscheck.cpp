// Independent support verification on 72 canonical column masks.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <vector>
#if defined(__BMI2__)
#include <immintrin.h>
#endif

namespace {
using U = uint32_t;
using Big = uint64_t;
using Byte = uint8_t;
constexpr int W=16, H=12, S=72, SOURCE=S, R=32;
using Vector = std::array<U, R>;

int ones(U v) {return __builtin_popcount(v);}
U filter(U x, U select) {
#ifdef __BMI2__
    return _pext_u32(x,select);
#else
    U answer=0;
    for(U bit=1;select;bit<<=1,select&=select-1)
        if(x&(select&-select)) answer|=bit;
    return answer;
#endif
}

struct Label {
    int x,y;
    U mask;
    bool adjacent(Label b) const {return std::abs(x-b.x)<=1 && std::abs(y-b.y)<=1;}
};

struct Layout {
    std::array<Label,S> labels{};
    std::vector<int> to[S+1];
    Layout() {
        for(int a=0,k=0;a<H;a++) for(int b=a;b<H;b++) {
            if((a==0 && b>=1 && b<=3) || (b==11 && a>=8 && a<=10)) continue;
            U mask=0;
            for(int j=0;j<H;j++) if(std::abs(a-j)<=1 || std::abs(b-j)<=1) mask|=1u<<j;
            labels[k++]={a,b,mask};
        }
        for(int t=0;t<S;t++) {
            to[SOURCE].push_back(t);
            for(int s=0;s<S;s++) if(labels[s].adjacent(labels[t])) to[s].push_back(t);
        }
    }
};

const Layout layout;

struct Cell {
    Vector seen{}, digits{}, known{}, certain{};
    std::array<Big, R> possible{};
};

struct Group {
    int goal, step;
    std::vector<Big> lookup;
    std::array<int,W*S> value{};
    bool allows(int z, int rem) const {
        return lookup[z*step+(rem>>6)] >> (rem&63) & 1;
    }
};

struct Prefix {
    Vector remain{}, occupied{};
    std::array<int,2*R> left{};
};

struct Audit {
    const Byte *p;
    int n, lag;
    std::vector<Cell> cells;
    std::vector<int> simple, temporal;
    std::vector<Group> sums;
    Prefix root;
    std::array<int, R> wanted{};
    std::array<U, W> material{};
    U *out;
    int count=0, limit, visits=0;
    bool interrupted=false;

    Audit(const Byte *data, int size, int recovery, int budget, U *output):
        p(data),n(size),lag(recovery),cells(W*S),out(output),limit(budget) {}

    bool observations() {
        for(int j=0;j<n;j++) {
            const Byte *q=p+33*j;
            int y=wanted[j]=q[32];
            bool additive=true;
            for(int k=1;k<32;k++)
                if(lag && q[k-1]<192 && q[k]<192 && q[k-1]/H!=q[k]/H) additive=false;
            if(lag && y>16) return false;
            int lo[W],hi[W],minsum=0,maxsum=0;
            for(int t=0;t<W;t++) {
                lo[t]=33; hi[t]=0;
                for(int s=0;s<S;s++) {
                    const auto& item=layout.labels[s];
                    Cell &c=cells[t*S+s];
                    U hits=0,known=0,must=0;
                    for(int i=0;i<32;i++) {
                        int d=q[i]/H-t, k=q[i]%H;
                        U m=1u<<i;
                        if(d==0 && ((item.mask>>k)&1)) hits|=m;
                        if(additive) continue;
                        if(d<=0 || q[i]==192) { known|=m; continue; }
                        // For either coordinate after d clipped steps, compute
                        // the entire reachable interval, irrespective of data.
                        bool yes=false,no=true;
                        for(int z: {item.x,item.y}) {
                            int a=std::max(z-d,0), b=std::min(z+d,11);
                            yes |= a>=k-1 && b<=k+1;
                            no &= a>k+1 || b<k-1;
                        }
                        if(yes || no) known|=m;
                        if(yes) must|=m;
                    }
                    c.seen[j]=hits;
                    c.known[j]=known;
                    c.certain[j]=must;
                    int local=ones(hits)-(lag?ones(hits&(hits>>1)):0);
                    c.digits[j]=local;
                    lo[t]=std::min(lo[t],local);
                    hi[t]=std::max(hi[t],local);
                }
                minsum+=lo[t]; maxsum+=hi[t];
            }
            if(!additive) {temporal.push_back(j); continue;}
            if(y<minsum || y>maxsum) return false;
            if(maxsum==minsum) continue;
            simple.push_back(j);
            bool high=maxsum-y < y-minsum;
            root.remain[j]=std::min(maxsum-y,y-minsum);
            for(int t=W-1;t>=0;t--) for(int s=0;s<S;s++) {
                int f=t*S+s;
                Cell &c=cells[f];
                c.digits[j]=high ? hi[t]-c.digits[j] : c.digits[j]-lo[t];
                Big poss=(t==W-1);
                if(t<W-1) for(int v:layout.to[s]) poss|=cells[(t+1)*S+v].possible[j];
                c.possible[j]=poss<<c.digits[j];
            }
        }
        return true;
    }

    // Project groups of rows onto one scalar sum each. Possible carries
    // cause harmless false positives. Every single row is checked exactly.
    void make_group(const std::vector<int>& ids, int width) {
        if(ids.size()<2 || sums.size()>=2*R) return;
        int next=int(sums.size());
        sums.emplace_back();
        Group &g=sums.back();
        root.left[next]=g.goal=width-1;
        int stride=g.step=(width+63)/64;
        g.lookup.resize(stride*W*S);
        std::vector<Big> temp(stride);
        for(int t=W-1;t>=0;t--) for(int s=0;s<S;s++) {
            int z=t*S+s;
            int idx=0;
            for(int j:ids) idx=idx*(root.remain[j]+1)+cells[z].digits[j];
            g.value[z]=idx;
            if(idx>=width) continue;
            std::fill(temp.begin(),temp.end(),0);
            if(t==W-1) temp[0]=1;
            else for(int v:layout.to[s]) {
                auto row=g.lookup.data()+((t+1)*S+v)*stride;
                for(int k=0;k<stride;k++) temp[k]|=row[k];
            }
            auto here=g.lookup.data()+z*stride;
            int offset=idx>>6, r=idx&63;
            for(int k=0;k+offset<stride;k++) {
                here[k+offset]=temp[k]<<r;
                if(k && r) here[k+offset]|=temp[k-1]>>(64-r);
            }
        }
    }

    void prepare_groups() {
        std::vector<int> nonzero;
        for(int j:simple) if(root.remain[j]) nonzero.push_back(j);
        for(int pass=0;pass<2;pass++) {
            int width=1;
            std::vector<int> part;
            for(int j:nonzero) {
                int d=1+root.remain[j];
                if(width*d>6000) {
                    make_group(part,width);
                    width=1; part.clear();
                }
                width*=d;
                part.push_back(j);
            }
            make_group(part,width);
            std::reverse(nonzero.begin(),nonzero.end());
            if(nonzero.size()>2) std::rotate(nonzero.begin(),nonzero.begin()+2,nonzero.end());
        }
    }

    bool viable(int z,const Prefix &before) const {
        const Cell &c=cells[z];
        for(int j:simple) if(!(c.possible[j]>>before.remain[j]&1)) return false;
        int g=0;
        for(const Group &s:sums) if(!s.allows(z,before.left[g++])) return false;
        for(int j:temporal) {
            U hit=c.seen[j]|before.occupied[j]|c.certain[j], fixed=c.known[j];
            U pins=filter(hit,fixed);
            if(ones(pins&~(pins>>1))>wanted[j]) return false;
            // XOR with a perfectly alternating string. The fewest required
            // changes in that string bound the largest original run count.
            Big altered=filter(hit^0x55555555u,fixed) | (~Big(0)<<ones(fixed));
            if(33-__builtin_popcountll(altered^(altered<<1))<2*wanted[j]) return false;
        }
        return true;
    }

    void explore(int t,int state,const Prefix &before) {
        for(int next:layout.to[state]) {
            if(visits>=limit) {interrupted=true;return;}
            ++visits;
            int z=t*S+next;
            if(!viable(z,before)) continue;
            material[t]=layout.labels[next].mask;
            if(t==W-1) {
                for(auto v:material) *out++=v;
                if(++count==49) {interrupted=true;return;}
            } else {
                Prefix branch=before;
                for(int j:temporal) branch.occupied[j]|=cells[z].seen[j];
                for(int j:simple) branch.remain[j]-=cells[z].digits[j];
                for(size_t k=0;k<sums.size();k++) branch.left[k]-=sums[k].value[z];
                explore(t+1,next,branch);
                if(interrupted) return;
            }
        }
    }
};

}

extern "C" int crosscheck(const uint8_t *input, int n, int lag, int budget,
                          uint32_t *output,int *visits) {
    if(n<1 || n>32 || (lag!=0 && lag!=1) || budget<=0) return -1;
    for(int j=0;j<n*33;j++) if(input[j]>(j%33==32 ? 32 : 192)) return -1;
    Audit run(input,n,lag,budget,output);
    if(run.observations()) {
        run.prepare_groups();
        run.explore(0,SOURCE,run.root);
    }
    *visits=run.visits;
    return run.interrupted ? -2 : run.count;
}
