// Bounded conventional fit. Keep predecessor measurements as local constraints.
// Forward rollouts below are separate from conditional prefix errors.
#include <array>
#include <vector>
#include <cmath>
#include <random>
#include <algorithm>
#include <cstdint>

using namespace std;
using Byte=uint8_t;
struct Part {
    int r[8], crown;
    int rise(int j)const{return crown-r[j];}
    int depth(int j)const{return crown-r[j+3];}
};
using Shape=array<Part,12>;
struct Edge {
    int before,face,site,reading;
};
struct Step {
    int now,target;
    Edge contact[3];
};
struct Ranges {
    int h=100,H=-100;
    int a[3]={100,100,100},b[3]={-100,-100,-100};
    int d[3]={100,100,100},e[3]={-100,-100,-100};
    int in=0,out=0;
    void add(const Part &p){
        h=min(h,p.crown); H=max(H,p.crown);
        in|=1<<p.r[6]; out|=1<<p.r[7];
        for(int j=0;j<3;j++){
            a[j]=min(a[j],p.rise(j)); b[j]=max(b[j],p.rise(j));
            d[j]=min(d[j],p.depth(j)); e[j]=max(e[j],p.depth(j));
        }
    }
};

static bool possible(const Step& u, const Ranges *bounds, bool keys) {
    const auto &s=bounds[u.now];
    int lo=s.h,hi=s.H;
    for(auto &q:u.contact)if(q.reading){
        const auto &t=bounds[q.before];
        bool keyed=keys&&u.now&&q.before;
        int plus=keyed&&!(s.in&t.out);
        int maybe=keyed&&((s.in|t.out)==6);
        lo=max(lo,q.reading+s.a[q.site]-t.e[q.face]+plus);
        hi=max(hi,q.reading+s.b[q.site]-t.d[q.face]+maybe);
    }
    return lo<=u.target&&u.target<=hi;
}

static int penalty(const Step& u,const Shape &model) {
    const Part &p=model[u.now];
    int h=p.crown;
    for(const auto &q:u.contact)if(q.reading){
        const Part &r=model[q.before];
        bool bump=p.r[6]&&r.r[7]&&p.r[6]!=r.r[7];
        h=max(h,q.reading+p.rise(q.site)-r.depth(q.face)+bump);
    }
    int gap=abs(h-u.target);
    return gap+(gap!=0);
}

static void choices(vector<Part>& v,int m){
    if(m==0||m==1) {
        for(int a=3;a<=5;a++)if(m||a==4)
            v.push_back({{0,0,0,a,a,a,0,0},a});
        return;
    }
    for(int i=0;i<3;i++)for(int j=0;j<3;j++)for(int k=0;k<3;k++)if(!i||!j||!k)
    for(int a=3;a<6;a++)for(int b=3;b<6;b++)for(int c=3;c<6;c++)
    for(int q=0;q<(m==3?4:1);q++)
        v.push_back({{i,j,k,a,b,c,m==3?1+q/2:0,m==3?1+q%2:0},max({a,b,c})});
}

// stats[0:12] final sizes; remaining counters are exact work and prune counts.
extern "C" int search(int m,int n,int runs,int rounds,int seed,
                      const Byte *x,const Byte *y,int *result,long long *stats) {
    vector<Step> data;
    vector<Step> depends[12];
    for(int w=0;w<n;w++) {
        Edge last[7]{};
        for(int i=0;i<6;i++){
            int a=*x++,id=a/10,l=a%10/2,h=*y++;
            Step u{id,h,{}};
            int fields=1<<id;
            for(int c=0;c<3;c++){
                int j=(a&1)?2-c:c;
                u.contact[j]=last[c+l];
                u.contact[j].site=j;
                fields|=1<<last[c+l].before;
                last[c+l]={id,j,0,h};
            }
            for(int k=1;k<12;k++)if((fields>>k)&1)depends[k].push_back(u);
            data.push_back(u);
        }
    }
    vector<Part> bank[12];
    Ranges bounds[12];
    for(int k=0;k<12;k++){
        choices(bank[k],k?m:0);
        for(auto &p:bank[k])bounds[k].add(p);
        stats[12]+=bank[k].size();
    }
    // Safe per-column intervals, deliberately relaxing within-piece dependence.
    bool change=true;
    while(change){
        stats[13]++;
        change=false;
        for(int k=1;k<12;k++){
            size_t keep=0;
            auto &v=bank[k];
            for(auto p:v){
                bounds[k]=Ranges();
                bounds[k].add(p);
                bool ok=true;
                for(const auto &u:depends[k]){
                    stats[14]++;
                    if(!possible(u,bounds,m==3)){ok=false;break;}
                }
                if(ok)v[keep++]=p;
            }
            if(keep!=v.size())change=true;
            stats[15]+=v.size()-keep;
            v.resize(keep);
            if(v.empty())return 0;
            bounds[k]=Ranges();
            for(auto &p:v)bounds[k].add(p);
        }
    }
    for(int k=0;k<12;k++) stats[k]=bank[k].size();
    mt19937 rng(seed);
    vector<int> order;
    for(int k=1;k<12;k++)if(bank[k].size()>1)order.push_back(k);
    for(int run=0;run<runs;run++){
        Shape v;
        for(int k=0;k<12;k++)v[k]=bank[k][rng()%bank[k].size()];
        int loss=0;
        for(auto &u:data)loss+=penalty(u,v);
        stats[16]+=data.size();
        Shape best=v;
        int low=loss;
        for(int p=0;p<rounds;p++){
            shuffle(order.begin(),order.end(),rng);
            for(int k:order){
                auto old=v[k];
                auto &a=bank[k];
                int size=a.size(),count=min(128,size);
                if(size>count)for(int j=0;j<count;j++)swap(a[j],a[j+rng()%(size-j)]);
                int cost[129]={};
                for(int j=0;j<=count;j++){
                    v[k]=(j==count)?old:a[j];
                    for(const auto &u:depends[k])cost[j]+=penalty(u,v);
                }
                stats[16]+=(count+1)*depends[k].size();
                stats[17]+=count;
                double sum=0,cdf[129];
                int q=*min_element(cost,cost+count+1);
                double temp=2.5*pow(.03,double(p)/rounds);
                for(int j=0;j<=count;j++){
                    sum+=p+1==rounds?double(cost[j]==q):exp((q-cost[j])/temp);
                    cdf[j]=sum;
                }
                double r=(rng()+.5)*(1./4294967296.)*sum;
                int j=upper_bound(cdf,cdf+count+1,r)-cdf;
                if(j>count)return -1;
                v[k]=j==count?old:a[j];
                loss+=cost[j]-cost[count];
                if(loss<=low){best=v;low=loss;}
            }
        }
        *result++=low;
        for(int k=1;k<12;k++)for(int r:best[k].r)*result++=r;
    }
    return runs;
}

extern "C" void roll(int count,int n,int steps,const Byte *x,const Byte *bank,Byte *out){
    for(int i=0;i<count;i++){
        for(int w=0;w<n;w++){
            int h[7]{},key[7]{};
            for(int j=0;j<steps;j++){
                int a=x[w*steps+j],l=(a%10)/2;
                auto p=bank+(a/10)*8;
                int z=0;
                for(int c=0;c<3;c++){
                    int u=l+c;
                    z=max(z,h[u]-p[a&1?2-c:c]+(p[6]&&key[u]&&p[6]!=key[u]));
                }
                int value=0;
                for(int c=0;c<3;c++){
                    int u=l+c;
                    h[u]=z+p[3+(a&1?2-c:c)];
                    value=max(value,h[u]);
                    key[u]=p[7];
                }
                *out++=value;
            }
        }
        bank+=96;
    }
}
