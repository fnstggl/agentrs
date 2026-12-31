// Exact one-column coefficient messages and bounded three-column counting.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
#include <cmath>

namespace {
constexpr int K=24,T=1344,N=65536;
using Real=double;
using Buffer=long long;
using Entry=std::array<int,3>;
struct Layer {
    int state;
    int fan;
    int flags[8];
};
struct Shape {
    std::vector<Layer> level[K];
    Shape(){
        for(int i=0;i<N-1;++i){
            Layer entry{i,0,{}};
            int used=0;
            for(int j=0;j<8;++j){
                int h=(i>>(2*j))&3;
                used+=h;
                if(h!=3)entry.flags[entry.fan++]=j;
            }
            level[used].push_back(entry);
        }
    }
};
struct Poly{
    const Shape &shape;
    Buffer *work;
    std::vector<Real> forward,adj;
    Poly(const Shape &s,Buffer *w):shape(s),work(w),forward(N),adj(N){}
    // [z_0^3 ... z_7^3] product_i (sum_v independent[i,v] z_v).
    // Derivatives are messages for all 24 deletions simultaneously.
    Real evaluate(Real independent[K][8], Real derivative[K][8]){
        std::fill(forward.begin(),forward.end(),0.);
        forward[0]=1;
        for(int i=0;i<K;++i){
            const Real *a=independent[i];
            for(auto &row:shape.level[i]){
                int h=row.state;
                Real coef=forward[h];
                if(coef==0)continue;
                work[0]+=row.fan;
                for(int j=0;j<row.fan;++j){
                    int b=row.flags[j];
                    forward[h+(1<<(2*b))]+=a[b]*coef;
                }
            }
        }
        Real total=forward[N-1];
        if(total<=0)return 0;
        adj[N-1]=1;
        for(int i=K-1;i>=0;--i){
            const Real *a=independent[i];
            Real *result=derivative[i];
            for(auto &row:shape.level[i]){
                int h=row.state;
                Real coef=forward[h];
                if(coef==0)continue;
                Real z=0;
                work[1]+=row.fan;
                for(int j=0;j<row.fan;++j){
                    int b=row.flags[j];
                    // We only need derivatives for flags still in the incoming support.
                    if(!a[b])continue;
                    Real val=adj[h+(1<<(2*b))];
                    z+=a[b]*val;
                    result[b]+=coef*val;
                }
                adj[h]=z;
            }
        }
        return total;
    }
};
struct Count {
    const int *ranks;
    const int *rules;
    int *out;
    long long *work;
    int limit;
    int current[K]{};
    int capacity[K]{};
    int cover[K+1][K]{};
    std::vector<int> items[K];
    Count(const int *r,const int *a,int *bank,Buffer *w,int max):ranks(r),rules(a),out(bank),work(w),limit(max){}
    void insert(int id,int r){
        items[id].push_back(r);
        for(int j=0;j<3;++j)cover[id][8*j+rules[r*3+j]]=1;
    }
    void go(){
        for(int i=K-1;i>=0;--i)for(int b=0;b<K;++b)cover[i][b]+=cover[i+1][b];
        for(int b=0;b<K;++b)capacity[b]=3;
        visit(0);
    }
    bool visit(int id){
        if(id==K){
            if(work[5]>=limit)return false;
            std::copy(current,current+24,out+K*work[5]);
            ++work[5];
            return true;
        }
        if(work[3]>=limit*12LL||work[4]>=limit*50LL)return false;
        ++work[3];
        for(int r:items[id]){
            ++work[4];
            const int *a=rules+3*r;
            if(!capacity[a[0]]||!capacity[8+a[1]]||!capacity[16+a[2]])continue;
            --capacity[a[0]]; --capacity[8+a[1]]; --capacity[16+a[2]];
            bool ok=true;
            for(int b=0;b<K;b++)ok &= (capacity[b]<=cover[id+1][b]);
            current[ranks[id]]=r;
            if(ok&&!visit(id+1))return false;
            ++capacity[a[0]]; ++capacity[8+a[1]]; ++capacity[16+a[2]];
        }
        return true;
    }
};
}
extern "C" int infer(const unsigned char *live,const int *roles,int sweeps,int limit,
                     double *marginal,int *bank, Buffer *work,double *evidence){
    static const Shape shape;
    Poly poly(shape,work);
    std::vector<int> rows[K];
    for(int i=0;i<K;++i)for(int r=0;r<T;++r)if(live[i*T+r])rows[i].push_back(r);
    Real incoming[3][K][8];
    for(auto &f:incoming)for(auto &var:f)for(auto &m:var)m=1;
    Real approx=0;
    for(int s=0;s<sweeps;++s){
        Real next[3][K][8]{};
        approx=0;
        for(int j=0;j<3;++j){
            Real independent[K][8]{};
            for(int i=0;i<K;++i){
                Real z=0;
                for(int r:rows[i]){
                    const int *h=roles+3*r;
                    Real v=1;
                    for(int k=0;k<3;++k)if(k!=j)v*=incoming[k][i][h[k]];
                    independent[i][h[j]]+=v;
                    z+=v*incoming[j][i][h[j]];
                }
                if(z<=0)return -1;
                if(!j)approx-=2*std::log(z);
            }
            Real z=poly.evaluate(independent,next[j]);
            if(z<=0)return -1;
            approx+=std::log(z);
            ++work[2];
        }
        Real change=0;
        for(int j=0;j<3;++j)for(int i=0;i<K;++i){
            Real peak=0;
            for(auto v:next[j][i])peak=std::max(peak,v);
            if(peak<=0)return -1;
            for(int b=0;b<8;++b){
                Real q=next[j][i][b]/peak;
                if(q>0)q=std::max(q,1.e-5);
                Real &v=incoming[j][i][b];
                change=std::max(change,std::abs(v-q));
                // Propagate impossibilities immediately. Damp only the positive messages.
                v=q==0||s==0?q:.65*q+.35*v;
            }
        }
        if(change<1.e-6)break;
    }
    int order[K]{};
    double logbound=0;
    for(int i=0;i<K;++i){
        Real z=0;
        int size=0;
        for(int r:rows[i]){
            const int *h=roles+3*r;
            Real score=1;
            for(int j=0;j<3;++j)score*=incoming[j][i][h[j]];
            if(score>0)rows[i][size++]=r;
            marginal[i*T+r]=score;
            z+=score;
        }
        if(!size)return -1;
        rows[i].resize(size);
        logbound+=std::log2(size);
        for(int r:rows[i])marginal[i*T+r]/=z;
        order[i]=i;
    }
    *evidence=approx;
    if(logbound>135||!limit)return 0;
    std::stable_sort(order,order+K,[&](int i,int j){return rows[i].size()<rows[j].size();});
    Count all(order,roles,bank,work,limit);
    for(int i=0;i<K;++i)for(int r:rows[order[i]])all.insert(i,r);
    all.go();
    if(work[3]>=limit*12LL||work[4]>=limit*50LL||work[5]>=limit)return 0;
    if(!work[5])return -1;
    std::fill(marginal,marginal+K*T,0.);
    for(int i=0;i<work[5];++i)for(int k=0;k<K;++k)marginal[k*T+bank[i*K+k]]+=1.;
    for(int i=0;i<K*T;++i)marginal[i]/=work[5];
    *evidence=std::log(double(work[5]));
    return 1;
}
