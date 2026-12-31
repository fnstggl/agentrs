// Independent scalar feasibility checker. No simulator, RNG or latent reference inputs.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
using Ord=std::array<signed char,13>;
using Cap=std::array<int,10>;
struct Observation {
    Ord symbols{},low{},high{},repeat{};
};
struct Bounds {
    std::array<Ord,32> maximum{};
};
struct Check {
    std::vector<Observation> data;
    std::vector<int> priority;
    std::array<std::array<int,2>,45> pair;
    std::array<Bounds,9> level;
    int slope;
    int assignments[8]{};
    int n=0;
    int *rows,space;
    uint64_t *stats;
    uint64_t budget;
    bool overflow=false;

    Check(int count,const int *x,const int *y,int policy,int sign,int *z,int cap,uint64_t *w,uint64_t limit)
        :slope(policy),rows(z),space(cap),stats(w),budget(limit) {
        int id=0;
        for(int i=0;i<10;i++) for(int j=i+1;j<10;j++) pair[id++]={i,j};
        for(int k=0;k<count;k++){
            Observation u;
            Cap visits{};
            for(int t=1;t<=12;t++){
                int ix=12*k+t-1;
                u.symbols[t]=x[ix];
                u.repeat[t]=++visits[x[ix]];
                u.low[t]=std::max(0,y[ix]*sign-1);
                u.high[t]=std::min({8,t,y[ix]*sign+1});
            }
            data.push_back(u);
            priority.push_back(k);
            level[8].maximum[k]=u.high;
        }
    }

    // Prefix score at j can rise by at most one with an additional token
    // and can fall by at most the insertion penalty. Forward at each suffix,
    // this is an upper bound even if the prefix labels cannot realize it.
    bool possible(int j,const Cap &remaining,int key){
        ++stats[1];
        const Observation &s=data[key];
        Ord &child=level[j].maximum[key];
        const Ord &ceil=level[j+1].maximum[key];
        auto [a,b]=pair[assignments[j]];
        int supply=0;
        for(int t=1;t<=12;t++){
            int q=s.symbols[t];
            supply+=s.repeat[t]<=remaining[q];
            child[t]=std::min({supply,j,int(ceil[t]),int(child[t-1])+1});
            int via=ceil[t]-(q==a||q==b);
            if(via<0)return false;
            child[t-1]=std::min<int>(child[t-1],via);
        }
        // Backward and forward distance transforms. Both preserve every
        // realizable partial row because all stages have the same policy.
        for(int t=11;t>0;--t) child[t]=std::min<int>(child[t],child[t+1]+slope);
        for(int t=2;t<=12;t++) child[t]=std::min<int>(child[t],child[t-1]+1);
        Ord z=child;
        for(int h=j;h<8;h++){
            auto [u,v]=pair[assignments[h]];
            int diagonal=0;
            for(int t=1;t<=12;t++){
                int q=s.symbols[t];
                int best=std::max({int(z[t]),diagonal+(u==q||v==q),z[t-1]-slope});
                diagonal=z[t];
                z[t]=best;
            }
            ++stats[2];
        }
        for(int t=1;t<=12;t++) if(z[t]<s.low[t]||(!j && z[t]>s.high[t])) return false;
        return true;
    }

    void descend(int j,Cap &count){
        if(++stats[0]>budget){overflow=true;return;}
        int total=0,forced=0;
        for(int j0:count){
            total+=std::min(j0,j+1);
            forced+=j0>=j+1;
        }
        if(total<2*(j+1)) return;
        for(int id=0;id<45;id++){
            auto [a,b]=pair[id];
            if(!count[a]||!count[b])continue;
            if(total==2*(j+1)&&forced>(count[a]>=j+1)+(count[b]>=j+1))continue;
            --count[a];--count[b];
            assignments[j]=id;
            bool ok=true;
            for(std::size_t k=0;k<priority.size();k++){
                if(!possible(j,count,priority[k])){
                    if(k>1) std::swap(priority[k],priority[1]);
                    ok=false;
                    break;
                }
            }
            if(ok){
                if(j)descend(j-1,count);
                else if(n>=space)overflow=true;
                else {
                    std::copy_n(assignments,8,rows+8*n);
                    n++;
                }
            }
            ++count[a];++count[b];
            if(overflow)return;
        }
    }
};
}

extern "C" int audit_support(int count,const int *x,const int *y,const int *caps,int sign,
                           int policy,int *rows,int size,uint64_t *stats,uint64_t limit){
    Check solve(count,x,y,policy,sign,rows,size,stats,limit);
    Cap start;
    std::copy_n(caps,10,start.begin());
    solve.descend(7,start);
    return solve.overflow?-1:solve.n;
}
