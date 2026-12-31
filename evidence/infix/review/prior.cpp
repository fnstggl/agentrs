// Conventional conditional prior for a bounded expression editor.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <random>
#include <utility>
#include <vector>
using namespace std;
namespace {
using Big=__uint128_t;
constexpr int FULL=(1<<21)-1, RES=(1<<14)-1, STRIDE=13;
constexpr int LIMIT=4194304, MAXSET=320000, TRIALS=32768;
constexpr uint64_t TIERS=279936;
using Key=array<uint8_t,21>;
enum Meter { DP, ACTIVE, DEPTH, MAX_FRONT, EDGES, FORBIDDEN, CHECKS,
             FAILED, EXTENDED, CAPSET, CAPWORK, STATES, DRAWN, REJECTED,
             ACCEPTED, SAMPLED, NSTATS };

int apply_op(int f,int a,int b) {
    switch(f) {
        case 0:return min(a,b);
        case 1:return max(a,b);
        case 2:return min(6,a+b);
        case 3:return max(0,a-b);
        case 4:return abs(a-b);
        case 5:return (a+b)/2;
        default:return 6-abs(a-b);
    }
}

int score(const Key& key,int style,const int* query,int length) {
    int v[STRIDE],op[STRIDE],p=0;
    v[0]=query[0];
    if(!style) {
        for(int i=1;i<length;++i)
            v[0]=apply_op(key[query[i]/7-1]%7,v[0],query[i]%7);
        return v[0];
    }
    auto collapse=[&](){
        --p;
        v[p]=apply_op(op[p]%7,v[p],v[p+1]);
    };
    for(int i=1;i<length;++i) {
        int k=key[query[i]/7-1],rank=k/7;
        // Leave an equal tier pending only for the right-associative bottom tier.
        while(p && (op[p-1]/7>rank ||
                     (op[p-1]/7==rank && (style!=2 || rank))))collapse();
        op[p++]=k;v[p]=query[i]%7;
    }
    while(p)collapse();
    return v[0];
}

struct Entry {
    Key code{};
    int remaining=RES, free=FULL;
};

struct Conditional {
    int style,n,capacity;
    const int *queries,*lengths,*y;
    int *out;
    int64_t *bill;
    int domain[21],order[21]{},slots[RES+1]{};
    uint64_t count[RES+1]{};
    vector<int> closing[22];
    mt19937_64 rng;
    int active=0,used=0;
    Big unary_mass=0,base_mass=0;

    Conditional(int kind,int lots,const int* x,const int* len,const int* results,
                int k,int *dest,int64_t* work)
        :style(kind),n(lots),capacity(k),queries(x),lengths(len),y(results),
         out(dest),bill(work),rng(2901293+kind) {
         fill(domain,domain+21,127);
    }

    bool prepare() {
        vector<pair<int,int>> compounds;
        for(int i=0;i<n;++i) {
            auto row=queries+i*STRIDE;
            if(lengths[i]==1) {
                if(row[0]!=y[i])return false;
            }else if(lengths[i]==2) {
                int b=row[1]/7-1, allow=0;
                for(int f=0;f<7;++f)
                    if(apply_op(f,row[0],row[1]%7)==y[i])allow|=1<<f;
                domain[b]&=allow;
                if(!domain[b])return false;
            }else {
                int bits=0;
                for(int j=1;j<lengths[i];++j)bits|=1<<(row[j]/7-1);
                compounds.emplace_back(bits,i);
            }
        }
        int pending=FULL;
        auto width=[&](int key){return __builtin_popcount(domain[key]);};
        auto append=[&](int mask,int pos){
            vector<int> keys;
            for(int k=0;k<21;++k)if(mask & (1<<k))keys.push_back(k);
            stable_sort(keys.begin(),keys.end(),[&](int a,int b){return width(a)<width(b);});
            for(int k:keys)order[pos++]=k;
            return pos;
        };
        while(!compounds.empty()) {
            int best=-1;int64_t minprod=INT64_MAX;
            for(int i=0;i<int(compounds.size());++i) {
                int extra=pending&compounds[i].first;
                int64_t options=extra?1:0;
                for(int bits=extra;bits;bits&=bits-1)
                    options*=width(__builtin_ctz(bits))*(style?3:1);
                if(options<minprod){minprod=options;best=i;}
            }
            auto [mask,id]=compounds[best];
            active=append(pending&mask,active);
            pending&=~mask;
            closing[active].push_back(id);
            compounds.erase(compounds.begin()+best);
        }
        append(pending,active);
        bill[ACTIVE]=active;
        // Each key consumes one of three copies of a function. Counts give
        // semantic completions. Slots account for all remaining rank injections.
        count[0]=1;slots[0]=1;
        constexpr int factorial[4]={1,1,2,6};
        for(int c=1;c<=RES;++c) {
            int left=0,ways=1;
            for(int f=0;f<7;++f) {
                int k=c>>(2*f)&3;
                left+=k;ways*=factorial[k];
            }
            slots[c]=ways;
            int allowed=domain[order[21-left]];
            for(int f=0;f<7;++f)if((allowed>>f&1) && (c>>(2*f)&3)) {
                ++bill[DP];
                count[c]+=count[c-(1<<(2*f))];
            }
        }
        unary_mass=Big(count[RES])*TIERS;
        return unary_mass!=0;
    }

    Big mass(const Entry& e) const {
        return Big(count[e.remaining])*(style?slots[e.remaining]:TIERS);
    }
    bool accepts(const Entry& e,int pos) {
        for(int i:closing[pos]) {
            ++bill[CHECKS];
            if(score(e.code,style,queries+i*STRIDE,lengths[i])!=y[i]){
                ++bill[FAILED];return false;
            }
        }
        return true;
    }
    int choices(const Entry& e,int pos) const {
        int labels=domain[order[pos]];
        return style ? e.free & (labels | labels<<7 | labels<<14) : labels;
    }
    bool extend(Entry& e,int pos,int code) {
        int f=code%7;
        if(!(e.remaining>>(2*f)&3))return false;
        int c=e.remaining-(1<<(2*f));
        if(!count[c])return false;
        e.remaining=c;
        e.code[order[pos]]=code;
        if(style)e.free^=1<<code;
        return true;
    }

    Big random_below(Big modulus) {
        Big sample;
        do {sample=Big(rng())<<64;sample|=rng();}while(sample<(-modulus)%modulus);
        return sample%modulus;
    }
    uint64_t draw(uint64_t limit) {
        uint64_t sample;
        do {sample=rng();}while(sample<(-limit)%limit);
        return sample%limit;
    }

    // Uniform semantic completion, then uniform assignment of the available
    // ranks for each function. Verify every outstanding compound at closure.
    bool finish(Entry& e,int depth) {
        for(int pos=depth;pos<21;++pos) {
            int c=e.remaining,idx=order[pos],f=0;
            uint64_t rank=draw(count[c]);
            for(;f<7;++f)if((domain[idx]>>f&1) && (c>>(2*f)&3)) {
                auto w=count[c-(1<<(2*f))];
                if(rank<w)break;
                rank-=w;
            }
            int code=f;
            if(style) {
                int codes=e.free&(16513<<f); // 1 + 2^7 + 2^14
                int j=int(draw(__builtin_popcount(codes)));
                while(j-->0)codes&=codes-1;
                code=__builtin_ctz(codes);
            }
            ++bill[EXTENDED];
            if(!extend(e,pos,code) || !accepts(e,pos+1))return false;
        }
        return true;
    }
    void emit(const Entry& e) {
        int next[7]{};
        for(int j=0;j<21;++j) {
            int code=e.code[j];
            if(!style)code+=7*next[code]++;
            out[used*21+j]=code;
        }
        ++used;
    }

    void enumerate(Entry e,int depth) {
        if(depth==21){emit(e);return;}
        for(int mask=choices(e,depth);mask;mask&=mask-1) {
            Entry next=e;
            ++bill[EXTENDED];
            if(extend(next,depth,__builtin_ctz(mask)))enumerate(next,depth+1);
        }
    }

    bool layer(const vector<Entry>& front,vector<Entry>& next,int depth) {
        for(const auto& e:front) for(int mask=choices(e,depth);mask;mask&=mask-1) {
            if(bill[EDGES]>=LIMIT){++bill[CAPWORK];return false;}
            ++bill[EDGES];
            Entry child=e;
            if(!extend(child,depth,__builtin_ctz(mask))){++bill[FORBIDDEN];continue;}
            if(!accepts(child,depth+1))continue;
            if(next.size()>=MAXSET){++bill[CAPSET];return false;}
            next.push_back(child);
        }
        return true;
    }
    void run(){
        if(!prepare())return;
        vector<Entry> front(1),next;
        int depth=0;
        bill[MAX_FRONT]=1;
        while(depth<active && !front.empty()) {
            next.clear();
            if(!layer(front,next,depth))break; // Never use a truncated child list.
            front.swap(next);++depth;
            bill[MAX_FRONT]=max(bill[MAX_FRONT],int64_t(front.size()));
        }
        bill[DEPTH]=depth;bill[STATES]=front.size();
        if(front.empty())return;
        vector<Big> cumulative;
        for(auto& e:front){base_mass+=mass(e);cumulative.push_back(base_mass);}
        bool complete=depth==active;
        if(complete && base_mass<=Big(capacity)*(style?1:TIERS)) {
            for(auto& e:front)enumerate(e,depth);
            return;
        }
        bill[SAMPLED]=1;
        int attempts=complete ? capacity : TRIALS;
        for(int i=0;i<attempts;++i) {
            ++bill[DRAWN];
            size_t j=upper_bound(cumulative.begin(),cumulative.end(),random_below(base_mass))-cumulative.begin();
            Entry e=front[j];
            if(!finish(e,depth)){++bill[REJECTED];continue;}
            ++bill[ACCEPTED];
            if(used<capacity)emit(e);
        }
    }
};
}

extern "C" int infix_conditional(int style,int n,const int* x,const int* lengths,const int* y,
                                 int k,int *out,int64_t *bill,uint64_t *masses) {
    if(style<0 || style>2 || n<1 || n>32 || k<1 || k>8192)return -1;
    fill(bill,bill+NSTATS,0);
    Conditional solver(style,n,x,lengths,y,k,out,bill);
    solver.run();
    masses[0]=uint64_t(solver.unary_mass);masses[1]=uint64_t(solver.unary_mass>>64);
    masses[2]=uint64_t(solver.base_mass);masses[3]=uint64_t(solver.base_mass>>64);
    return solver.used;
}

extern "C" void infix_predict(int count,const int *models,int n,const int* x,const int *lengths,
                              int8_t *pred) {
    for(int i=0;i<count;++i) {
        Key codes;
        copy(models+1,models+22,codes.begin());
        for(int t=0;t<n;++t)
            *pred++=score(codes,models[0],x+t*STRIDE,lengths[t]);
        models+=22;
    }
}
