// Independent two-term conditional support and pairwise Hamming reader.
#include <algorithm>
#include <array>
#include <bitset>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace {
using namespace std;
constexpr int G=3360, K=64;
using Slice=bitset<256>;
using Group=bitset<G>;

struct Symbols {
    array<Slice,G> code;
    array<Group,256> column;
    array<int,256> reverse,replacement;
    bool good=true;

    Symbols(){
        vector<pair<int,Slice>> parts;
        array<array<int,8>,256> features;
        mt19937_64 context(18896350);
        for(int x=0;x<256;++x){
            int p=(x%32)^24,q=x/32;
            features[x]={((p^q)&16)==0,((p^q)&8)==0,(p&4)!=0,(q&4)!=0,
                         (p&2)!=0,(q&2)!=0,p&1,q&1};
            reverse[x]=(p%8)*32+((~(p^q))&24)+(q%8);
            replacement[x]=q*32+int(context()%32);
        }
        for(int i=0;i<8;++i)for(int a:{0,1})
        for(int j=i+1;j<8;++j)for(int b:{0,1}){
            Slice truth;
            for(int x=0;x<256;++x) truth[x]=features[x][i]==a && features[x][j]==b;
            parts.emplace_back((1<<i)|(1<<j),truth);
        }
        int g=0;
        for(int i=0;i<112;++i)for(int j=i+1;j<112;++j){
            if(parts[i].first&parts[j].first) continue;
            if(g==G){good=false;return;}
            code[g]=parts[i].second|parts[j].second;
            good&=code[g].count()==112;
            for(int x=0;x<256;++x) column[x][g]=code[g][x];
            ++g;
        }
        good&=g==G;
    }

    bool fork(int x,int z,int m,const Slice& a,const Slice& d) const {
        if(a[x]) return !a[reverse[z]];
        if(!d[x] || !a[z]) return false;
        return m==0 || d[z];
    }
};

struct Bin {int a,mode,key,start;};
struct Pair {Group need,allowed[2];};

int calculate(const Symbols& s,int seed,const int* queries,const int* bits,
              int* stats,int* picks,int* distances,unsigned char* future){
    if(!s.good) return 1;
    Group active;
    active.set();
    int work=0,checks=0;
    array<Pair,8> restrictions;
    for(int i=0;i<14;++i){
        int c=queries[i],v=bits[i];
        if(i<6){
            active &= v?s.column[c]:~s.column[c];
            ++work;
            continue;
        }
        int x=c/32-8,z=x/32*32+c%32;
        auto a=s.column[x],b=s.column[z],u=s.column[s.reverse[z]];
        auto& r=restrictions[i-6];
        r.need=(~a)&b;
        // The work receipt scans each still viable approval in both modes.
        checks+=2*int(active.count());
        work+=2*int((active&r.need).count());
        active&=r.need | (v?(a&~u):((a&u)|(~a&~b)));
        r.allowed[0]=v?a:~a;
        r.allowed[1]=v?(a&b):~(a&b);
    }
    // Each surviving approval imposes a subset of eight equalities on D.
    // Memoize the eligibility bitmap for each possible subset and time rule.
    array<array<Group,2>,256> eligibility;
    bitset<256> existing;
    vector<Bin> bins;
    int count[2]{};
    for(int a=0;a<G;++a)if(active[a]){
        int key=0;
        for(int j=0;j<8;++j) key+=int(restrictions[j].need[a])<<j;
        if(!existing[key]){
            for(int m=0;m<2;++m){
                auto& choices=eligibility[key][m];
                choices.set();
                for(int j=0;j<8;++j) if(key&(1<<j)) choices&=restrictions[j].allowed[m];
            }
            existing.set(key);
        }
        for(int m=0;m<2;++m){
            int n=int(eligibility[key][m].count());
            if(n){
                bins.push_back({a,m,key,count[0]+count[1]});
                count[m]+=n;
            }
        }
    }
    int n=count[0]+count[1];
    if(n==0) return 2;
    stats[0]=count[0]; stats[1]=count[1]; stats[2]=int(bins.size());
    stats[3]=work*((G+63)/64); stats[4]=checks+K*14; stats[5]=0;
    mt19937_64 generator(seed);
    const uint64_t tail=uint64_t((__uint128_t(1)<<64)%n);
    array<array<Slice,8>,K> traces;
    fill(distances,distances+8*K,0);
    for(int j=0;j<K;++j){
        uint64_t u;
        do {u=generator(); ++stats[5];} while(u<tail);
        int rank=int(u%n);
        auto it=bins.begin();
        while(it+1!=bins.end() && (it+1)->start<=rank)++it;
        int m=it->mode;
        const auto& choices=eligibility[it->key][m];
        int left=rank-it->start,id=0;
        while(id<G && !(choices[id] && !left--))++id;
        if(id==G)return 3;
        picks[j*3]=m;
        picks[j*3+1]=it->a;
        picks[j*3+2]=id;
        const auto &a=s.code[it->a],&d=s.code[id];
        for(int k=0;k<30;++k){
            int c=queries[k],x=c/32-8;
            bool value=c<256?a[c]:s.fork(x,x/32*32+c%32,m,a,d);
            if(k<14){
                if(value!=bits[k])return 4;
            }else future[j*16+k-14]=value;
        }
        auto& t=traces[j];
        t[0]=a; t[1]=d; t[2]=d&~a;
        t[3]=m?(d&a):a;
        t[4]=m?(d&~a):~a;
        if(m)t[5].set();
        for(int x=0;x<256;++x){
            t[6][x]=s.fork(x,x^31,m,a,d);
            t[7][x]=s.fork(x,s.replacement[x],m,a,d);
        }
        // Each unordered pair contributes its Hamming count once to each end.
        for(int k=0;k<j;++k)for(int f=0;f<8;++f){
            int v=int((traces[k][f]^t[f]).count());
            distances[j*8+f]+=v;
            distances[k*8+f]+=v;
        }
    }
    return 0;
}
}

extern "C" int outlook_check(int seed,const int* codes,const int* bits,
                             int* stats,int* picks,int* d,unsigned char* test){
    static const Symbols forms;
    for(int i=0;i<30;++i){
        bool direct=i<6 || (i>=14 && i<22);
        if(codes[i]<0 || codes[i]>=8448 || (codes[i]<256)!=direct)return 5;
        if(i<14 && bits[i]!=0 && bits[i]!=1)return 6;
    }
    return calculate(forms,seed,codes,bits,stats,picks,d,test);
}
