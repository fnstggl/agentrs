// Native, single-threaded bitset operators for the half-period challenger.
#include <array>
#include <cstdint>
#include <algorithm>
#include <vector>

namespace {
using M=uint32_t;
using U=uint64_t;
using B=uint8_t;
constexpr int MAXS=1<<20;
constexpr int MAXQ=2048;
constexpr U PLACEMENT_CAP=250000000;
inline int pc(M m){return __builtin_popcount(m);}
inline int pc64(U m){return __builtin_popcountll(m);}
inline M lsb(M m){return m&-m;}

template<class T> inline T shift(T a,int pos){
    // Low bit of each byte is column zero.
    constexpr T ones=~T(0)/255u;
    const int s=8*(pos/8), b=pos%8;
    const T mask=ones*((1u<<b)-1);
    if(s)a=T((a<<s)|(a>>(8*sizeof(T)-s)));
    if(b)a=T(((a<<b)&~mask)|((a>>(8-b))&mask));
    return a;
}
inline int neg(int t){return ((-t)&7)|((-(t&24))&24);}
inline M low(U r){return M(r);}
inline M high(U r){return M(r>>32);}
inline U pack(M m,M h){return m|(U(h)<<32);}

int project(U r,int coat,int t,int s){
    const M o=low(r),u=shift(o,t),v=shift(o,s);
    int n=pc(o|u|v);
    if(coat==2){
        const M d=high(r);
        n+=pc(d|shift(d,t)|shift(d,s)|(o&u)|((o|u)&v));
    }
    return 2*n;
}
template<int coat> inline int print(U shape,const B* word){
    U a=shape,b=0;
    a=shift(a,word[1]);
    for(int j=2;j<=word[0];j++){
        U t=shift(shape,word[j]);
        if constexpr(coat==2)b|=a&t;
        a|=t;
    }
    return pc64(a)+(coat==2 ? pc64(b):0);
}

struct Index {
    const int n,coat,m;
    const B* rows;
    U* out;
    U* work;
    bool capped=false;
    // Each row encodes (t,s,F or m). Double uses s=0 in this static list.
    M bins[32]{};
    int goal[32]{},offset[32]{};
    U seen=0, random=0x790d2f63ULL;

    void emit(M mask,M dup){
        ++work[4];
        // Row zero is a maximal eight-bit necklace. Break ties among
        // all translations with this same first byte identically.
        U x=pack(mask,dup);
        for(int shift_id=1;shift_id<32;++shift_id){
            M t=shift(mask,shift_id);
            if((t&255)!=(mask&255))continue;
            if(t>mask || (t==mask && shift(dup,shift_id)>dup))return;
        }
        if(seen<MAXS)out[seen]=x;
        else{
            random^=random<<13;random^=random>>7;random^=random<<17;
            U j=random%(seen+1);
            if(j<MAXS)out[j]=x;
        }
        ++seen;
    }
    void choose(M occupied,M possible,int rem,M dup){
        while(possible && !capped){
            const M bit=lsb(possible);
            possible-=bit;
            if(rem>1){
                if(pc(possible)<rem-1)break;
                choose(occupied,possible,rem-1,dup|bit);
            }else{
                if(++work[2]>PLACEMENT_CAP){capped=true;return;}
                M d=dup|bit;
                int j=0;
                for(;j<m;++j){
                    ++work[3];
                    if(pc(d&bins[j])!=goal[j])break;
                }
                if(j==m)emit(occupied,d);
            }
        }
    }
    inline void consider(M z){
        ++work[0];
        if(coat==1){
            for(int i=0;i<m;++i){
                ++work[1];
                const B* x=rows+3*i;
                if(2*pc(z|shift(z,x[0])|shift(z,x[1]))!=x[2])return;
            }
            emit(z,0);
            return;
        }
        M possible=z;
        const int k=17-n;
        for(int i=0;i<m;++i){
            ++work[1];
            M x=shift(z,offset[i]);
            int b=rows[3*i+2]-pc(z&x);
            if(b<0||b>k)return;
            if(!k)continue;
            if(!b)possible&=~x;
            if(b==k)possible&=x;
            if(pc(possible)<k)return;
            bins[i]=x;
            goal[i]=b;
        }
        if(!k)emit(z,0);
        else choose(z,possible,k,0);
    }
    void solve(){
        for(int i=0;i<m;i++)offset[i]=neg(rows[i*3]);
        int necklace[256]{};
        for(int r=0;r<256;++r)
            for(int j=0;j<8;++j)
                necklace[r]=std::max(necklace[r],((r<<j)|(r>>(8-j)))&255);
        for(int base=0;base<256 && !capped;++base){
            if(necklace[base]!=base)continue;
            std::vector<int> choices;
            std::array<std::vector<int>,9> last;
            for(int i=0;i<256;++i)if(necklace[i]<=base){
                choices.push_back(i);
                last[pc(i)].push_back(i);
            }
            const int residual=n-pc(base);
            for(int r:choices){
                for(int s:choices){
                    int count=residual-pc(r)-pc(s);
                    if(count<0 || count>8)continue;
                    M prefix=base|(M(r)<<8)|(M(s)<<16);
                    for(int t:last[count]){
                        consider(prefix|(M(t)<<24));
                        if(capped)return;
                    }
                }
            }
        }
    }
};

M spread(M bits,M sites){
    M out=0;
    while(bits){
        M b=lsb(sites);
        if(bits&1)out|=b;
        bits>>=1;
        sites-=b;
    }
    return out;
}
std::vector<M> subsets(int n){
    std::vector<M> v;
    for(M i=0;i<(1u<<n);++i)if(pc(i)==17-n)v.push_back(i);
    return v;
}
U orient(M o,M d,M j){
    M hs=o^d;
    M upper=spread(j,hs^lsb(hs));
    return pack(o^upper,d|upper);
}
}

extern "C" int quotient_search(int n,int coat,int m,const B* rows,U* out,U* work){
    if(n<9||n>17||coat<1||coat>2||m<1||m>32)return -1;
    for(int i=0;i<m;i++){
        if(rows[3*i]>=32||rows[3*i+1]>=32||(coat==2 && rows[3*i+1]))return -1;
    }
    Index search{n,coat,m,rows,out,work};
    search.solve();
    work[5]=search.seen;
    return search.capped ? -2 : int(std::min(U(MAXS),search.seen));
}
extern "C" int quotient_project(int n,int coat,const U* input,int m,const B* pairs,B* out){
    if(n<1||n>MAXS||m<1||m>MAXQ||coat<1||coat>2)return -1;
    for(int i=0;i<2*m;i++)if(pairs[i]>=32)return -1;
    for(int i=0;i<m;i++)for(int j=0;j<n;j++)
        out[n*i+j]=project(input[j],coat,pairs[i*2],pairs[i*2+1]);
    return 0;
}
extern "C" int quotient_lift(int n,int coat,U x,U* out){
    if(n<9||n>17||coat<1||coat>2||pc(low(x))!=n)return -1;
    M o=low(x);
    std::vector<M> d;
    if(coat==1){
        for(M sub:subsets(n))d.push_back(spread(sub,o));
    }else{
        if((high(x)&o)!=high(x)||pc(high(x))!=17-n)return -1;
        d.push_back(high(x));
    }
    int count=0;
    const M bound=1u<<(2*n-18);
    for(M v:d)for(M j=0;j<bound;++j)
        out[count++]=orient(o,v,j);
    return count;
}
extern "C" int quotient_sample(int n,int coat,int m,const U* source,const M* ranks,U* out){
    if(n<9||n>17||coat<1||coat>2||m<1||m>MAXS)return -1;
    const M bound=1u<<(2*n-18);
    const auto v=coat==1 ? subsets(n):std::vector<M>{0};
    for(int j=0;j<m;++j){
        U r=source[j];
        M o=low(r),i=ranks[j];
        if(pc(o)!=n||i/bound>=v.size())return -1;
        M d=coat==1 ? spread(v[i/bound],o):high(r);
        if((d&o)!=d||pc(d)!=17-n)return -1;
        out[j]=orient(o,d,i%bound);
    }
    return 0;
}
extern "C" int quotient_counts(int n,int coat,const U* input,int m,const B* words,B* out){
    if(n<1||n>MAXS||m<1||m>MAXQ||coat<1||coat>2)return -1;
    for(int i=0;i<m;++i){
        auto w=words+13*i;
        if(w[0]<1||w[0]>12)return -1;
        for(int k=1;k<=w[0];++k)if(w[k]>=64)return -1;
        if(coat==1)for(int j=0;j<n;++j)out[n*i+j]=print<1>(input[j],w);
        else for(int j=0;j<n;++j)out[n*i+j]=print<2>(input[j],w);
    }
    return 0;
}
