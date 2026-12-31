// Fixed-budget search over disjoint majorities of order statistics.
// A partial interpretation marginalizes each observation separately.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <queue>
#include <set>
#include <vector>
#ifdef __AVX512VBMI__
#include <immintrin.h>
#endif
namespace {
using namespace std;
using Bits=uint64_t;
using Byte=uint8_t;
using UInt=uint32_t;
constexpr int T=128,D=6*33;
constexpr double odds=133.;
double choose(int n,int k){
    if(n<k||k<0)return 0;
    double b=1;
    k=min(k,n-k);
    for(int i=1;i<=k;i++)b=b*(n+1-i)/i;
    return b;
}
struct Cdf {
    // count[a][i] = assignments of i marked slots to h future groups
    // in which a groups have marked majorities.
    double p[6][33]{};
    int occupied=0;
    Cdf(int groups,int width,int done){
        const int n=32-width*done,need=groups/2+1;
        occupied=done;
        double count[6][16]{};
        count[0][0]=1.;
        for(int h=0;h<groups-done;h++)
            for(int a=h;a>=0;a--)
                for(int i=h*width;i>=0;i--)
                    for(int k=width;k>0;k--)
                        count[a+(k>width/2)][i+k]+=count[a][i]*choose(width,k);
        for(int a=0;a<=done;a++)for(int i=0;i<=n;i++){
            double z=0;
            for(int wins=0;wins<=groups-done;wins++)if(a+wins>=need)
                for(int k=0;k<=(groups-done)*width;k++)
                    z+=count[wins][k]*choose(32-width*groups,i-k);
            p[a][i]=z/choose(n,i);
        }
    }
};
struct Likelihood{
    Byte value[D][D]{};
    explicit Likelihood(const Cdf&side){
        for(int l=0;l<(side.occupied+1)*33;l++)
            for(int h=0;h<(side.occupied+1)*33;h++){
                double f=max(0.,1.-side.p[l/33][l%33]-side.p[h/33][h%33]);
                value[l][h]=Byte(lround(255.*log1p((odds-1)*f)/log(odds)));
            }
    }
};
struct Group{
    UInt members=0;
    Bits low[2]{},high[2]{};
};
struct Stage{
    array<int,5> ids{};
    UInt used=0;
    int score=0;
    bool operator<(const Stage&a)const{return score>a.score||(score==a.score&&ids<a.ids);}
};
struct Keep{
    priority_queue<Stage> beam;
    set<array<int,5>> seen;
    int depth,capacity,floor=-1;
    Bits *bill;
    Keep(int d,int b,Bits*meter):depth(d),capacity(b),bill(meter){}
    void offer(const Stage&base,int j,UInt mask,int value){
        // Keep the first distinct survivors at the boundary.
        if(value<=floor)return;
        Stage t=base;t.score=value;t.used|=mask;
        int pos=depth-1;
        while(pos&&t.ids[pos-1]>j){t.ids[pos]=t.ids[pos-1];pos--;}
        t.ids[pos]=j;
        if(!seen.insert(t.ids).second){bill[8]++;return;}
        if(int(beam.size())>=capacity){seen.erase(beam.top().ids);beam.pop();}
        beam.push(t);
        if(int(beam.size())>=capacity)floor=beam.top().score;
        bill[9]++;
    }
    vector<Stage> list(){
        vector<Stage> rows;
        while(!beam.empty()){rows.push_back(beam.top());beam.pop();}
        reverse(rows.begin(),rows.end());
        return rows;
    }
};
template<int K,int W>struct Inverse{
    static constexpr int number=W==3?4960:201376;
    int n;
    Bits* bill;
    vector<Group> catalog;
    UInt lt[T]{},gt[T]{};
    vector<Byte> features;
    alignas(64) Byte menu[T][64];
    struct Summary{
        int l[T]{},h[T]{},below[T]{},above[T]{};
    };
    Inverse(int orders,const int*x,const int*y,int reverse,Bits*log):
        n(4*(orders-2)),bill(log),catalog(number),features(((number+63)/64)*64*n){
        for(int i=0;i<n;i++){
            int target=y[i+8];if(reverse)target=7-target;
            for(int j=0;j<32;j++){
                int v=x[(2+i/4)*35+31+i%4-j];
                if(v<target)lt[i]|=1U<<j;
                if(v>target)gt[i]|=1U<<j;
            }
        }
        // Increasing fixed-cardinality masks, including masks with bit 31.
        UInt b=(1U<<W)-1;
        for(int j=0;j<number;j++){
            Group&g=catalog[j];g.members=b;
            for(int i=0;i<n;i++){
                int l=__builtin_popcount(b & lt[i]),h=__builtin_popcount(b & gt[i]);
                if(l>W/2)g.low[i/64]|=1ULL<<(i%64);
                if(h>W/2)g.high[i/64]|=1ULL<<(i%64);
                features[((j/64)*n+i)*64+j%64]=Byte(l*(W+1)+h);
            }
            UInt z=b&-b,r=b+z;
            b=r+(((r^b)/z)>>2);
        }
        bill[0]+=number;
    }
    Summary prefix(const Stage&p,int done){
        Summary s;
        for(int i=0;i<n;i++){
            s.l[i]=__builtin_popcount(lt[i]&~p.used);
            s.h[i]=__builtin_popcount(gt[i]&~p.used);
            for(int a=0;a<done;a++){
                auto&g=catalog[p.ids[a]];
                s.below[i]+=(g.low[i/64]>>(i%64))&1;
                s.above[i]+=(g.high[i/64]>>(i%64))&1;
            }
        }
        return s;
    }
    void partial(const Stage&p,Keep&out,const Likelihood&table){
        auto s=prefix(p,out.depth-1);
        for(int i=0;i<n;i++){
            for(int l=0;l<=W;l++)for(int h=0;h<=W-l;h++){
                int a=max(s.l[i]-l,0)+33*(s.below[i]+(l>W/2));
                int b=max(s.h[i]-h,0)+33*(s.above[i]+(h>W/2));
                menu[i][l*(W+1)+h]=table.value[a][b];
            }
        }
        bill[1]++;
        bill[2]+=number;
        for(int start=0;start<number;start+=64){
            const Byte*f=features.data()+start*n;
            alignas(64) uint16_t vals[64]{};
#ifdef __AVX512VBMI__
            __m512i lo=_mm512_setzero_si512(),hi=lo;
            for(int i=0;i<n;i++){
                auto key=_mm512_loadu_si512(f+64*i);
                auto increments=_mm512_permutexvar_epi8(key,_mm512_load_si512(menu[i]));
                lo=_mm512_add_epi16(lo,_mm512_and_si512(increments,_mm512_set1_epi16(255)));
                hi=_mm512_add_epi16(hi,_mm512_srli_epi16(increments,8));
            }
            _mm512_store_si512(vals,lo);_mm512_store_si512(vals+32,hi);
#else
            for(int i=0;i<n;i++)for(int j=0;j<64;j++)
                vals[j/2+32*(j%2)]+=menu[i][f[64*i+j]];
#endif
            for(int j=0;j<64&&start+j<number;j++){
                UInt bits=catalog[start+j].members;
                if(bits&p.used){bill[3]++;continue;}
                int v=vals[j/2+32*(j%2)];
                if(v>out.floor)out.offer(p,start+j,bits,v);
            }
        }
    }
    void finish(const Stage&p,Keep&out){
        bill[4]++;
        auto s=prefix(p,K-1);
        Bits low[2]{},high[2]{};
        int impossible=0;
        for(int i=0;i<n;i++){
            if(max(s.above[i],s.below[i])>K/2){impossible++;continue;}
            if(s.above[i]==K/2)high[i/64]|=1ULL<<(i%64);
            if(s.below[i]==K/2)low[i/64]|=1ULL<<(i%64);
        }
        if(n-impossible<=out.floor){bill[5]++;return;}
        bill[6]+=number;
        for(int j=0;j<number;j++){
            auto&g=catalog[j];
            if(p.used&g.members){bill[7]++;continue;}
            int good=n-impossible;
            good-=__builtin_popcountll((g.high[0]&high[0])|(g.low[0]&low[0]));
            if(good<=out.floor)continue;
            if(n>64)good-=__builtin_popcountll((g.high[1]&high[1])|(g.low[1]&low[1]));
            if(good>out.floor)out.offer(p,j,g.members,good);
        }
    }
    int run(const int*widths,int*output){
        vector<Stage> current(1);
        for(int d=1;d<K;d++){
            Keep top(d,widths[d-1],bill);
            Likelihood table(Cdf(K,W,d));
            for(auto&part:current)partial(part,top,table);
            current=top.list();
            bill[10+d-1]=current.size();
        }
        Keep end(K,widths[K-1],bill);
        for(auto&part:current)finish(part,end);
        current=end.list();
        bill[10+K-1]=current.size();
        for(auto&s:current){
            *output++=s.score;
            for(int j=0;j<K;j++){
                UInt mask=catalog[s.ids[j]].members;
                while(mask){*output++=__builtin_ctz(mask);mask&=mask-1;}
            }
        }
        return int(current.size());
    }
};
}
extern "C" int beam(int count,const int*x,const int*y,int sign,int law,const int*widths,
                     int*answers,uint64_t*meter){
    if(law==3)return Inverse<3,5>(count,x,y,sign,meter).run(widths,answers);
    return Inverse<5,3>(count,x,y,sign,meter).run(widths,answers);
}
