// Exact comparison by direct indexing of the twelve ordered distinct endpoint pairs.
// Separate representation. Count full support first, with no implicit truncation.
#include <array>
#include <cstdint>
#include <vector>
#include <algorithm>
using byte_t=uint8_t;
using Number=uint32_t;
using Code=uint64_t;
constexpr int height=9;
constexpr Number power(int k){return k<=0?1:6*power(k-1);}
constexpr Number radix(int k){return k<=0?1:12*radix(k-1);}
constexpr int split=6;
constexpr int rows=13;
using State=std::array<byte_t,rows>;
using Rule=std::array<std::array<byte_t,12>,rows>;
using Group=std::array<Rule,6>;
inline int pair_id(int a,int b){return 3*a+b-(b>a);}

template<int begin,int end>
inline Number reduce(const State &s){
    if constexpr(begin==end)return 0;
    else return s[begin]+12*reduce<begin+1,end>(s);
}

template<int level,bool inv,class Visit>
void fold(const Group&step,const State&s,Number word,Visit &visit){
    if constexpr(level==height)visit(reduce<0,split>(s),reduce<split,rows>(s),word);
    else for(Number a=0;a<6;a++){
        State next{};
        for(int i=0;i<rows;i++) next[i]=step[a][i][s[i]];
        const Number w=inv ? word+a*power(level) : 6*word+a;
        fold<level+1,inv>(step,next,w,visit);
    }
}

extern "C" int support(const byte_t*pages,const byte_t*goals,int n,Number limit,
                       Code*words,Number*counts,Code*checks){
    if(n<1 || n>5 || !limit)return -1;
    Group forwards{},backwards{};
    for(int i=0;i<rows;i++)for(int a=0;a<6;a++){
        const auto p=pages+24*i+4*a;
        for(int first=0;first<4;first++)for(int second=0;second<4;second++)if(first!=second){
            if(p[first]>=4||p[second]>=4||p[first]==p[second])return -2;
            int u=pair_id(first,second),v=pair_id(p[first],p[second]);
            forwards[a][i][u]=v;
            backwards[a][i][v]=u;
        }
    }
    // Count and lay down a single dense index by the first six public trials.
    // The remaining seven digits are compared directly in that bucket.
    std::vector<Number> index(radix(split)+1);
    std::vector<Code> halves(power(height));
    auto histogram=[&](Number bucket,Number,Number){++index[bucket+1];};
    fold<0,false>(forwards,State{},0,histogram);
    for(Number j=0;j<radix(split);j++)index[j+1]+=index[j];
    if(index.back()!=power(height))return -3;
    auto cursor=index;
    auto put=[&](Number bucket,Number rest,Number w){
        halves[cursor[bucket]++]=(Code(rest)<<32)|w;
    };
    fold<0,false>(forwards,State{},0,put);
    for(int q=0;q<n;q++){
        State target{};
        for(int j=0;j<rows;j++){
            const byte_t* g=goals+2*(rows*q+j);
            if(g[0]>=4||g[1]>=4||g[0]==g[1])return -4;
            target[j]=pair_id(g[0],g[1]);
        }
        Number matches=0;
        Code scans=0;
        auto test=[&](Number bucket,Number rest,Number w){
            const Number stop=index[bucket+1];
            for(Number j=index[bucket];j<stop;j++) {
                ++scans;
                if(Number(halves[j]>>32)==rest){
                    if(matches<limit)words[q*limit+matches]=Code(Number(halves[j]))*power(height)+w;
                    ++matches;
                }
            }
        };
        fold<0,true>(backwards,target,0,test);
        if(matches>=limit)return -5;
        counts[q]=matches;
        checks[q]=scans;
    }
    return 0;
}
