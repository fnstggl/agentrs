// Synthetic test of whether sharing placement and tie streams changes a library.
#include <algorithm>
#include <array>
#include <iostream>
#include <random>
#include <set>
using Sites = std::array<int,8>;
using Random = std::mt19937_64;
int square(int a){return a*a;}
int dist(int a,int b){return square(a/16-b/16)+square(a%16-b%16);}
Sites layout(Random& stream){
    Sites sites{};
    for(int i=1;i<8;){
        int q=stream()%256;
        bool ok=dist(q,0)>=16;
        for(int j=1;j<i;j++)ok &= dist(q,sites[j])>=9;
        if(ok)sites[i++]=q;
    }
    std::sort(sites.begin(),sites.end());
    return sites;
}
int owner(Sites const& s,int q){
    return int(std::min_element(s.begin(),s.end(),[&](int a,int b){
        return dist(a,q)<dist(b,q);
    })-s.begin());
}
void print(Sites const& s){
    std::cout<<"[";
    for(int j=0;j<8;j++)std::cout<<(j?",":"")<<s[j];
    std::cout<<"]";
}
int main(){
    Random generator(13827);
    Sites a=layout(generator),b=layout(generator);
    Random tie=generator;
    auto extra=tie()%8;
    Sites c=layout(generator),d=layout(tie);
    if(c==d)return 1;
    for(int i=1;i<256;i++){
        if(owner(a,i)!=0||owner(b,i)==0)continue;
        std::cout<<"{\"seed\":13827,\"q\":"<<i<<",\"first\":";
        print(a);
        std::cout<<",\"second\":";
        print(b);
        std::cout<<",\"tie_draw\":"<<extra<<",\"after_tie\":";
        print(d);
        std::cout<<",\"after_strict\":";
        print(c);
        std::cout<<"}\n";
        return 0;
    }
    return 2;
}
