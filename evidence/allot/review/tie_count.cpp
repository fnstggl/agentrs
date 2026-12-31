// Count sorted residual absolute values certifying one-dimensional tie nullspaces.
#include <array>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {
using Word = std::uint64_t;
using Reach = std::array<Word, 8>;
std::vector<int> legal;
std::array<Word,65> tested{}, good{};
bool covered(Word w) {
    return (w & 1) &&
           (w & 0xaaaaaaaaaaaaaaaaULL) && (w & 0x4444444444444444ULL) &&
           (w & 0x1010101010101010ULL) && (w & 0x0100010001000100ULL) &&
           (w & 0x0001000000010000ULL) && (w & 0x0000000100000000ULL);
}
void visit(int depth,int first,int next,int total,const Reach &hit){
    for(int k=next;k+8-depth<=int(legal.size());++k){
        const int x=legal[k], at=depth==0?x:first;
        if(depth==7){
            ++tested[at];
            if((total+x)%2)continue;
            int m=(total+x)/2;
            int u=m/64,s=m%64;
            // Form only the relevant words of the final subset update.
            auto add=[&](int j){
                Word w=hit[j]|(hit[j]<<x);
                if(j) w|=hit[j-1]>>(64-x);
                return w;
            };
            Word w=add(u)>>s;
            if(s)w|=add(u+1)<<(64-s);
            good[at]+=covered(w);
        } else {
            Reach result{};
            for(int j=0;j<8;++j){
                result[j]=hit[j]|(hit[j]<<x);
                if(j)result[j]|=hit[j-1]>>(64-x);
            }
            visit(depth+1,at,k+1,total+x,result);
        }
    }
}
}

int main(){
    for(int x=1;x<64;++x)if(x&(x-1)) legal.push_back(x);
    visit(0,0,0,0,Reach{1});
    for(int i:legal)if(tested[i])std::cout<<i<<" "<<tested[i]<<" "<<good[i]<<"\n";
}
