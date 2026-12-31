// Exhaust all reachable strict orders on six elements. Recompute each
// transition by adding the edge and running a separate Floyd closure.
#include "rival.cpp"
#include <cassert>
#include <iostream>
#include <unordered_set>
std::uint64_t reference(std::uint64_t bits,int a,int b,bool change){
    unsigned reach[6];
    for(int j=0;j<6;++j)reach[j]=(bits>>(8*j))&63;
    if(change)for(auto &row:reach)row&=~(1u<<a);
    reach[a]|=1u<<b;
    for(int via=0;via<6;++via)
        for(auto &row:reach)if(row>>via&1)row|=reach[via];
    std::uint64_t result=0;
    for(int j=0;j<6;++j){
        assert(!(reach[j]>>j&1));
        result|=std::uint64_t(reach[j])<<(8*j);
    }
    return result;
}
int main(){
    std::vector<std::uint64_t> states{0};
    std::unordered_set<std::uint64_t> seen{0};
    long long conflicting=0;
    std::uint64_t diagonal[64]{};
    for(unsigned i=0;i<64;i++)for(int j=0;j<6;++j)
        if(i&(1<<j))diagonal[i]|=std::uint64_t(1)<<(9*j);
    for(unsigned i=0;i<states.size();++i){
        auto r=states[i];
        int j=0;
        for(int a=0;a<6;++a)for(int b=0;b<6;++b)if(a!=b){
            bool clash=(r>>(8*b+a))&1;
            auto direct=r,updated=r;
            assert(insert<false>(direct,Arc(j))==clash);
            assert(insert<true>(updated,Arc(j))==clash);
            auto expected=reference(r,a,b,clash);
            assert((updated&~diagonal[63])==expected&&direct==(clash?r:expected));
            for(auto tag:diagonal){
                auto p=r|tag,q=p;
                assert(insert<false>(p,Arc(j))==clash);
                assert(insert<true>(q,Arc(j))==clash);
                assert(p==((clash?r:expected)|tag));
                auto next=tag|(std::uint64_t(clash)<<(9*a));
                assert(q==(expected|next));
            }
            if(!clash&&seen.insert(direct).second)states.push_back(direct);
            ++j;
            conflicting+=clash;
        }
    }
    assert(states.size()==130023);
    std::cout<<"states "<<states.size()<<" mode transitions "<<60*states.size()
             <<" conflicting edits per mode "<<conflicting<<"\n";
}
