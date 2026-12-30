// Internal kernel for factor.py. All indices and arrays validated by caller.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
namespace {
using Id=std::uint16_t;
using Byte=std::uint8_t;
using Bits=std::uint64_t;
struct Condition {
    int input,n,x[3],sense[3]; // sense = 0 forward, 1 reverse, 2 load
    Byte ok[256];
};
struct Checker {
    const Byte *moves;
    const Id *inverse;
    int control;
    std::int64_t *cost;
    Id id[3]{};
    bool pass(const std::vector<Condition> &terms) {
        for(const auto &q:terms){
            int mask=q.input;
            ++cost[4];
            cost[5]+=q.n;
            for(int j=0;j<q.n;++j) {
                int p=id[q.x[j]],r=q.sense[j];
                if(r==1 || (r==2 && ((mask>>control)&1))) p=inverse[p];
                mask=moves[p*256+mask];
            }
            if(!q.ok[mask]) return false;
        }
        return true;
    }
};
}
// Return 0 when fully exhausted, 1 on budget, 2 on output cap.
extern "C" int shuttle_join(const Byte* moves,const Id* inverse,const int* rows,
                           const int* plan,const Id* options,int* out,std::int64_t* cost){
    const int n=plan[0],mode=plan[1],special=plan[2],ctrl=plan[3];
    const int* src=plan+4;
    const int *len=plan+8;
    const int budget=plan[11],cap=plan[12];
    Checker judge{moves,inverse,ctrl,cost};
    std::vector<Condition> factors[8];
    for(int i=0;i<n;++i) {
        const int* row=rows+i*7; // mask, four letters, bits three and four
        for(int m:{2,3}){
            Condition q{};
            q.input=row[0];q.n=m;
            int keys=0;
            bool latch=false;
            for(int j=0;j<m;++j){
                int x=row[j+1];
                keys|=1<<x;
                q.x[j]=x;
                q.sense[j]=x==special?(mode==2?2:int(latch)):0;
                latch^=(x==ctrl);
            }
            const int x=row[m+1];
            for(int mask=0;mask<256;++mask){
                bool r=x==special && (mode==1?latch:((mask>>ctrl)&1));
                int j=r?src[3]:src[x];
                q.ok[mask]=((mask>>j)&1)==row[m+3];
            }
            factors[keys].push_back(q);
        }
    }
    std::array<std::vector<Id>,3> domain;
    for(int x=0;x<3;++x) {
        for(int i=0;i<len[x];++i){
            if(cost[0]>=budget) return 1;
            ++cost[0]; ++cost[1];
            judge.id[x]=options[i];
            if(judge.pass(factors[1<<x])) domain[x].push_back(options[i]);
        }
        if(domain[x].empty())return 0;
        options+=len[x];
    }
    std::array<int,3> rank={0,1,2};
    std::stable_sort(rank.begin(),rank.end(),[&](int a,int b){return domain[a].size()<domain[b].size();});
    int a=rank[0],b=rank[1],c=rank[2];
    auto &A=domain[a], &B=domain[b], &C=domain[c];
    const int L=(int(C.size())+63)/64;
    std::vector<Bits> for_first(L),for_second(B.size()*L);
    std::vector<bool> ready(B.size());
    auto prepare=[&](int x, Bits* dst){
        const auto &terms=factors[(1<<x)|(1<<c)];
        std::fill(dst,dst+L,~Bits(0));
        if(C.size()%64) dst[L-1]=(Bits(1)<<(C.size()%64))-1;
        if(terms.empty()) return true;
        for(unsigned z=0;z<C.size();++z){
            if(cost[0]>=budget)return false;
            ++cost[0];++cost[2];
            judge.id[c]=C[z];
            if(!judge.pass(terms))dst[z/64]&=~(Bits(1)<<(z%64));
        }
        return true;
    };
    for(auto left:A){
        judge.id[a]=left;
        bool active=false;
        for(unsigned y=0;y<B.size();++y){
            if(cost[0]>=budget)return 1;
            ++cost[0];++cost[2];
            judge.id[b]=B[y];
            if(!judge.pass(factors[(1<<a)|(1<<b)])) continue;
            if(!active) {
                if(!prepare(a,for_first.data())) return 1;
                if(std::all_of(for_first.begin(),for_first.end(),[](Bits x){return x==0;}))break;
                active=true;
            }
            Bits* right=for_second.data()+y*L;
            if(!ready[y]) {
                if(!prepare(b,right))return 1;
                ready[y]=true;
            }
            for(int k=0;k<L;++k) {
                ++cost[7];
                Bits ok=for_first[k]&right[k];
                while(ok) {
                    int j=64*k+__builtin_ctzll(ok);
                    ok&=ok-1;
                    if(cost[0]>=budget)return 1;
                    ++cost[0];++cost[3];
                    judge.id[c]=C[j];
                    if(judge.pass(factors[7])){
                        for(int d=0;d<3;++d)*out++=judge.id[d];
                        if(++cost[6]>=cap)return 2;
                    }
                }
            }
        }
    }
    return 0;
}
