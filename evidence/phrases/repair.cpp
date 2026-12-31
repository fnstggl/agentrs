// Change pairs of free bits only. Each accepted move keeps the row sum at twelve.
#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
#include <vector>
using namespace std;

namespace {
struct Predicate {
    int idx[3];
    int mask;
    int loss(const uint8_t *w)const{
        int bits=0;
        for(int j=0;j<3;++j) if(idx[j]<576) bits|=int(w[idx[j]])<<j;
        return 1-((mask>>bits)&1);
    }
};
}

extern "C" int repair(int count,uint8_t* samples,int n,const int *vars,const int *mask,
                      const int8_t *fixed,int limit,uint32_t seed,int *bill) {
    if(count<1||count>4096||n<0||n>896||limit<0||limit>1000)return 1;
    array<vector<int>,576> use;
    vector<Predicate> tests(n);
    for(int j=0;j<n;++j){
        tests[j].mask=mask[j];
        if(mask[j]<1 || mask[j]>255)return 2;
        for(int d=0;d<3;++d){
            int k=vars[3*j+d];
            if(k<0||k>576)return 3;
            tests[j].idx[d]=k;
            if(k!=576&&(use[k].empty()||use[k].back()!=j))use[k].push_back(j);
        }
    }
    for(int k=0;k<count;++k){
        mt19937 rng(seed+173u*k);
        uint8_t* record=samples+576*k;
        array<uint8_t,576> values;
        copy(record,record+576,values.begin());
        auto w=values.data();
        for(int h=0;h<576;++h)if(w[h]>1||(fixed[h]>=0&&w[h]!=fixed[h]))return 4;
        vector<int> misses;
        int best=n+1,checks=0,moves=0,attempts=0,up=0;
        int* work=bill+6*k;
        for(int step=0;step<=limit;++step){
            misses.clear();
            for(int j=0;j<n;++j)if(tests[j].loss(w))misses.push_back(j);
            checks+=n;
            int loss=int(misses.size());
            if(step==0)work[0]=loss;
            if(loss<best){
                best=loss;
                copy(w,w+576,record);
            }
            if(!loss||step==limit)break;
            int broken=misses[rng()%loss];
            int left=-1,right=-1,lo=n+1,ties=0;
            auto &t=tests[broken];
            for(int i=0;i<3;++i){
                int a=t.idx[i];
                if(a==576||fixed[a]>=0||find(t.idx,t.idx+i,a)!=t.idx+i)continue;
                for(int b=a/24*24;b<a/24*24+24;++b){
                    if(fixed[b]>=0||w[b]==w[a])continue;
                    // When both are in this predicate, test each unordered flip only once.
                    if(b<a && find(t.idx,t.idx+3,b)!=t.idx+3)continue;
                    ++attempts;
                    auto touched=[&](){
                        int u=0;
                        for(int j:use[a]){u+=tests[j].loss(w);++checks;}
                        for(int j:use[b])if(!binary_search(use[a].begin(),use[a].end(),j)){
                            u+=tests[j].loss(w);
                            ++checks;
                        }
                        return u;
                    };
                    int v=loss-touched();
                    swap(w[a],w[b]);
                    v+=touched();
                    swap(w[a],w[b]);
                    if(v<lo){lo=v;ties=0;}
                    if(v==lo && rng()%unsigned(++ties)==0){left=a;right=b;}
                }
            }
            if(left<0)break;
            if(lo>loss && rng()%8)continue;
            swap(w[left],w[right]);
            ++moves;
            up+=int(lo>loss);
        }
        work[1]=best;work[2]=checks;work[3]=attempts;work[4]=moves;work[5]=up;
    }
    return 0;
}
