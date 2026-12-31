// Native disjoint count fixtures. Build as one translation unit, never link this into the solver.
#include "rival.cpp"
#include <cassert>
#include <cstdio>

L explicit_count(const Fixed& f) {
    L total=0;
    for(U C=0; C<=ALL; ++C) if(pop(C)==12) {
        L ways=1;
        for(int i=0;i<4 && ways;++i) {
            U must_add=f.pos[i]&~C;
            U must_del=f.neg[i]&C;
            if(pop(must_add)>1 || pop(must_del)>1) { ways=0; break; }
            // Count actual choices from the base and its complement.
            U remove=must_del ? must_del : C&~f.pos[i];
            U add=must_add ? must_add : (ALL^C)&~f.neg[i];
            ways*=pop(remove)*pop(add);
        }
        total+=ways;
    }
    return total;
}

int main() {
    Meter m; Limits lim{clock()+10*CLOCKS_PER_SEC,50000000,50000000,50000000};
    for(int scenario=0;scenario<5;scenario++) {
        Fixed f;
        for(int i=0;i<4;i++){
            U base=(1u<<12)-1;
            if(scenario==1) { f.pos[i]=base; f.neg[i]=ALL^base; }
            if(scenario>=2) {
                U jobs=(base^(1u<<i))|(1u<<(i+12));
                U known=(ALL>>(scenario==2?3:12))<<i;
                f.pos[i]=jobs&known;
                f.neg[i]=(~jobs)&known&ALL;
            }
        }
        if(scenario==4) { f.pos[0]=0; f.neg[0]=0xfffu; }
        DP d(f,m,lim); d.reset(15);
        L answer=d.count(0,12,0);
        assert(answer==explicit_count(f));
        if(scenario==0)assert(answer==2704156ull*144*144*144*144);
        if(scenario==1)assert(answer==144);
        if(scenario==4)assert(!answer);
        if(answer) {
            RNG r;
            for(int j=0;j<128;j++) {
                Matrix a={};
                d.sample(r,a);
                for(int k=0;k<4;k++) {
                    assert(pop(a[k])==12);
                    assert(!(f.neg[k]&a[k]));
                    assert((f.pos[k]&a[k])==f.pos[k]);
                    assert(pop(a[k]^a[0])<=4);
                }
            }
        }
        printf("%d %llu\n",scenario,(unsigned long long)answer);
    }
}
