// Expose just the submitted belief generator, before any candidate is scored.
// No recorded answer beyond the prefix and no solver-reported head or forecast.
#include "rival.cpp"
extern "C" int copy_belief(int n, const int* x, const int* y, int* buffer, int capacity) {
    if(n<2 || n>=32 || capacity!=448*18)return -1;
    Work work;
    Tape tape(n,x,y,work);
    RNG random(127833017ULL+17*n);
    Belief belief(tape,random,true);
    if(belief.reps.size()!=448)return -2;
    for(const auto& particle:belief.reps) {
        const auto& g=particle.g;
        const int k=g.active.size();
        if(k!=1 && k!=16)return -3;
        buffer[0]=int(g.posted);
        buffer[1]=k;
        int index=2;
        for(int e=0;e<120;++e) if(g.active.has(e))buffer[index++]=tape.t.edge[e];
        if(index!=k+2)return -4;
        std::sort(buffer+2,buffer+index);
        buffer+=18;
    }
    return 0;
}
