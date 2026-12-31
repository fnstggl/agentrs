// Re-evaluate the same eight distance features after binding approval slots.
#include "mass.cpp"

extern "C" int receiver_bound(int n, const int* rows,int* totals) {
    try {
        if(n<1 || n>8192)return 1;
        std::vector<Model> samples;
        for(int j=0;j<n;j++) {
            Model m{rows[3*j],rows[3*j+1],rows[3*j+2]};
            if(m.mode<0 || m.mode>1 || m.a<0 || m.a>=G || m.d<0 || m.d>=G)return 2;
            samples.push_back(m);
        }
        std::fill(totals,totals+8*n,0);
        distances(3,samples,totals);
        return 0;
    } catch(...) {return 3;}
}
