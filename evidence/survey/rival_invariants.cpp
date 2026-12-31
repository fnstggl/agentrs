// Test-only translation unit for the native conventional method. Build by itself.
#include "rival.cpp"
#include <cassert>
#include <cstdio>
#include <tuple>

static void displacement(int law) {
    // Independently propagate (last direction, displacement) probabilities.
    Real expected{},estimated{};
    for(double stay:{0.,.75}) {
        map<pair<int,int>,double> state;
        for(int d=0;d<4;d++)state[{d,step(0,d)}]+=.25;
        for(int t=1;t<=24;t++){
            map<pair<int,int>,double> next;
            for(auto [pair,p]:state) {
                int prev=pair.first,h=pair.second;
                expected[h]+=p/48.;
                for(int d=0;d<4;d++){
                    int old=law==2?step(0,prev):(prev==d?h:0);
                    next[{d,step(old,d)}]+=p*((1-stay)/4+stay*(prev==d));
                }
            }
            state.swap(next);
        }
    }
    for(auto [i,j,w]:geometry(law))if(!i) {
        estimated[j]+=w*.5;
        estimated[cell(-(j%24),-(j/24))]+=w*.5;
    }
    for(int j=1;j<N;j++)assert(abs(expected[j]-estimated[j])<1.e-12);
}

int main(){
    displacement(2); displacement(3);
    GP gp;RNG rng{131439};Work w;
    assert(abs(gp.covariance[0][0]-1)<1.e-12);
    for(int j=0;j<N;j++)assert(abs(gp.covariance[0][j]-gp.covariance[j][0])<1.e-12);
    Graph g;
    g.sites={0,2};g.groups={{0},{2}};
    g.comp[0]=0;g.comp[2]=1;g.phase[0]=1;g.phase[2]=1;
    Orienter o{gp,g,rng,w};
    vector<vector<int>> chosen;
    o.filter(15000,15000,chosen);
    double phase=0;
    for(auto &v:chosen)phase+=v[0]*v[1];
    phase/=chosen.size();
    auto arcsine=[&](int i,int j){return (2/PI)*asin(gp.covariance[i][j]);};
    assert(abs(phase-arcsine(0,2))<.04);
    Harmonic h{gp,g,rng,w};
    vector<Bits> samples;
    h.simulate({1,-1},32,4096,samples);
    // Sign symmetry gives E[sign j | sign 0 positive, sign 2 negative] exactly.
    double worst=0;
    for(int j:{1,3,7,22,23,24,25,26,48,49}) {
        double mean=0;
        for(auto &v:samples) {
            assert(v[0]==1 && v[2]==-1);
            mean+=v[j];
        }
        mean/=samples.size();
        double analytic=(arcsine(j,0)-arcsine(j,2))/(1.-arcsine(0,2));
        worst=max(worst,abs(mean-analytic));
    }
    printf("Orientation error %.6f, maximum conditional sign error %.6f\n",abs(phase-arcsine(0,2)),worst);
    assert(worst<.08 && w.n[HITCAP]==0 && w.n[RESET]==0);
}
