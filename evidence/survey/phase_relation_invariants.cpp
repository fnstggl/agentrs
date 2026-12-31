// Unit tests of direct edge utilities and discrete updates. No acquisition.
#include "phase_relation.cpp"
#include <cassert>
#include <cstdio>

int main(){
    RNG rng{652719};
    int fixed[]={635,532,399,216,97,10,0};
    Graph g;
    for(int j=0;j<50;j++){g.sites.push_back(j);g.comp[j]=0;}
    Bits point;
    for(auto &v:point)v=rng.pick(2)?1:-1;
    Samples bag;
    for(int k=0;k<80;k++) {
        Bits sample=point;
        for(int i=50;i<N;i++)if(rng.pick(100)<i%100)sample[i]=-sample[i];
        bag.y.push_back(sample);
    }
    for(int law:{2,3}) {
        double bill[22]={};
        Projection p(g,law,bag,point,fixed,bill);
        auto v=p.fit();
        // Expected utility by direct averaging over all field draws.
        double quality=1.;
        for(auto [i,j,c]:geometry(law)){
            bool diff=change(v.v[i],v.v[j],v.tau[distance_bin(i,j)]);
            int errors=0;
            for(const auto &sample:bag.y)errors+=diff!=(sample[i]!=sample[j]);
            quality-=errors*c/(bag.y.size()*N);
        }
        assert(abs(quality-bill[7])<1.e-10);
        Feature other=p.prior;
        for(int i=50;i<N;i++)other.v[i]=rng.pick(61)-30;
        for(int j=0;j<20;j++){
            int id=50+rng.pick(N-50);
            Feature choice=other;
            p.site(choice,id);
            double selected=p.score(choice);
            for(int z=-30;z<=30;z++){
                choice.v[id]=z;
                assert(p.score(choice)<=selected+1.e-9);
            }
        }
        p.thresholds(other);
        double selected=p.score(other);
        for(int t=0;t<=900;t++){
            // A threshold affects only its own distance bin.
            double difference[BINS]={};
            for(auto e:p.terms){
                int a=other.v[e.i],b=other.v[e.j];
                difference[e.d]+=e.gain*(int(change(a,b,t))-int(change(a,b,other.tau[e.d])));
            }
            for(double v:difference)assert(v<=1.e-9);
        }
        printf("Law %d, projection expectation %.8f, coordinate checks passed, threshold gain %.8f\n",
               law,quality,selected/N);
    }
}
