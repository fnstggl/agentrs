// Differential tests on arbitrary public-form prefixes and rank tuples.
#include "challenge.cpp"
#include <iostream>
#include <cassert>

namespace {
Design place(Design g,int role,int voter,int pos){
    auto& a=g.o[voter]; auto source=a;
    int j=1;
    for(int i=1;i<=N;i++){
        if(i==pos)a[i]=role;
        else{
            if(source[j]==role)j++;
            a[i]=source[j++];
        }
    }
    return g;
}
Design brute_draw(Data& d,Design original,int role,Stream& r,bool joint){
    int a=r.pick(original.size()),b=joint?(a+1+r.pick(2))%3:-1;
    vector<double> ll;
    vector<Design> states;
    for(int i=1;i<=N;i++){
        auto u=place(original,role,a,i);
        for(int j=1;j<=(joint?N:1);j++){
            auto v=joint?place(u,role,b,j):u;
            states.push_back(v);
            ll.push_back(d.assess(v).ll);
        }
    }
    double hi=*max_element(ll.begin(),ll.end());
    vector<double> sums;
    double total=0;
    for(double v:ll)sums.push_back(total+=exp(v-hi));
    return states.at(upper_bound(sums.begin(),sums.end(),r.u()*total)-sums.begin());
}
} // anonymous

int main(){
    Stream r(34253322831ULL);
    int x[32*9],y[32*8];for(auto& v:x)v=r.pick(D);for(auto& v:y)v=r.pick(2);
    Data d(32,x,y);
    vector<Posterior::Rep> points;
    Meter m;
    for(int k=0;k<17;k++){
        Design g(1+k%3);
        for(int j=0;j<g.size();j++)r.permute(g.o[j],N);
        points.emplace_back(g,d.assess(g));
        assert(same_behavior(lift(g),g));
    }
    Objective q(d,m,points);
    int losses=0,updates=0;
    double biggest=0;
    for(int mode:{1,2,3}){
        auto g=points[mode-1].g;
        for(int j=1;j<=N;j++)for(int voter=0;voter<g.size();voter++){
            auto score=q.losses(g,voter,j);
            for(int pos=1;pos<=N;pos++){
                auto v=place(g,j,voter,pos);
                double z=q.direct(v,search_words);
                assert(abs(score[pos]-z)<2e-12);
                biggest=max(biggest,abs(score[pos]-z));
                losses++;
            }
        }
        for(int j=1;j<=N;j++)for(int t=0;t<8;t++){
            bool joint=(mode!=1&&t%2==1);
            auto copy=r;
            auto expected=brute_draw(d,g,j,copy,joint);
            refresh(d,m,r,g,j,joint);
            assert(g.o==expected.o);
            assert(copy.r==r.r);
            updates++;
        }
    }
    cout<<"slot losses "<<losses<<", max difference "<<biggest
        <<", sampled conditionals "<<updates<<'\n';
}
