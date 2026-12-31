#define PAIR_TEST
#include "pair_bound.cpp"
#include <tuple>

extern "C" void fit_repeat(const int *answers,int n,int *out){
    Tape t;
    for(int j=0;j<n;++j)copy_n(answers+12*j,12,t.pattern[j]);
    Prediction p=cold(t,n);
    out[0]=p.key;out[1]=p.sign;out[2]=p.undo;
    copy_n(p.b.begin(),14,out+3);
}

extern "C" int test_pairs(){
    mt19937_64 rng(77886598);
    for(int i=0;i<128;++i){
        Measure m;
        vector<tuple<int,int,int>> labels;
        if(!i)labels={{2,2,1},{2,-2,1}};
        else for(int j=0;j<21;++j){
            int x=uniform_int_distribution<int>(-8,8)(rng);
            int y=uniform_int_distribution<int>(-8,8)(rng);
            labels.emplace_back(x,y,uniform_int_distribution<int>(1,32)(rng));
        }
        for(auto [x,y,p]:labels)m.add(p,x,y);
        double single=1e9,paired=1e9;
        for(int a=-8;a<=8;++a)for(int b=-8;b<=8;++b){
            double independent=0,shared=0;
            for(auto [x,y,p]:labels){
                independent+=p*(min(abs(x-a),abs(x+a))+min(abs(y-b),abs(y+b)));
                shared+=p*min(abs(x-a)+abs(y-b),abs(x+a)+abs(y+b));
            }
            single=min(single,independent);
            paired=min(paired,shared);
        }
        auto r=m.minimum();
        if(abs(r.first-single/(32*m.sum))>1e-12)return 1;
        if(abs(r.second-paired/(32*m.sum))>1e-12)return 2;
        if(i==0&&(r.second!=.0625||r.first!=0))return 3;
    }
    return 0;
}

extern "C" int test_conditioning(){
    mt19937_64 rng(97879234);
    for(int j=0;j<128;++j){
        Beta b{};
        b[1]=(j%4<2)?-2:2;
        for(int k=2;k<14;++k)b[k]=digit[uniform_int_distribution<int>(0,3)(rng)];
        bool undo=j%2;
        auto t=purchase(rng,b,undo,32);
        auto p=law(t,undo,16);
        Prefix f[2];
        for(auto &h:f)h.draw(rng,undo,b,cold(t));
        Grant g;
        g.learn(f,b,p);
        int n=1<<(2*g.m);
        double sum=accumulate(g.weight,g.weight+n,0.);
        double direct[4096]{};
        for(int i=0;i<n;++i){
            Beta v=b;
            for(int r=0;r<g.m;++r)v[g.active[r]]=digit[(i>>(2*r))&3];
            double q=1;
            for(int k=0;k<16;++k){
                vector<int> held;
                int d=k==1?-1:1;
                for(int y:t.pattern[k]){
                    int z=accumulate(held.begin(),held.end(),0)+(held.empty()?0:held.back());
                    q*=(10+d*y*z)/10.;
                    if(y>0){
                        if(held.size()==3)held.erase(held.begin());
                        held.push_back(d*v[type(k)]);
                    }else if(undo&&!held.empty())held.pop_back();
                }
            }
            for(auto &h:f)for(int k=0;k<h.tick;++k){
                auto &z=h.step[k];
                int level=inner_product(v.begin(),v.end(),z.type,0);
                q*=(10+z.obs*level)/10.;
            }
            direct[i]=q;
        }
        double norm=accumulate(direct,direct+n,0.);
        for(int i=0;i<n;++i)if(abs(direct[i]/norm-g.weight[i]/sum)>1e-10)return 1;
        auto a=g.distribution(f).minimum();
        for(int k=16;k<32;++k)for(auto &x:t.pattern[k])x=-x;
        Grant other;
        other.learn(f,b,law(t,undo,16));
        if(a!=other.distribution(f).minimum())return 2;
        // Change every granted-out active truth value, leaving observations untouched.
        for(int r=0;r<g.m;++r)b[g.active[r]]=-b[g.active[r]];
        for(auto &h:f)for(int k=0;k<=h.tick;++k)
            h.step[k].truth=inner_product(b.begin(),b.end(),h.step[k].type,0);
        Grant changed;
        changed.learn(f,b,p);
        if(a!=changed.distribution(f).minimum())return 3;
    }
    return 0;
}
