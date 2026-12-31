// Keep the evaluated rank method available and reuse its operations verbatim.
#include "rival.cpp"
namespace {
struct Aid {
    const double* score;
    double strength;
    bool taper;
    Bits moves=0,changed=0,trials=0,invalid=0;
    int example[6]{};
    double delta=0;
    int first_role=0,top=0,unguided=0;
    double first_probability=0,original_probability=0;
    double total(const Program& p)const{
        if(!p.mode)return 0;
        double overall=0;
        for(int i=0;i<N;i++){
            int a=p.e[i];
            for(int j=0;j<i;j++){
                int b=p.e[j];
                if(geo.a[a]==geo.a[b]||geo.a[a]==geo.b[b]||geo.b[a]==geo.a[b]||geo.b[a]==geo.b[b])
                    overall+=score[i*N+j];
            }
        }
        return 2*overall/N;
    }
    void output(ostream& out,const Pool& pool){
        const string alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrs";
        out<<"\"first_offer\":["<<first_role<<','<<top<<','<<unguided<<','
           <<first_probability<<','<<original_probability<<"],\"moves\":"<<moves
           <<",\"different\":"<<changed<<",\"trials\":"<<trials
           <<",\"invalid\":"<<invalid<<",\"largest\":"<<delta<<",\"example\":[";
        for(int i=0;i<6;i++){if(i)out<<',';out<<example[i];}
        out<<"],\"bank\":[";
        int index=0;
        for(const Program& p:pool.saved){
            if(index++)out<<',';
            out<<'['<<p.mode<<','<<p.energy<<','<<p.violations<<",\"";
            for(int v:p.e)out<<alphabet[v];
            out<<"\"]";
        }
        out<<']';
    }
};
struct Proposal : Search{
    Aid& aid;
    Proposal(Pool& p,int m,Config f,Aid& h): Search(p,m,f),aid(h){}
    template<bool fill> void prior(int role,Row& e,const array<double,1024>& expval,int& energy,int k){
        alignas(64) short costs[48];
        problem.candidates<fill>(e,role,costs);
        int old=e[role],original=costs[old],best=original;
        double slots[10]{};
        for(int j=0;j<N;j++)if(j!=role){
            int p=e[j];
            costs[p]=10000;
            double w=aid.score[role*N+j];
            slots[geo.a[p]]+=w;slots[geo.b[p]]+=w;
        }
        for(int j=0;j<D;j++)best=min(best,int(costs[j]));
        double scale=aid.strength*(aid.taper?1.-double(k)/(cfg.passes-1):1.);
        array<double,D> p,q;
        double z=0,t=0;
        for(int j=0;j<D;j++){
            int b=costs[j]-best;
            t+=q[j]=b>=1024?0:expval[b];
            z+=p[j]=q[j]*exp(scale*(slots[geo.a[j]]+slots[geo.b[j]]));
        }
        if(!aid.moves){
            aid.first_role=role+1;
            aid.top=int(max_element(p.begin(),p.end())-p.begin());
            aid.unguided=int(max_element(q.begin(),q.end())-q.begin());
            aid.first_probability=p[aid.top]/z;
            aid.original_probability=q[aid.top]/t;
        }
        double dice=r.u(),u=dice*z,v=dice*t;
        int chosen=old,base=old;
        for(int j=0;j<D;j++)if((u-=p[j])<0){chosen=j;break;}
        for(int j=0;j<D;j++)if((v-=q[j])<0){base=j;break;}
        aid.moves++;
        if(chosen!=base){
            aid.changed++;
            double gain=p[chosen]/z-q[chosen]/t;
            if(gain>aid.delta){
                aid.delta=gain;
                aid.example[0]=int(aid.moves);aid.example[1]=role+1;aid.example[2]=old;
                aid.example[3]=base;aid.example[4]=chosen;aid.example[5]=k;
            }
        }
        meter.slots+=D-N+1;
        if(chosen!=old)meter.relocations++;
        energy+=costs[chosen]-original;
        e[role]=chosen;
    }
    template<bool fill>void guided(){
        Row order;
        iota(order.begin(),order.end(),0);
        vector<Row> elite;
        vector<array<double,1024>> schedules(cfg.passes);
        for(int i=0;i<cfg.passes;i++){
            double heat=1.45*pow(.048,(i+.5)/cfg.passes);
            for(int j=0;j<1024;j++)schedules[i][j]=exp(-j/heat);
        }
        for(int round=0;round<cfg.paths;round++){
            meter.paths++;
            Row e=random();
            bool restart=!elite.empty()&&(round%3==2);
            if(restart){
                e=elite[r.ix(int(elite.size()))];
                for(int j=0;j<3;j++)perturb(e);
            }
            int value=problem.value<fill>(e);
            int best=value;
            Row top=e;
            pool.add(e,rule,value);
            for(int k=restart?cfg.passes/3:0;k<cfg.passes;k++){
                auto& weights=schedules[k];
                meter.sweeps++;
                r.permute(order,N);
                for(int role:order){
                    prior<fill>(role,e,weights,value,k);
                    if(value<best){top=e;best=value;}
                    if(value==0)pool.add(e,rule,0);
                }
                for(int j=0;j<cfg.flips;j++){
                    Row candidate=e;
                    aid.trials++;
                    if(!perturb(candidate)){aid.invalid++;continue;}
                    meter.mutations++;
                    int t=problem.value<fill>(candidate);
                    if(t<=value||r.u()<weights[min(1023,t-value)]){
                        e=candidate;value=t;meter.accepted++;
                        if(t<best){top=e;best=t;}
                    }
                }
                if(k>=cfg.passes/2&&k%3==0)pool.add(e,rule,value);
            }
            if(value!=problem.value<fill>(e))throw logic_error("guided rank difference");
            pool.add(e,rule,value);pool.add(top,rule,best);
            if(best==pool.best)elite.push_back(top);
        }
    }
};
struct Factory:Solver{
    using Solver::Solver;
    void search(Aid& aid){
        Row known;
        for(int j=0;j<N;j++)known[j]=j%10;
        if(!d.error({known,Single},meter))pool.add(known,Single,0),modulo=true;
        if(d.possible[Single]){
            Singles solve(d,rng,meter,20000);
            Row v;
            for(int j=0;j<128&&solve.remain>0;j++){
                if(!solve.solve(solve.initial,v))break;
                meter.leaves++;
                pool.add(v,Single,0);
            }
            if(solve.remain<=0)meter.caps++;
        }
        if(pool.best!=0||d.n<8){
            if(d.possible[Reserve])Proposal(pool,Reserve,config,aid).guided<false>();
            if(d.possible[Fill])Proposal(pool,Fill,config,aid).guided<true>();
        }
        if(pool.saved.empty()){
            fallback=true;
            pool.add(known,Single,d.error({known,Single},meter));
        }
        pool.trim(72);
    }
    string result(Aid& aid){
        search(aid);
        int main=representative(),alt=0;
        auto& bank=pool.saved;
        if(!modulo){
            double top=aid.total(bank[0]);
            for(int j=1;j<int(bank.size())&&bank[j].energy==pool.best;j++){
                double v=aid.total(bank[j]);
                if(v>top){top=v;alt=j;}
            }
        }
        ostringstream out;
        out<<setprecision(17)<<"{\"chosen\":";
        serialize(out,bank[main]);
        out<<",\"ranked\":";serialize(out,bank[alt]);
        out<<",\"work\":{\"main\":"<<main<<",\"alt\":"<<alt<<",\"best\":"<<pool.best
           <<",\"fits\":"<<pool.seen.size()<<",\"modulo\":"<<int(modulo)<<",\"fallback\":"<<int(fallback)
           <<",\"tape\":"<<rng.z<<",\"search\":{"<<meter.report()<<"},";
        aid.output(out,pool);
        out<<"}}";
        return out.str();
    }
};
}
extern "C" int guide(int n,const int* x,const int* y,const double* values,double strength,
                     int taper,int paths,int passes,int flips,char* text,int length){
    try{
        if(n<2||n>32||paths<1||passes<2||flips<0||strength<0||strength>1)return 1;
        for(int i=0;i<n*W;i++)if(x[i]<0||x[i]>24||y[i]<0||y[i]>1)return 2;
        for(int i=0;i<N*N;i++)if(!isfinite(values[i])||abs(values[i])>2.51)return 3;
        Aid t{values,strength,bool(taper)};
        Factory f(n,x,y,false,{paths,passes,flips});
        auto s=f.result(t);
        if(int(s.size())>=length)return 4;
        copy(s.begin(),s.end(),text);text[s.size()]=0;
        return 0;
    }catch(const exception& e){
        snprintf(text,length,"%s",e.what());
        return 5;
    }
}
