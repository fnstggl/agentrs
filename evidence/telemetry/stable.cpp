// Later cold solver. Includes the immutable buyer and unseeded search.
#include "rival.cpp"
namespace {
struct Replay {
    int count=0,records=0;
    int additions[2]{};
    double scale[2]{};
    bool changed=false;

    void run(Belief& base,Tape& tape,RNG& rng,const int* x,const int* y){
        // Regenerate the actual buy-time decision distributions from
        // shorter histories. No access to the original buyer process.
        vector<Graph> seeds=base.leaders;
        seeds.push_back(base.map_fit);
        vector<int> lengths={tape.n/2,3*tape.n/4,tape.n-1};
        int previous=1;
        for(int n:lengths)if(n>previous&&n<tape.n){
            previous=n;
            Tape early(n,x,y,tape.w);
            RNG stream(127833017ULL+17*n);
            U old[2]={tape.w.local[0],tape.w.local[1]};
            Belief prefix(early,stream,true);
            for(int i=0;i<2;i++)tape.w.local[i]+=old[i];
            count++;records+=n;
            seeds.insert(seeds.end(),prefix.leaders.begin(),prefix.leaders.end());
            seeds.push_back(prefix.map_fit);
            seeds.push_back(prefix.frequent);
        }
        const double prior=log(.2)-tape.t.log_count;
        Cloud census[2];
        for(int mode=0;mode<2;mode++){
            map<Bits,double> seen;
            vector<Atom> queue;
            for(auto graph:seeds)if(graph.posted==mode&&graph.active.size()==16){
                if(seen.find(graph.active)!=seen.end())continue;
                double ll=tape.at(graph).score;
                seen[graph.active]=ll;
                queue.push_back({graph,ll});
            }
            sort(queue.begin(),queue.end(),[](const Atom& a,const Atom& b){
                return a.ll!=b.ll?a.ll>b.ll:a.graph<b.graph;
            });
            vector<Bits> used;
            int runs=0;
            for(auto seed:queue){
                Bits h=seed.graph.active;
                bool near=false;
                for(auto q:used)if(__builtin_popcountll(q.a^h.a)+__builtin_popcountll(q.b^h.b)<4)near=true;
                if(near)continue;
                double v=seed.ll;
                for(int i=0;i<6;i++){
                    used.push_back(h);
                    Bits best=h;
                    for(int a=0;a<N;a++)if(h.has(a))for(int b=0;b<N;b++)if(!h.has(b)){
                        Bits proposal=h;
                        proposal.toggle(a);proposal.set(b);
                        tape.w.search[mode]++;
                        double val=tape.at({bool(mode),proposal}).score;
                        if(val>v+1.e-12){best=proposal;v=val;}
                        seen[proposal]=val;
                    }
                    if(best==h)break;
                    h=best;
                }
                if(++runs>=4)break;
            }
            additions[mode]=seen.size();
            for(auto entry:seen){
                Atom a={{bool(mode),entry.first},entry.second+prior};
                census[mode].add(a);
                if(a.ll>base.log_peak+1.e-12){
                    base.map_fit=a.graph;
                    base.log_peak=a.ll;
                }
            }
            const auto& est=base.estimates[mode];
            scale[mode]=max(0.,census[mode].z-(log(.2)+max(est.smc,est.lower)));
        }
        // Each new support is a separate lower bound, not extra mass to
        // sum with possibly overlapping old supports. Replace a class only
        // on strictly larger evidence than its entire previous estimate.
        if(max(scale[0],scale[1])<1.e-8)return;
        changed=true;
        vector<Particle> atoms;
        vector<double> cdf;
        double normal=0;
        for(auto& p:base.reps)if(p.g.active.size()==1||scale[p.g.posted]<1.e-8){
            atoms.push_back(p);
            normal+=1./base.reps.size();
            cdf.push_back(normal);
        }
        for(int i=0;i<2;i++)if(scale[i]>=1.e-8){
            double ratio=base.masses[2+i]*exp(scale[i]);
            for(auto& a:census[i].final){
                auto& f=tape.at(a.graph);
                atoms.push_back({a.graph,f.low,f.high});
                normal+=ratio*exp(a.ll-census[i].z);
                cdf.push_back(normal);
            }
        }
        size_t j=0;
        for(size_t k=0;k<base.reps.size();k++){
            double u=(k+rng.u())*normal/base.reps.size();
            while(j+1<cdf.size()&&cdf[j]<=u)j++;
            base.reps[k]=atoms[j];
        }
    }
};
string stable_run(int n,const int* x,const int* y,bool project){
    Work w;
    Tape tape(n,x,y,w);
    RNG rng(127833017ULL+17*n);
    Belief posterior(tape,rng,false);
    Graph old=posterior.map_fit;
    Replay check;
    check.run(posterior,tape,rng,x,y);
    ostringstream out;
    out<<setprecision(17)<<"{\"queries\":"<<n<<",\"bank\":"<<posterior.reps.size()
       <<",\"prefixes\":"<<check.count<<",\"prefix_records\":"<<check.records
       <<",\"replaced\":"<<(check.changed?"true":"false")<<",\"tested\":";
    emit(out,check.additions);
    out<<",\"gain_log_evidence\":";emit(out,check.scale);
    out<<",\"initial_mode_mass\":";emit(out,posterior.masses);
    out<<",\"initial_map\":";emit_graph(out,old);
    out<<",\"map\":";emit_graph(out,posterior.map_fit);
    out<<",\"max_log_joint\":"<<posterior.log_peak;
    int classes[4]{};
    for(auto& a:posterior.reps)classes[a.g.active.size()==1?!a.g.active.has(0):2+a.g.posted]++;
    out<<",\"counts\":";emit(out,classes);
    if(project){
        Project q(tape,posterior);
        out<<",\"project\":";emit_graph(out,q.fit(posterior));
        out<<",\"distance\":"<<q.selected<<",\"map_distance\":"<<q.base
           <<",\"finalists\":"<<q.finalists;
    }
    common(out,w);out<<"}";
    return out.str();
}
}
extern "C" int telem_stable(int n,const int* x,const int* y,int project,char* dst,int capacity){
    if(n<2||n>32)return -1;
    for(int i=0;i<8*n;i++)if(x[i]<0||x[i]>65535||y[i]<0||y[i]>1)return -1;
    try{
        string s=stable_run(n,x,y,project!=0);
        if(int(s.size())+1>capacity)return -2;
        memcpy(dst,s.c_str(),s.size()+1);
    }catch(...){return -3;}
    return 0;
}
