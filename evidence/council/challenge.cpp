// Cold extension for latent rankings. Compile this translation unit alone.
#include "rival.cpp"
namespace {
constexpr int search_words=768, total_words=2304;
constexpr double tol=1e-12;
constexpr U slot_seed=419119089133ULL, menu_seed=421119091877ULL, order_seed=422121109881ULL;
struct Meter {
    U slot_steps=0, double_steps=0, slots=0, distinct=0, flips=0, policies=0;
    U endpoints=0, predictive_frames=0, search_frames=0, final_frames=0;
    U starts=0, sweeps=0, coordinates=0, moves=0, slot_losses=0, switches=0;
    U starts_scored=0, finalists=0;
};
bool draw_left(double lhs,double rhs,Stream& stream){
    double m=max(lhs,rhs),a=exp(lhs-m),b=exp(rhs-m);
    return stream.u()*(a+b)<a;
}
// A slot is the one-based position of the selected role in the new ballot.
array<Mask,D> lower(const Order& order,int role){
    array<Mask,D> l{};
    int at=1; Mask m=1;
    l[1]=1;
    for(int i=1;i<=N;i++)if(order[i]!=role){
        m|=Mask(1)<<order[i]; l[++at]=m;
    }
    return l;
}
void replace_role(Rule& f,int x,Mask m){
    Mask changed=f.beats[x]^m;
    f.beats[x]=m;
    while(changed){
        int y=__builtin_ctz(changed);changed&=changed-1;
        f.beats[y]^=Mask(1)<<x;
    }
}
void refresh(Data& d,Meter& bill,Stream& r,Design& g,int role,bool joint){
    int a=r.pick(g.size()),b=(a+1+(joint?r.pick(2):0))%3,c=3-a-b;
    auto left=lower(g.o[a],role);
    array<Mask,D> right{};
    Mask third=0;
    if(g.size()==3){
        right=lower(g.o[b],role);
        third=lower(g.o[c],role)[ranks(g.o[c])[role]];
        if(!joint)right[1]=right[ranks(g.o[b])[role]];
    }
    // Within this block every other pair is fixed. Memoize by the row for
    // this role only, preserving multiplicity of all latent slot choices.
    Rule f(g);
    Mask key[1024]{};
    double val[1024],weights[N*N],peak=-1e300;
    int stride=joint?N:1, size=N*stride;
    for(int i=1,u=0;i<=N;i++)for(int j=1;j<=stride;j++,u++){
        Mask v=g.size()==1?left[i]:((left[i]&right[j])|((left[i]|right[j])&third));
        unsigned k=(v*2654435769u)>>22;
        while(key[k]&&key[k]!=v)k=(k+1)&1023;
        if(!key[k]){
            replace_role(f,role,v); key[k]=v;
            val[k]=d.at(d.index(f)).ll;
            d.w.scores[g.mode]++;bill.distinct++;
        }
        weights[u]=val[k];peak=max(peak,val[k]);
    }
    double total=0;
    for(int i=0;i<size;i++)total+=weights[i]=exp(weights[i]-peak);
    double t=r.u()*total;
    int pick=0;
    while(pick<size-1&&t>=weights[pick])t-=weights[pick++];
    insert_at(g.o[a],ranks(g.o[a])[role],1+pick/stride);
    if(joint)insert_at(g.o[b],ranks(g.o[b])[role],1+pick%stride);
    bill.slot_steps++;bill.double_steps+=joint;bill.slots+=size;
}
vector<Posterior::Rep> advance_cloud(Data& d,Posterior& p,Meter& bill){
    vector<Posterior::Rep> cloud;
    Stream r(slot_seed);
    for(size_t i=0;i<p.reps.size();i++){
        auto g=p.reps[i].g;
        for(int pass=0;pass<2;pass++){
            if(g.mode!=0){
                Order order=identity();r.permute(order,N);
                for(int j=1;j<=N;j++)
                    refresh(d,bill,r,g,order[j],g.size()==3&&i%4==0&&j==1);
                if(g.size()==3){
                    auto other=g;other.mode=5-g.mode;
                    double a=d.assess(g).ll,b=d.assess(other).ll;
                    if(!draw_left(a,b,r)){g=other;bill.flips++;}
                    bill.policies++;
                }
            }
            cloud.emplace_back(g,d.assess(g));bill.endpoints++;
        }
    }
    return cloud;
}
struct Summary {
    int yes=0;
    double mu=0;
    void delta(Mask oldcode,Mask newcode,const double* target){
        yes+=__builtin_popcount(newcode)-__builtin_popcount(oldcode);
        for(Mask z=oldcode^newcode;z;z&=z-1){
            int bit=__builtin_ctz(z);
            mu+=((newcode>>bit)&1)?target[bit]:-target[bit];
        }
    }
};
struct Objective {
    Data& d;
    Meter& bill;
    vector<Word> menu;
    vector<array<double,N>> mu;
    vector<int> together[D][D];
    double sum=0,ss=0;
    Objective(Data& d,Meter& w,const vector<Posterior::Rep>& cloud):
            d(d),bill(w),menu(total_words),mu(total_words){
        Stream r(menu_seed);
        for(int i=0;i<total_words;i++){
            auto order=identity();
            if(i&1)r.permute(order,N);
            Mask occurs=0;
            for(auto& item:menu[i]){
                item=order[1+r.pick((i&1)?6:N)];
                occurs|=Mask(1)<<item;
            }
            if(i<search_words){
                for(Mask a=occurs;a;a&=a-1)
                    for(Mask b=occurs;b;b&=b-1)
                        if(__builtin_ctz(a)!=__builtin_ctz(b))
                            together[__builtin_ctz(a)][__builtin_ctz(b)].push_back(i);
            }
            for(const auto& atom:cloud){
                Mask z=atom.rule.code(menu[i],N);
                for(int j=0;j<N;j++)mu[i][j]+=atom.head.p((z>>j)&1);
            }
            for(auto& v:mu[i]){
                v/=cloud.size();
                if(i<search_words){sum+=v;ss+=v*v;}
            }
        }
        bill.predictive_frames+=U(cloud.size())*total_words*N;
    }
    // Full replay, independent of the coordinate path.
    double direct(const Design& g,int n){
        auto head=d.assess(g); Rule f(g);double total=0;
        for(int i=0;i<n;i++){
            Mask z=f.code(menu[i],N);
            for(int j=0;j<N;j++){
                double e=head.p((z>>j)&1)-mu[i][j];
                total+=e*e;
            }
        }
        if(n==search_words){bill.search_frames+=n*N;bill.starts_scored++;}
        else{bill.final_frames+=n*N;bill.finalists++;}
        return total/(n*N);
    }
    double loss(const Summary& s,const Mean& h)const{
        int n=search_words*N;
        double a=h.off,b=h.on;
        return (ss+(n-s.yes)*a*a+s.yes*b*b-2*(a*(sum-s.mu)+b*s.mu))/n;
    }
    // Enumerate every slot, replaying a word only when it contains
    // both endpoints of an edge which just changed.
    array<double,D> losses(const Design& g,int voter,int x){
        auto trial=g;
        auto& o=trial.o[voter];
        insert_at(o,ranks(o)[x],1);
        Rule f(trial);
        Summary s;
        Mask codes[search_words];
        for(int i=0;i<search_words;i++){
            codes[i]=f.code(menu[i],N);
            s.delta(0,codes[i],mu[i].data());
        }
        array<double,D> values{};
        bill.search_frames+=search_words*N;
        values[1]=loss(s,d.assess(trial));bill.slot_losses++;
        for(int j=2;j<=N;j++){
            int y=o[j];
            swap(o[j-1],o[j]);
            auto next=Rule(trial);
            if(next.beats[x]==f.beats[x]){
                values[j]=values[j-1];continue;
            }
            f=next;
            const auto& ids=together[x][y];
            for(auto i:ids){
                Mask z=f.code(menu[i],N);
                s.delta(codes[i],z,mu[i].data());
                codes[i]=z;
            }
            bill.search_frames+=ids.size()*N;
            values[j]=loss(s,d.assess(trial));
            bill.slot_losses++;bill.switches++;
        }
        bill.coordinates++;
        return values;
    }
};
bool same_behavior(const Design& a,const Design& b){
    Rule x(a),y(b);
    return x.appeal==y.appeal&&equal(x.beats,x.beats+D,y.beats);
}
Design lift(Design g){
    if(g.size()==1){
        g.mode=2;g.o[1]=identity();g.o[2]=identity();
        reverse(g.o[2].begin()+1,g.o[2].end());
    }
    return g;
}
struct Search {
    Objective& objective;
    Meter& bill;
    vector<Projection::Rated> seeds;
    vector<Design> starts,finalists;
    Stream r{order_seed};
    Design selected;
    double base=0,best=0;
    int winner=0;
    Search(Objective& q,Meter& w):objective(q),bill(w){}
    void propose(const Design& g){
        seeds.push_back({g,objective.direct(g,search_words)});
    }
    void start(const Design& g){
        if(starts.size()==4)return;
        for(const auto& h:starts)if(same_behavior(g,h))return;
        starts.push_back(lift(g));bill.starts++;
    }
    void optimize(Design g){
        for(int pass=0;pass<2;pass++){
            Order voters=identity();r.permute(voters,3);
            bool changed=false;
            for(int k=1;k<=3;k++){
                int b=voters[k]-1;
                Order roles=identity();r.permute(roles,N);
                for(int h=1;h<=N;h++){
                    int x=roles[h],at=ranks(g.o[b])[x],to=at;
                    auto vals=objective.losses(g,b,x);
                    for(int j=1;j<=N;j++)if(vals[j]<vals[to]-tol)to=j;
                    if(at!=to){
                        insert_at(g.o[b],at,to);
                        changed=true;bill.moves++;
                    }
                }
            }
            finalists.push_back(g);bill.sweeps++;
            if(!changed)break;
        }
    }
    void run(Posterior& p,const Projection& anchor,const vector<Posterior::Rep>& cloud){
        propose(anchor.selected);
        for(const auto& a:p.mode)propose(a.g);
        for(int j=0;j<32;j++){
            propose(anchor.pool[j].g);
            propose(cloud[(2*j+1)*cloud.size()/64].g);
        }
        stable_sort(seeds.begin(),seeds.end(),[](const auto& a,const auto& b){
            return a.distance<b.distance;
        });
        start(seeds.front().g);
        for(bool a:{false,true})for(auto& s:seeds)if(a==s.g.appeal()){
            start(s.g);break;
        }
        for(auto& s:seeds)start(s.g);
        finalists.push_back(anchor.selected);
        for(auto& g:starts)finalists.push_back(g);
        for(auto& g:starts)optimize(g);
        selected=finalists.front();base=best=objective.direct(selected,total_words);
        for(size_t i=1;i<finalists.size();i++){
            double v=objective.direct(finalists[i],total_words);
            if(v<best-tol){selected=finalists[i];best=v;winner=i;}
        }
    }
};
string challenge_fit(int n,const int* x,const int* y){
    Data d(n,x,y);
    Stream random(928031ULL+101*n);
    Posterior p(d,random,false);
    Projection anchor(d,p);anchor.run();
    Meter bill;
    auto cloud=advance_cloud(d,p,bill);
    Objective q(d,bill,cloud);
    Search f(q,bill);
    f.run(p,anchor,cloud);
    auto h=d.assess(f.selected);
    const auto& w=d.w;
    ostringstream out;out<<setprecision(17);
    out<<"{\"selected\":";output(out,f.selected);
    out<<",\"work\":{\"queries\":"<<n<<",\"anchor\":";output(out,anchor.selected);
    out<<",\"head\":["<<h.off<<","<<h.on<<"],\"ll\":"<<h.ll
       <<",\"anchor_loss\":"<<f.base<<",\"loss\":"<<f.best<<",\"winner\":"<<f.winner;
    out<<",\"initial\":";emit(out,w.initial);
    out<<",\"levels\":";emit(out,w.levels);
    out<<",\"proposals\":";emit(out,w.proposals);
    out<<",\"accepted\":";emit(out,w.accepted);
    out<<",\"draws\":";emit(out,w.draws);
    out<<",\"local\":";emit(out,w.local);
    out<<",\"moves_by_type\":";emit(out,w.moves);
    out<<",\"scores\":";emit(out,w.scores);
    out<<",\"trajectories\":"<<w.trajectories<<",\"cells\":"<<w.cells
       <<",\"head_evaluations\":"<<18*w.cells<<",\"anchor_frames\":"<<w.goal_frames
       <<",\"coarse\":"<<w.coarse<<",\"precise\":"<<w.precise;
#define REPORT(k) out<<",\"" #k "\":"<<bill.k
    REPORT(slot_steps);REPORT(double_steps);REPORT(slots);REPORT(distinct);REPORT(flips);
    REPORT(policies);REPORT(endpoints);REPORT(predictive_frames);REPORT(search_frames);
    REPORT(final_frames);REPORT(starts);REPORT(sweeps);REPORT(coordinates);REPORT(moves);
    REPORT(slot_losses);REPORT(switches);REPORT(starts_scored);REPORT(finalists);
#undef REPORT
    out<<"}}";
    return out.str();
}
} // anonymous
extern "C" int council_challenge(int n,const int* x,const int* y,char* dst,int capacity){
    if(n<2||n>32)return -1;
    try{
        string text=challenge_fit(n,x,y);
        if(int(text.size())+1>capacity)return -2;
        copy(text.begin(),text.end(),dst);
        dst[text.size()]=0;
        return 0;
    }catch(...){return -3;}
}
