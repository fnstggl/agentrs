// Condition on the published conventional posterior and anchor pool only.
// Re-derive the new steps in rank coordinates with independent full replays.
#include "rival.cpp"
#include <iostream>
#include <set>
namespace independent {
using Ranking=array<int,25>;
using Duel=array<unsigned,25>;
constexpr int train=768,whole=2304;
constexpr double eps=1.e-12;

struct TapeRandom {
    mt19937_64 gen;
    explicit TapeRandom(uint64_t seed):gen(seed){}
    double uniform(){return (gen()>>11)*(1./9007199254740992.);}
    int index(int n){return int((__uint128_t(n)*gen())>>64);}
    Ranking shuffled(int n){
        Ranking a;
        iota(a.begin(),a.end(),0);
        for(int j=n;j>1;j--)swap(a[1+index(j)],a[j]);
        return a;
    }
};

struct State {
    int type;
    array<Ranking,3> value{};
    explicit State(const Design& d):type(d.mode){
        for(int k=0;k<d.size();k++)
            for(int j=0;j<25;j++)value[k][d.o[k][j]]=j;
    }
    void lift(){
        if(type>=2)return;
        for(int j=1;j<=24;j++){value[1][j]=j;value[2][j]=25-j;}
        type=2;
    }
    int size()const{return type>=2?3:1;}
    bool appeal()const{return type==3;}
    void slot(int voter,int id,int to){
        auto& v=value[voter];
        int from=v[id];
        for(int k=1;k<=24;k++){
            v[k]-=v[k]>from;
            v[k]+=v[k]>=to;
        }
        v[id]=to;
    }
    bool beats(int i,int j)const{
        int count=value[0][i]>value[0][j];
        if(type>=2)count+=(value[1][i]>value[1][j])+(value[2][i]>value[2][j]);
        return count>size()/2;
    }
    Duel matrix()const{
        Duel m{};
        for(int i=1;i<=24;i++)for(int j=0;j<=24;j++)
            if(beats(i,j))m[i]|=1u<<j;
        return m;
    }
    void update(Duel& m,int i)const{
        // Other members keep their relative order under a single-role edit.
        m[i]=0;
        for(int j=0;j<=24;j++)if(i!=j){
            if(beats(i,j)){
                m[i]|=1u<<j;
                m[j]&=~(1u<<i);
            }else m[j]|=1u<<i;
        }
    }
};

struct Count {
    int slots=0,joint=0,blocks=0,unique=0,policies=0,flips=0;
    int sweeps=0,coordinates=0,moves=0,slot_losses=0,switches=0;
    long long replayed=0;
};

template<int length>
unsigned decisions(const int* word,const Duel& m,bool retry){
    unsigned outcome=0;
    int leader=word[0];
    for(int j=1;j<=length;j++){
        int subject=word[j];
        bool win=((m[subject]>>leader)&1)|
            (retry & (subject!=leader) & bool((m[subject]>>word[j-1])&1));
        leader=win?subject:leader;
        outcome|=unsigned(win)<<(j-1);
    }
    return outcome;
}

struct Score {double value=1.,negative=0,positive=0;};
struct Evidence {
    int n,yes=0;
    const int* x;
    vector<unsigned> y;
    vector<Score> scores;
    Evidence(int n,const int* x,const int* outputs):n(n),x(x),y(n),scores((8*n+1)*(8*n+1)){
        for(int j=0;j<n;j++)for(int k=0;k<8;k++){
            int value=outputs[j*8+k];
            yes+=value;
            y[j]|=value<<k;
        }
    }
    const Score& evaluate(const Duel& m,bool retry){
        int a=0,b=0;
        for(int j=0;j<n;j++){
            unsigned d=decisions<8>(x+9*j,m,retry);
            a+=__builtin_popcount(d&y[j]);
            b+=__builtin_popcount(d&(~y[j]));
        }
        auto& rec=scores[(8*n+1)*a+b];
        if(rec.value>0){
            long double denom=0,num0=0,num1=0;
            for(int f:{3,8,15})for(int miss:{3,8,15})for(int sign:{0,1}){
                long double u=(sign?100-f:f)/100.L,v=(sign?miss:100-miss)/100.L;
                auto weight=pow(v,a)*pow(1-v,b)*pow(u,yes-a)*pow(1-u,n*8-yes-b);
                denom+=weight;num0+=weight*u;num1+=weight*v;
            }
            rec={double(log(denom/18)),double(num0/denom),double(num1/denom)};
        }
        return rec;
    }
};

void reinsert(State& g,int who,bool both,TapeRandom& rng,Count& w,Evidence& d){
    int first=rng.index(g.size());
    int second=both?(first+1+rng.index(2))%3:0;
    int stride=both?24:1;
    // Compute every placement by direct rank replacement and paid execution.
    // A repeated tournament is still another summand with its own mass.
    int extent=24*stride;
    array<double,576> values{};
    array<unsigned,576> rows{};
    auto table=g.matrix();
    for(int k=0;k<extent;k++){
        State proposal=g;
        proposal.slot(first,who,k/stride+1);
        if(both)proposal.slot(second,who,k%stride+1);
        proposal.update(table,who);
        values[k]=d.evaluate(table,g.appeal()).value;
        rows[k]=table[who];
    }
    auto mx=*max_element(values.begin(),values.begin()+extent);
    long double mass=0;
    for(int k=0;k<extent;k++){
        values[k]=exp(values[k]-mx);
        mass+=values[k];
    }
    long double threshold=rng.uniform()*mass,acc=0;
    int k=0;
    while(k+1<extent && acc+values[k]<=threshold)acc+=values[k++];
    g.slot(first,who,1+k/stride);
    if(both)g.slot(second,who,1+k%stride);
    w.blocks++;
    w.joint+=both;
    w.slots+=extent;
    sort(rows.begin(),rows.begin()+extent);
    w.unique+=unique(rows.begin(),rows.begin()+extent)-rows.begin();
}

vector<State> resample(const Posterior& base,Evidence& d,Count& w){
    TapeRandom rng(419119089133ULL);
    vector<State> result;
    int draw=0;
    for(const auto& init:base.reps){
        State current(init.g);
        for(int k=0;k<2;k++){
            if(current.type>0){
                auto labels=rng.shuffled(24);
                for(int j=1;j<=24;j++)
                    reinsert(current,labels[j],current.size()==3&&draw%4==0&&j==1,rng,w,d);
                if(current.size()==3){
                    auto m=current.matrix();
                    double stay=d.evaluate(m,current.appeal()).value;
                    double other=d.evaluate(m,!current.appeal()).value;
                    if(rng.uniform()>=1/(1+exp(other-stay))){
                        current.type=current.appeal()?2:3;
                        w.flips++;
                    }
                    w.policies++;
                }
            }
            result.push_back(current);
        }
        draw++;
    }
    return result;
}

struct Search {
    Evidence& evidence;
    Count& w;
    vector<Ranking> queries;
    vector<array<double,24>> truth;
    int contains[25][25]{};
    TapeRandom rng{422121109881ULL};
    vector<State> starts,final;
    vector<double> losses;
    explicit Search(Evidence& e,Count& w,const vector<State>& draws):
            evidence(e),w(w),queries(whole),truth(whole){
        TapeRandom m(421119091877ULL);
        for(int i=0;i<whole;i++){
            auto set=m.shuffled((i%2)?24:1);
            unsigned seen=0;
            for(int& elem:queries[i]){
                elem=set[1+m.index((i%2)?6:24)];
                seen|=1u<<elem;
            }
            if(i<train){
                for(int a=1;a<=24;a++)for(int b=1;b<=24;b++)
                    if((seen>>a)&(seen>>b)&1)contains[a][b]++;
            }
        }
        // Aggregate predictive values by complete endpoint, with fresh
        // scalar readout computed only from the supplied evidence.
        for(const auto& item:draws){
            auto A=item.matrix();
            auto head=evidence.evaluate(A,item.appeal());
            for(int i=0;i<whole;i++){
                unsigned z=decisions<24>(queries[i].data(),A,item.appeal());
                for(int j=0;j<24;j++)
                    truth[i][j]+=((z>>j)&1)?head.positive:head.negative;
            }
        }
        for(auto& row:truth)for(double& t:row)t/=draws.size();
    }
    double risk(const Duel& m,bool retry,int n){
        auto q=evidence.evaluate(m,retry);
        double error=0;
        for(int i=0;i<n;i++){
            auto z=decisions<24>(queries[i].data(),m,retry);
            for(int j=0;j<24;j++){
                double value=((z>>j)&1)?q.positive:q.negative;
                error+=(value-truth[i][j])*(value-truth[i][j]);
            }
        }
        return error/(n*24);
    }
    void descend(State g){
        for(int k=0;k<2;k++){
            bool altered=false;
            auto perm=rng.shuffled(3);
            for(int a=1;a<=3;a++){
                int voter=perm[a]-1;
                auto roles=rng.shuffled(24);
                for(int t=1;t<=24;t++){
                    int label=roles[t];
                    int at=g.value[voter][label],pick=at;
                    double values[25]{};
                    unsigned last=0;
                    for(int i=1;i<=24;i++){
                        auto copy=g;
                        copy.slot(voter,label,i);
                        auto table=copy.matrix();
                        if(last==table[label]){
                            values[i]=values[i-1];
                        }else{
                            // Directly run all 768 words. Count the submitted
                            // selective-update meter in parallel as a check.
                            values[i]=risk(table,copy.appeal(),train);
                            w.slot_losses++;
                            if(i==1)w.replayed+=train;
                            else{
                                unsigned diff=table[label]^last;
                                if(__builtin_popcount(diff)!=1)throw logic_error("multiple crossings");
                                w.switches++;
                                w.replayed+=contains[label][__builtin_ctz(diff)];
                            }
                        }
                        last=table[label];
                    }
                    for(int i=1;i<=24;i++)if(values[i]+eps<values[pick])pick=i;
                    if(pick!=at){g.slot(voter,label,pick);altered=true;w.moves++;}
                    w.coordinates++;
                }
            }
            final.push_back(g);w.sweeps++;
            if(!altered)break;
        }
    }
    int minimize(const Projection& anchor,const Posterior& base,const vector<State>& cloud){
        vector<State> pool;
        pool.emplace_back(anchor.selected);
        for(const auto& item:base.mode)pool.emplace_back(item.g);
        for(int i=0;i<32;i++){
            pool.emplace_back(anchor.pool[i].g);
            pool.push_back(cloud[12+24*i]);
        }
        vector<pair<double,int>> ranking;
        for(size_t i=0;i<pool.size();i++)
            ranking.emplace_back(risk(pool[i].matrix(),pool[i].appeal(),train),int(i));
        w.replayed+=pool.size()*train;
        sort(ranking.begin(),ranking.end());
        set<pair<bool,Duel>> seen;
        auto start=[&](State d){
            if(starts.size()<4 && seen.insert({d.appeal(),d.matrix()}).second){
                d.lift();
                starts.push_back(d);
            }
        };
        start(pool[ranking[0].second]);
        for(bool opt:{false,true})for(auto t:ranking)if(pool[t.second].appeal()==opt){
            start(pool[t.second]);break;
        }
        for(auto t:ranking)start(pool[t.second]);
        final.push_back(pool.front());
        final.insert(final.end(),starts.begin(),starts.end());
        for(auto seed:starts)descend(seed);
        int win=0;
        for(size_t i=0;i<final.size();i++){
            const auto& g=final[i];
            losses.push_back(risk(g.matrix(),g.appeal(),whole));
            if(losses.back()+eps<losses[win])win=i;
        }
        return win;
    }
};

void compute(int n,int* x,int* y){
    // This is the explicit dependency boundary. These three objects supply
    // only the starting points, family centers and initial particle draws.
    Data original(n,x,y);
    Stream seed(928031ULL+101*n);
    Posterior p(original,seed,false);
    Projection baseline(original,p);
    baseline.run();
    Count w;
    Evidence d(n,x,y);
    auto cloud=resample(p,d,w);
    Search solver(d,w,cloud);
    int win=solver.minimize(baseline,p,cloud);
    auto& selected=solver.final[win];
    cout<<setprecision(17)<<"{\"winner\":"<<win<<",\"appeal\":"<<(selected.appeal()?"true":"false")
        <<",\"ranks\":[";
    for(int i=0;i<selected.size();i++){
        if(i)cout<<',';
        cout<<"["; for(int j=0;j<=24;j++){if(j)cout<<",";cout<<selected.value[i][j];} cout<<"]";
    }
    cout<<"],\"slot_steps\":"<<w.blocks<<",\"double_steps\":"<<w.joint<<",\"slots\":"<<w.slots
        <<",\"distinct\":"<<w.unique<<",\"policies\":"<<w.policies<<",\"flips\":"<<w.flips
        <<",\"starts\":"<<solver.starts.size()<<",\"finalists\":"<<solver.final.size()
        <<",\"sweeps\":"<<w.sweeps<<",\"coordinates\":"<<w.coordinates<<",\"moves\":"<<w.moves
        <<",\"slot_losses\":"<<w.slot_losses<<",\"switches\":"<<w.switches
        <<",\"search_frames\":"<<w.replayed*24<<",\"losses\":[";
    for(size_t i=0;i<solver.losses.size();i++){
        if(i)cout<<',';
        cout<<solver.losses[i];
    }
    cout<<"]}"<<endl;
}
} // namespace independent

int main(){
    int x[32*9],y[32*8],n;
    while(cin>>n){
        if(n!=16 && n!=32)return 1;
        for(int i=0;i<n*9;i++)if(!(cin>>x[i])||x[i]<0||x[i]>24)return 2;
        for(int i=0;i<n*8;i++)if(!(cin>>y[i])||y[i]<0||y[i]>1)return 3;
        independent::compute(n,x,y);
    }
}
