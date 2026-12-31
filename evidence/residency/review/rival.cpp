// Interval constraints from the hit-conditioned stream. No generator inputs.
#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <set>
#include <utility>
#include <vector>

namespace {
using U=std::uint64_t;
using I=std::uint32_t;
using Byte=std::uint8_t;
using Sizes=std::array<Byte,20>;
using Line=std::array<Byte,16>;
using Score=std::array<double,20>;
using D=std::array<int,20>;
struct Rng{
    U state;
    I next(){
        state^=state>>12;
        state^=state<<25;
        state^=state>>27;
        return (state*0x2545F4914F6CDD1DULL)>>32;
    }
    double uniform(){return (next()+.5)*0x1p-32;}
    int pick(int n){return int((U(next())*n)>>32);}
};
enum Cost{
    histories,comparisons,ineq,visits,bounds,updates,nodes,leaves,
    samples,completed,likelihoods,groups,proposals,accepted,
    candidates,rollouts,forecast_trials,decisions,synthetic,loss_terms,simulated,
    counters
};
struct State{
    Sizes sz{};
    int mode=0;
    double p=0;
};
struct Row{
    int n=0;
    int id[4]{};
    int total(const Sizes &z)const{
        int v=z[id[0]]+z[id[1]]+z[id[2]];
        return n==4?v+z[id[3]]:v;
    }
    explicit Row(I mask){
        while(mask){id[n++]=__builtin_ctz(mask);mask&=mask-1;}
    }
};
struct Trace{
    std::vector<Row> hi,lo;
    int count(const Sizes &z)const{
        int a=16,b=18;
        for(auto &u:hi)a=std::max(a,u.total(z));
        if(a>18)return 0;
        for(auto &v:lo)b=std::min(b,v.total(z)-1);
        return std::max(0,b-a+1);
    }
};
struct Cut{
    int n=0,plus=0;
    int x[8]{};
    int bound;
    Cut(I a,I b,int r):bound(r){
        I u=a&~b,v=b&~a;
        while(u){x[n++]=__builtin_ctz(u);u&=u-1;}
        plus=n;
        while(v){x[n++]=__builtin_ctz(v);v&=v-1;}
    }
};
struct Box{
    int left[20],right[20];
    Box(){for(int j=0;j<20;++j){left[j]=4;right[j]=8;}}
};
struct System{
    std::vector<Trace> trace;
    std::vector<Cut> cuts;
    std::vector<int> at[20];
    int count=0,mode;
    bool possible=true;
    Box start;
    U *bill;
    System(int m,U *amt):mode(m),bill(amt){}
    void add(I a,I b,int r){
        Cut z(a,b,r);
        if(!z.n){if(r<0)possible=false;return;}
        ++bill[ineq];
        int id=int(cuts.size());
        for(int j=0;j<z.n;++j)at[z.x[j]].push_back(id);
        cuts.push_back(z);
    }
    void observe(const int *x,const int *y,int flip){
        int recent[4]={-1,-1,-1,-1};
        std::set<I> hit,miss;
        ++bill[histories];
        for(int j=0;j<16;++j){
            int k=x[j],bit=y[j]^flip;
            int w=0;
            I mask=0;
            for(;w<4;++w){
                if(recent[w]<0){w=4;break;}
                mask|=1u<<recent[w];
                if(recent[w]==k)break;
            }
            ++bill[comparisons];
            if(w<2||w==4){
                if(bit!=(w<2)){possible=false;return;}
            }else (bit?hit:miss).insert(mask);
            if(!bit||mode==3){
                for(int i=std::min(3,w);i>0;--i)recent[i]=recent[i-1];
                recent[0]=k;
            }
        }
        Trace row;
        for(I i:hit){
            row.hi.emplace_back(i);
            add(i,0,18);
        }
        for(I j:miss){
            row.lo.emplace_back(j);
            add(0,j,-17);
        }
        for(I i:hit)for(I j:miss)add(i,j,-1);
        if(!hit.empty()||!miss.empty())trace.push_back(std::move(row));
        ++count;
    }
    bool propagate(Box &b,I affected)const{
        // Each tightening visits only cuts touching changed endpoints.
        ++bill[visits];
        while(affected){
            int f=__builtin_ctz(affected);affected&=affected-1;
            for(int id:at[f]){
                ++bill[bounds];
                const Cut &c=cuts[id];
                int d=c.bound;
                for(int i=0;i<c.plus;++i)d-=b.left[c.x[i]];
                for(int i=c.plus;i<c.n;++i)d+=b.right[c.x[i]];
                if(d<0)return false;
                if(d>=4)continue;
                for(int i=0;i<c.n;++i){
                    int p=c.x[i];
                    if(b.right[p]-b.left[p]>d){
                        ++bill[updates];
                        if(i<c.plus)b.right[p]=b.left[p]+d;
                        else b.left[p]=b.right[p]-d;
                        affected|=1u<<p;
                    }
                }
            }
        }
        return true;
    }
    int choose(const Box &b)const{
        int k=-1,best=-1;
        for(int j=0;j<20;++j){
            int width=b.right[j]-b.left[j];
            if(width>0){
                int p=(32+int(at[j].size())*4)/width;
                if(p>best){best=p;k=j;}
            }
        }
        return k;
    }
    U mass(const Sizes &z)const{
        ++bill[likelihoods];
        U hits=1;
        for(auto &r:trace){
            ++bill[groups];
            int c=r.count(z);
            if(c==0)return 0;
            hits*=c;
        }
        for(int i=trace.size();i<count;++i)hits*=3;
        return hits;
    }
    bool ready(){
        possible=possible&&propagate(start,(1u<<20)-1);
        return possible;
    }
    bool enumerate(const Box &b,std::vector<State> &found,int &limit)const{
        if(!limit)return false;
        --limit;
        ++bill[nodes];
        int key=choose(b);
        if(key<0){
            Sizes z;
            for(int j=0;j<20;++j)z[j]=b.left[j];
            auto w=mass(z);
            if(w)found.push_back({z,mode,double(w)});
            ++bill[leaves];
            return true;
        }
        for(int v=b.left[key];v<=b.right[key];++v){
            Box q=b;
            q.left[key]=q.right[key]=v;
            if(propagate(q,1u<<key)&&!enumerate(q,found,limit))return false;
        }
        return true;
    }
    double sample(std::vector<State> &found,Rng &rng,int trials)const{
        double total=0;
        for(int i=0;i<trials;++i){
            ++bill[samples];
            Box b=start;
            double weight=1.;
            for(;;){
                int j=choose(b);
                if(j<0){
                    Sizes z;
                    for(int k=0;k<20;++k)z[k]=b.left[k];
                    U a=mass(z);
                    if(a){
                        ++bill[completed];
                        total+=weight*a/trials;
                        found.push_back({z,mode,weight*a/trials});
                    }
                    break;
                }
                int width=b.right[j]-b.left[j]+1;
                weight*=width;
                b.left[j]=b.right[j]=b.left[j]+rng.pick(width);
                if(!propagate(b,1u<<j))break;
            }
        }
        return total;
    }
    void walk(State &state,Rng &rng,int steps)const{
        auto &z=state.sz;
        auto last=mass(z);
        for(int i=0;i<steps;++i){
            ++bill[proposals];
            int j=rng.pick(20);
            int k=rng.pick(19);
            if(k>=j)++k;
            Byte a=z[j],b=z[k];
            int op=rng.pick(6);
            if(op==0)std::swap(z[j],z[k]);
            else if(op==1){
                int sign=rng.pick(2)?1:-1;
                z[j]+=sign;
                z[k]-=sign;
            }else z[j]=start.left[j]+rng.pick(start.right[j]-start.left[j]+1);
            if(z[j]==a&&z[k]==b)continue;
            U w=(z[j]<4||z[j]>8||z[k]<4||z[k]>8)?0:mass(z);
            if(w&&(w>=last||rng.uniform()*last<w)){
                last=w;++bill[accepted];
            }else{
                z[j]=a;z[k]=b;
            }
        }
    }
};
using Patients=std::vector<State>;

double normalize(Patients &p){
    double count=0;
    for(auto &q:p)count+=q.p;
    if(count>0)for(auto &q:p)q.p/=count;
    return count;
}
Patients representatives(Patients &all,int width,Rng &rng,System &a,System &b,int steps){
    if(!steps&&int(all.size())<=width)return all;
    Patients picked;
    double cut=rng.uniform()/width;
    int i=0;
    double cum=all[0].p;
    for(int j=0;j<width;j++,cut+=1./width){
        while(cum<cut&&i+1<int(all.size()))cum+=all[++i].p;
        State q=all[i];q.p=1./width;
        if(steps)(q.mode==2?a:b).walk(q,rng,steps);
        picked.push_back(q);
    }
    return picked;
}
template<int N>
inline I play(const State &s,const Byte *x,int cap){
    int used=0,num=0;
    I listed=0,response=0;
    int names[4];
    for(int i=0;i<N;++i){
        int q=x[i];
        I flag=1u<<q;
        if(listed&flag){
            response|=1u<<i;
            if(s.mode==3){
                int a=0;
                while(names[a]!=q)++a;
                while(a>0){names[a]=names[a-1];--a;}
                names[0]=q;
            }
        }else{
            int amount=s.sz[q];
            while(used+amount>cap){
                int t=names[--num];
                listed^=1u<<t;
                used-=s.sz[t];
            }
            listed|=flag;
            used+=amount;
            for(int j=num;j>0;--j)names[j]=names[j-1];
            ++num;
            names[0]=q;
        }
    }
    return response;
}
struct Offer{Line w{};double gain=-1;};
struct Design{
    const Patients &pool;
    Rng &rng;
    U *bill;
    std::vector<double> bins;
    std::vector<I> seen;
    Design(const Patients &p,Rng &g,U *b):pool(p),rng(g),bill(b),bins(1<<16){}
    double gain(const Line &line,double *pred=nullptr){
        ++bill[candidates];
        bill[rollouts]+=pool.size()*3;
        double entropy=0;
        seen.clear();
        for(auto &s:pool){
            I a=play<16>(s,line.data(),16);
            I b=play<16>(s,line.data(),17);
            I c=play<16>(s,line.data(),18);
            for(I piece:{a,b,c}){
                if(!bins[piece])seen.push_back(piece);
                bins[piece]+=s.p/3;
            }
            if(a!=b||a!=c)
                entropy-=s.p*((a==b||a==c||b==c)?.9182958340544896:1.584962500721156);
        }
        for(I v:seen){
            double z=bins[v];
            entropy-=z*std::log2(z);
            if(pred)for(int j=0;j<16;++j)if((v>>j)&1)pred[j]+=z;
            bins[v]=0;
        }
        return entropy;
    }
    Line initial(){
        int pattern=rng.pick(6);
        int all[20];
        std::iota(all,all+20,0);
        for(int j=0;j<16;++j)std::swap(all[j],all[j+rng.pick(20-j)]);
        Line w{};
        int slot=0;
        if(pattern==0){
            for(int j=0;j<16;j+=4){
                for(int k=0;k<3;++k)w[j+k]=all[slot++];
                w[j+3]=w[j];
            }
        }else if(pattern==1){
            for(int j=0;j<16;++j)w[j]=(j>=3&&j%2==1)?w[j-3]:Byte(all[slot++]);
        }else{
            // Plan against a single illustrative order model. Actual utility
            // always integrates the entire retained draw set.
            const State &truth=pool[rng.pick(pool.size())];
            int cap=16+rng.pick(3);
            Byte rec[4]{};
            int filled=0;
            for(int j=0;j<16;++j){
                bool probe=j>=3&&((pattern==2||pattern==3)?j%2==1:rng.pick(5)<3);
                int k=probe?2+int(filled>3&&rng.pick(8)==0):4;
                Byte id=k==4?Byte(all[slot++]):rec[k];
                int total=0;
                for(int i=0;i<=std::min(k,3);++i)total+=truth.sz[rec[i]];
                if(truth.mode==3||total>cap||k==4){
                    for(int i=std::min(k,3);i>0;i--)rec[i]=rec[i-1];
                    rec[0]=id;
                    filled=std::min(4,filled+(k==4));
                }
                w[j]=id;
            }
        }
        return w;
    }
    void perturb(Line &w){
        int i=rng.pick(16);
        int j=rng.pick(15);
        if(j>=i)++j;
        int op=rng.pick(6);
        if(op<3){
            int old=w[i],fresh=rng.pick(20);
            for(Byte &it:w)if(it==old)it=fresh;
        }else if(op==3)std::swap(w[i],w[j]);
        else if(op==4)w[i]=w[j];
        else w[i]=rng.pick(20);
    }
    Line choose(double *pred){
        constexpr int top=12;
        Offer bank[top];
        int n=pool.size()==1?1:384;
        for(int j=0;j<n;++j){
            Offer o;
            if(j<160)o.w=initial();
            else{
                o=bank[rng.pick(top)];
                perturb(o.w);
                if(!rng.pick(4))perturb(o.w);
            }
            o.gain=gain(o.w);
            if(o.gain>bank[top-1].gain){
                bool same=false;
                for(auto &u:bank)if(u.w==o.w)same=true;
                if(same)continue;
                int pos=top-1;
                while(pos>0&&bank[pos-1].gain<o.gain){
                    bank[pos]=bank[pos-1];--pos;
                }
                bank[pos]=o;
            }
        }
        pred[16]=gain(bank[0].w,pred);
        return bank[0].w;
    }
};
constexpr int WORDS=128,FRAMES=WORDS*32;
struct Goals{
    std::array<Byte,FRAMES> requests{};
    double costs[FRAMES][4]{};
    U *bill;
    Goals(Rng &r,const Patients &p,U *w):bill(w){
        for(int j=0;j<FRAMES;++j){
            int lag=r.pick(6)+1;
            requests[j]=(j%32>=lag&&r.uniform()<.7)?requests[j-lag]:r.pick(20);
        }
        bill[synthetic]+=WORDS;
        for(auto &s:p){
            ++bill[forecast_trials];
            read(s,[&](int i,int v){
                for(int t=0;t<4;++t)costs[i][t]+=s.p*std::abs(t-v);
            });
            bill[loss_terms]+=FRAMES*4;
        }
    }
    template<class Use>
    void read(const State &s,Use consumer){
        bill[simulated]+=WORDS*3;
        for(int j=0;j<FRAMES;j+=32){
            I c=play<32>(s,requests.data()+j,16),d=play<32>(s,requests.data()+j,17),
                e=play<32>(s,requests.data()+j,18);
            for(int i=j;i<j+32;++i){
                consumer(i,int((c&1)+(d&1)+(e&1)));
                c>>=1;d>>=1;e>>=1;
            }
        }
    }
    double risk(const State &s){
        ++bill[decisions];bill[loss_terms]+=FRAMES;
        double val=0;
        read(s,[&](int i,int v){val+=costs[i][v];});
        return val/(3*FRAMES);
    }
};
State choose(const Patients &p,const State &map,Rng &rng,U *work,double *stat){
    if(p.size()==1)return p[0];
    Goals future(rng,p,work);
    State best=map;
    double min=future.risk(best);
    stat[17]=min;
    auto visit=[&](const State &candidate){
        double val=future.risk(candidate);
        if(val+1.e-12<min){
            best=candidate;
            min=val;
            return true;
        }
        return false;
    };
    for(auto &s:p)visit(s);
    for(int m:{2,3}){
        double denom=0;
        Score sums{};
        for(auto &s:p)if(s.mode==m){
            for(int j=0;j<20;++j)sums[j]+=s.p*s.sz[j];
            denom+=s.p;
        }
        if(!denom)continue;
        State avg;avg.mode=m;
        for(int j=0;j<20;++j)avg.sz[j]=std::lround(sums[j]/denom);
        visit(avg);
    }
    for(int pass=0;pass<2;++pass){
        bool moved=false;
        int offset=rng.pick(20);
        for(int j=0;j<20;++j){
            int key=(j+offset)%20;
            for(int a=4;a<=8;++a)if(best.sz[key]!=a){
                State trial=best;
                trial.sz[key]=a;
                if(visit(trial))moved=true;
            }
        }
        if(!moved)break;
    }
    for(int j=0;j<80;++j){
        State trial=best;
        int x=rng.pick(20),y=rng.pick(20);
        if(rng.pick(2))std::swap(trial.sz[x],trial.sz[y]);
        else{
            const State &a=p[rng.pick(p.size())];
            trial.sz[x]=a.sz[x];trial.sz[y]=a.sz[y];
        }
        if(trial.sz!=best.sz)visit(trial);
    }
    stat[16]=min;
    return best;
}
}
extern "C" int resident(int n,const int *x,const int *y,int buy,int *output,
                         U *work,double *stat,U *summary){
    if(n<2||n>32)return 1;
    for(int i=0;i<n*16;++i)if(x[i]<0||x[i]>19||y[i]<0||y[i]>1)return 2;
    Rng rng{0xf72b9b76f443b449ULL ^ (U(n)*0x6d218317ULL) ^ U(buy)};
    System arrival(2,work),recent(3,work);
    Patients merged;
    bool exact=true;
    bool fallback=false;
    for(auto sys:{&arrival,&recent}){
        int h=(sys->mode-2)*4;
        for(int j=0;j<n&&sys->possible;++j)sys->observe(x+j*16,y+j*16,y[0]);
        if(!sys->ready()){summary[h]=1;continue;}
        int limit=buy?2000:130000;
        Patients solutions;
        bool complete=sys->enumerate(sys->start,solutions,limit);
        summary[h]=complete;
        summary[h+1]=solutions.size();
        if(!complete){
            exact=false;
            Patients sampled;
            int draws=buy?384:8000;
            sys->sample(sampled,rng,draws);
            summary[h+2]=sampled.size();
            if(!sampled.empty())solutions.swap(sampled);
            else fallback=true;
        }
        merged.insert(merged.end(),solutions.begin(),solutions.end());
    }
    summary[8]=fallback;
    if(merged.empty()){
        if(exact)return 3;
        // No conditional draw within the cutoffs. Keep the decision legal
        // and flagged; none of these defaults is a posterior sample.
        summary[13]=1;
        for(auto sys:{&arrival,&recent}){
            int h=(sys->mode-2)*4;
            if(summary[h])continue;
            State prior;
            prior.mode=sys->mode;
            for(int k=0;k<20;++k)
                prior.sz[k]=(sys->start.left[k]+sys->start.right[k])/2;
            prior.p=1;
            merged.push_back(prior);
        }
    }
    stat[18]=normalize(merged);
    if(summary[13])stat[18]=0;
    double square=0,mode=0;
    for(auto &s:merged){square+=s.p*s.p;mode+=s.p*(s.mode==3);}
    stat[19]=1./square;stat[20]=mode;
    summary[9]=merged.size();
    auto retained=representatives(merged,buy?112:768,rng,arrival,recent,(exact||summary[13])?0:(buy?12:48));
    summary[10]=retained.size();
    if(buy){
        Design question(retained,rng,work);
        auto w=question.choose(stat);
        for(int i=0;i<16;++i)output[i]=w[i];
    }else{
        // Identify a high-likelihood witness independently of simulation utility.
        U peak=0;
        State map=merged.front();
        for(const auto &p:{&merged,&retained})for(auto &s:*p){
            U value=(s.mode==2?arrival:recent).mass(s.sz);
            if(value>peak){peak=value;map=s;}
        }
        auto best=choose(retained,map,rng,work,stat);
        summary[11]=peak;
        summary[12]=(best.mode==2?arrival:recent).mass(best.sz);
        output[0]=best.mode;
        output[21]=map.mode;
        for(int k=0;k<20;++k){output[k+1]=best.sz[k];output[22+k]=map.sz[k];}
    }
    return 0;
}
