// Six disjoint certificates in a balanced layered network.
#include <algorithm>

#include <cmath>
#include <cstdint>

#include <vector>
using namespace std;
namespace routes {
using U=unsigned int;
using I=long long;
constexpr U all=(1u<<30)-1;
constexpr int maxpairs=32768;
inline int count(U x) {return __builtin_popcount(x);}
inline int idx(U x) {return __builtin_ctz(x);}
struct Random {
    uint64_t s;
    U next(){
        s^=s<<13; s^=s>>7; s^=s<<17;
        return U(s>>32);
    }
    int operator()(int n){return (uint64_t(next())*n)>>32;}
    double uniform(){return (0.5+next())*(1./4294967296.);}
    U subset(U m,int n){
        while(count(m)>n) {
            int k=(*this)(count(m)); U v=m;
            while(k--) v&=v-1;
            m^=v&-v;
        }
        return m;
    }
};
struct Pair {
    U a,b;
    bool fits(Pair m) const{return !(a&~m.a) && !(b&~m.b);}
    U bits() const{return a|b;}
};
struct Counters {
    I mode=0,nroutes=0,queries=0,groups=0,decoded=0,negatives=0,filterchecks=0;
    I probe_options=0, probe_rows=0, probes=0, scouts=0, unresolved=0;
    I evals=0, steps=0, improved=0, accepted=0, restarts=0, errors=0;
    I candidate_bits=0, picks=0;
};
static_assert(sizeof(Counters)==20*sizeof(I));
struct Positive {Pair test; int size;};
struct Puzzle {
    int n; const int *x,*y;
    bool staged=false;
    U singles=all;
    int flip=0;
    vector<Pair> neg,pos,known;
    vector<Pair> cluster;
    U freebits=all,domain=all,pre=0,post=0; Pair witness{};
    Random rng{0x109d3740401f3575ULL};
    Counters c;
    int trace[8]{};
    int split[8]{};
    Puzzle(int n_,const int* x_,const int* y_):n(n_),x(x_),y(y_){
        flip=y[0];
        for(int i=0;i<8*n;i++){
            singles &= (y[i]^flip)? U(x[i]) : ~U(x[i]);
        }
        c.queries=n;
        if(n<3 || singles) return;
        staged=!(y[16]^flip);
        c.mode=1+int(staged);
        for(int i=0;i<8*n;i++) {
            if(staged && i%8==0) continue;
            Pair z{staged?U(x[i-1]):0u,U(x[i])};
            if(y[i]^flip) pos.push_back(z);
            else if(count(z.bits())>=5 && count(z.b)>=(staged?3:5) &&
                    (!staged||count(z.a)>=2)) neg.push_back(z);
        }
        reverse(neg.begin(),neg.end());
        c.negatives=neg.size();
    }
    static int binom(int m,int k){
        if(k>m) return 0;
        int p=1; for(int j=0;j<k;j++)p=p*(m-j)/(j+1);
        return p;
    }
    void possible(Pair z,vector<Pair>& out) {
        c.decoded++;
        for(Pair t:neg) {
            c.filterchecks++;
            if(z.fits(t))return;
        }
        out.push_back(z);
    }
    template<int k> void append(U mask,U picked, U first,vector<Pair>&out){
        if constexpr(k){
            while(count(mask)>=k) {
                U b=mask&-mask;
                mask-=b;
                append<k-1>(mask,picked|b,first,out);
            }
        } else possible({first,picked},out);
    }
    // A surviving five-edge set in a positive rectangle must avoid every
    // negative rectangle. It need not itself be a successful route.
    void candidates(Pair z,vector<Pair>&out){
        out.clear();
        if(staged){
            U h=z.a;
            while(h){
                U i=h&-h; h-=i;
                for(U k=h;k;k&=k-1){
                    U a=i|(k&-k);
                    append<3>(z.b&~a,0,a,out);
                }
            }
        } else append<5>(z.b,0,0,out);
    }
    // Rebuild a disjoint collection from the entire paid prefix.
    void extract(){
        vector<Pair> trial;
        while(freebits){
            domain=freebits;
            cluster.clear();
            vector<Positive> ok;
            auto offer=[&](Pair t){
                if(staged){ t.a&=~post;t.b&=~pre; }
                if(t.bits()&~freebits)return;
                int cost=staged?binom(count(t.a),2)*binom(count(t.b),3):binom(count(t.b),5);
                if(cost && cost<=maxpairs)ok.push_back({t,cost});
            };
            for(Pair t:pos)offer(t);
            offer({staged?freebits:0u,freebits});
            stable_sort(ok.begin(),ok.end(),[](Positive a,Positive b){return a.size<b.size;});
            c.groups+=ok.size();
            for(auto t:ok){
                if(cluster.size()>1&&t.size>max(800,int(cluster.size())*8))break;
                candidates(t.test,trial);
                if(trial.empty())continue;
                if(cluster.empty()||trial.size()<cluster.size()){
                    cluster=trial;
                    witness=t.test;
                }
                if(cluster.size()==1)break;
            }
            if(cluster.size()!=1)break;
            auto route=cluster.front();
            known.push_back(route);
            freebits^=route.bits(); pre|=route.a;post|=route.b;
        }
        if(!freebits){cluster.clear();domain=0;}
        c.nroutes=known.size();
        c.unresolved=cluster.size();
        if(!cluster.empty()){
            domain=0;
            for(Pair z:cluster)domain|=z.bits();
        }
        c.candidate_bits=count(domain);
    }
    U scout(U pool,int offset) {
        int m=count(pool);
        int k=max(5,min(m-1,int(round(m*(.39+.015*(30-m)))))+offset);
        c.scouts++;
        return rng.subset(pool,min(m,k));
    }
    void ask(int *word) {
        int used=0;
        if(n==2){
            word[used++]=all;
            // Distinct columns for all still possible single-contact responses.
            U keys[30]{};
            int code[127];
            for(int i=0;i<127;i++)code[i]=i+1;
            for(int i=0;i<30;i++) {
                swap(code[i],code[i+rng(127-i)]);
                keys[i]=code[i];
            }
            for(int j=0;j<7;j++){
                U v=0;
                for(int i=0;i<30;i++)if(keys[i]&(1<<j))v|=1u<<i;
                word[used++]=v;
            }
            c.scouts=7;
            return;
        }
        if(singles){
            // A true single is positive on its own bit; neither five-edge
            // structure can respond on this singleton at reset.
            U b=singles&-singles;
            word[used++]=b;
            for(int j=1;j<8;j++)word[j]=scout(all,(j%4)-1);
            return;
        }
        extract();
        if(cluster.size() && cluster.size()<=(staged?4:7)) {
            for(auto p:cluster) {
                if(staged)word[used++]=p.a;
                word[used++]=p.b;
                trace[used-1]=1;c.probes++;
            }
        } else if(!cluster.empty()&& (cluster.size()>500 || (domain==freebits && count(domain)>=13))){
            if(staged) {
                for(int j=0;j<4;j++){
                    auto sv=[&](U v,int minimum){
                        int k=count(v);
                        return rng.subset(v,min(k,max(minimum,int(k*(.58+.24*rng.uniform())))));
                    };
                    word[used++]=sv(witness.a,2);
                    word[used++]=sv(witness.b,3);
                    c.scouts+=2;
                }
            } else for(int j=0;j<8;j++){
                int k=count(domain);
                word[used++]=rng.subset(domain,min(k,max(5,int(k*(.55+.28*rng.uniform())))));
                c.scouts++;
            }
        } else if(!cluster.empty())thin(word,used);
        // Once all routes are proven, random mixtures split the remaining
        // order and overlap ambiguities. Before that, scout the spare pool.
        U spare=freebits&~domain;
        if(count(spare)<9 || (used<4 && count(spare)<count(freebits)*.55))spare=freebits;
        if(!spare)spare=all;
        while(used<8){
            int i=used++;
            word[i]=known.size()>=5?rng.subset(all,14+rng(5)):scout(spare,rng(4)-1);
        }
        // Opposite-phase bits of certified paths cannot contribute to the
        // four even-to-odd tests. Use them in the other three transitions.
        if(staged && known.size()<6){
            for(int i=0;i<8;i++)word[i]|=(i%2?pre:post)&rng.next();
        }
    }
    void thin(int *word,int &used){
        // Greedily split the same surviving path list into different
        // eight-answer patterns. A split is advice; proofs use only negatives.
        int m=cluster.size(), bits=count(domain);
        bool alternating=staged;

        vector<int> label(m,0);
        while(used<8){
            I best=-1;
            U bestword=0;
            int ones=0;
            int trials=(bits<12?112:64);
            if(alternating)trials=192;
            U left=0;
            for(int i=0;i<trials;i++){
                U w;
                if(i<bits){
                    U v=domain;
                    for(int k=0;k<i;k++)v&=v-1;
                    w=domain^(v&-v);
                } else {
                    int r=1+rng(max(1,bits/3));
                    w=rng.subset(domain,bits-r);
                }
                U av=0;
                if(alternating){
                    av=rng.subset(witness.a,max(2,int(count(witness.a)*(.72+.38*rng.uniform()))));
                    w=rng.subset(witness.b,max(3,int(count(witness.b)*(.72+.41*rng.uniform()))));
                }
                Pair t={av,w};
                int cnt[256][2]{};
                int yes=0;
                I val=0;
                for(int j=0;j<m;j++){
                    int v=cluster[j].fits(t);
                    val+=cnt[label[j]][1-v];
                    cnt[label[j]][v]++;
                    yes+=v;
                }
                c.probe_options++;
                c.probe_rows+=m;
                if(val>best || (val==best && count(w)<count(bestword))){
                    best=val;bestword=w;ones=yes;left=av;
                }
            }
            if(best<=0){

                break;
            }
            if(alternating)word[used++]=left;
            Pair target={staged?U(word[used-1]):0u,bestword};
            for(int j=0;j<m;j++)label[j]=label[j]*2+int(cluster[j].fits(target));
            trace[used]=ones;
            split[used]=int(min<I>(best,2147483647));
            word[used++]=bestword;
            c.probes++;
        }
    }
};
}
namespace routes {
using Byte=uint8_t;
struct Match {
    Byte mate[6]{};
    Byte list[6]{};
};
struct Board {
    Byte z[30]{}; // consecutive groups of five are the six designated routes
    Byte m[4]{};
};
using Pack=uint64_t __attribute__((vector_size(32)));
inline int sum(Pack z) {
    return __builtin_popcountll(z[0])+__builtin_popcountll(z[1])
         + __builtin_popcountll(z[2])+__builtin_popcountll(z[3]);
}
struct Train {
    Pack a[30]{},b[30]{},target{};
    void add(int j,U prev,U now,int y){
        uint64_t code=uint64_t(1)<<(j%64);
        if(y)target[j/64]|=code;
        for(U v=prev;v;v&=v-1)a[idx(v)][j/64]|=code;
        for(U v=now;v;v&=v-1)b[idx(v)][j/64]|=code;
    }
};
struct Final {
    Board b;
    int err;
};
struct Solve {
    Puzzle& p;
    Random& r;
    Counters& c;
    Match ms[15]{};
    int length=0;
    int choices[16][16][15]{};
    int sizes[16][16]{};
    Train paid;
    vector<Final> finals;
    int anchors=0;
    Solve(Puzzle& puzzle):p(puzzle),r(p.rng),c(p.c) {
        enumerate({},0,0);
        for(int l=0;l<16;l++)for(int a=0;a<16;a++)for(int b=0;b<15;b++)
            if(ok(l,b)&&ok(b,a))choices[l][a][sizes[l][a]++]=b;
        for(int i=0;i<8*p.n;i++){
            U previous=p.staged?(i%8?p.x[i-1]:0):p.x[i];
            paid.add(i,previous,p.x[i],p.y[i]^p.flip);
        }
        anchors=p.known.size()+!p.cluster.empty();
    }
    void enumerate(Match m,int taken,int n){
        if(n>=5){if(n==6 && taken==63)ms[length++]=m;return;}
        int i=idx((~taken)&63);
        m.list[n]=i;
        for(int j=i+1;j<6;j++)if(!(taken&(1<<j))){
            m.list[n+1]=j;
            m.mate[i]=j;
            m.mate[j]=i;
            enumerate(m,taken|(1<<i)|(1<<j),n+2);
        }
    }
    bool ok(int i,int j){
        if(i==15||j==15)return true;
        for(int a=0;a<6;a++)if(ms[i].mate[a]==ms[j].mate[a])return false;
        return true;
    }
    inline Pack predict(const Board& board,const Train& d) const{
        auto z=board.z;
        Pack a[6];
        for(int i=0;i<6;i++)a[i]=d.a[z[i*5]];
        for(int k=0;k<4;k++){
            auto w=k?d.b:d.a;
            auto m=ms[board.m[k]].list;
            for(int h=0;h<6;h+=2){
                auto i=m[h],j=m[h+1];
                auto u=a[i]|a[j];
                a[i]=u&w[z[5*i+1+k]];
                a[j]=u&w[z[5*j+1+k]];
            }
        }
        return a[0]|a[1]|a[2]|a[3]|a[4]|a[5];
    }
    int errors(const Board& g){
        c.evals++;
        return sum(predict(g,paid)^paid.target);
    }
    void assignment(Board& g,int* dest)const{
        // A layer maps each source boundary pair to two different target
        // pairs. The remaining target pair gets label source+2 modulo 3.
        int labels[4][6]{};
        for(int k=0;k<4;k++){
            auto m=ms[g.m[k]].list;
            for(int h=0;h<6;h+=2){
                int i=m[h],j=m[h+1],label=h/2;
                if(k){
                    int s=labels[k-1][i],t=labels[k-1][j];
                    label=(3-s-t+2)%3;
                }
                labels[k][i]=labels[k][j]=label;
            }
        }
        for(int i=0;i<6;i++){
            int at=labels[0][i];
            int off=i>ms[g.m[0]].mate[i];
            dest[2*((at-off+3)%3)+off]=g.z[5*i];
            for(int k=1;k<=3;k++){
                int prev=labels[k-1][i];
                int cur=labels[k][i];
                dest[6*k+2*prev+(cur!=prev)]=g.z[5*i+k];
            }
            dest[24+2*labels[3][i]+(i>ms[g.m[3]].mate[i])]=g.z[5*i+4];
        }
    }
    void fill(Byte *z,U v){
        int i=0;
        for(;v;v&=v-1){
            int j=r(i+1);
            z[i]=z[j];z[j]=idx(v);i++;
        }
    }
    void plant(Board& g){
        int k=p.known.size();
        int start=5*k;
        Pair route=p.cluster[r(p.cluster.size())];
        // Insert one candidate for the next still ambiguous path, keeping
        // previous certified routes fixed.
        Byte to[5]{};
        fill(to,route.a);
        fill(to+count(route.a),route.b);
        for(int i=start;i<start+5;i++){
            int j=i;
            while(g.z[j]!=to[i-start])j++;
            swap(g.z[i],g.z[j]);
        }
    }
    Board random_board(){
        Board z;
        int h=0;
        for(auto route:p.known){
            fill(z.z+h,route.a);
            fill(z.z+h+count(route.a),route.b);
            h+=5;
        }
        fill(z.z+h,p.freebits);
        if(!p.cluster.empty())plant(z);
        int previous=15;
        for(int i=0;i<4;i++){
            z.m[i]=choices[previous][15][r(sizes[previous][15])];
            previous=z.m[i];
        }
        return z;
    }
    void change(Board& g){
        int k=r(100);
        if(!p.cluster.empty() && k<6){
            plant(g);
        } else if(k<30){
            int at=r(4);
            int a=at?g.m[at-1]:15;
            int b=at<3?g.m[at+1]:15;
            int num=sizes[a][b];
            int d=r(num);
            if(g.m[at]==choices[a][b][d])d=(d+1)%num;
            g.m[at]=choices[a][b][d];
        } else {
            int from=5*anchors;
            if(anchors<6 && (anchors==0 || k<30+(6-anchors)*10)){
                int n=30-from;
                int i=r(n),j=r(n-1);
                swap(g.z[from+i],g.z[from+j+(j>=i)]);
            } else {
                int i=r(30),a=(i/5)*5,b=5;
                if(p.staged&&a<from){
                    if(i-a<2)b=2;
                    else {a+=2;b=3;}
                }
                int j=a+r(b-1);
                swap(g.z[i],g.z[j+(j>=i)]);
            }
        }
    }
    void search(int chains,int length){
        int minerr=finals.empty()?999:int(c.errors);
        for(int j=0;j<chains;j++){
            auto state=random_board();
            if(j>1 && r(4)==0){
                state=finals[r(j)].b;
                for(int k=0;k<4;k++)change(state);
            }
            c.restarts++;
            int loss=errors(state);
            Final best{state,loss};
            double temperature=(.6+1.2*r.uniform())*sqrt(p.n/16.);
            double ratio=pow(.06/temperature,1./length);
            for(int i=0;i<length && best.err;i++){
                c.steps++;
                auto proposal=state;
                change(proposal);
                int diff=errors(proposal)-loss;
                if(diff<=0||r.uniform()<exp(-diff/temperature)){
                    state=proposal;
                    loss+=diff;
                    c.accepted++;
                    if(loss<best.err){
                        c.improved++;
                        best={state,loss};
                    }
                }
                temperature*=ratio;
            }
            finals.push_back(best);
            minerr=min(minerr,best.err);
        }
        c.errors=minerr;
    }
    void active(int*word,int*log){
        // Search for a balanced new partition of the votes, conditional
        // on answers hypothetically obtained earlier in this same word.
        constexpr int num=64;
        search(num,9600);
        bool overlay=p.staged && p.known.size()<6;
        int groups[num]{};
        double weights[num];
        for(int i=0;i<num;i++)weights[i]=exp(-1.4*(finals[i].err-c.errors));
        for(int j=overlay?2:int(p.staged);j<8;j+=overlay?2:1) {
            Train offers;
            U left[256],right[256];
            for(int i=0;i<256;i++){
                U x,y;
                if(overlay){
                    x=(word[j-1]&~p.pre)|(r.next()&p.pre);
                    y=(word[j]&~p.post)|(r.next()&p.post);
                }else{
                    y=i<96?r.next()&all:r.subset(all,11+r(8));
                    if(i>=192&&!p.staged){
                        const auto &b=finals[r(num)].b;
                        int row=r(6);
                        y=1u<<b.z[row*5];
                        for(int level=0;level<4;level++){
                            if(r(2))row=ms[b.m[level]].mate[row];
                            y|=1u<<b.z[5*row+1+level];
                        }
                        y|=r.next()&r.next()&all;
                    }
                    x=p.staged?U(word[j-1]):y;
                }
                left[i]=x;right[i]=y;
                offers.add(i,x,y,0);
            }
            Pack pred[num];
            for(int i=0;i<num;i++)pred[i]=predict(finals[i].b,offers);
            double best=-1;
            int choice=0;
            for(int i=0;i<256;i++){
                double votes[256][2]{},v=0;
                for(int h=0;h<num;h++){
                    int bit=(pred[h][i/64]>>(i%64))&1;
                    v+=votes[groups[h]][1-bit]*weights[h];
                    votes[groups[h]][bit]+=weights[h];
                }
                if(v>best){best=v;choice=i;}
            }
            c.picks+=256*num;
            if(overlay) word[j-1]=left[choice];
            word[j]=right[choice];
            for(int i=0;i<num;i++)
                groups[i]=2*groups[i]+int((pred[i][choice/64]>>(choice%64))&1);
        }
        Train taken;
        for(int j=0;j<8;j++)taken.add(j,p.staged?(j?word[j-1]:0):word[j],word[j],0);
        c.picks+=num;
        for(int i=0;i<num;i++){
            log[28+i*2]=finals[i].err;
            log[29+i*2]=int(predict(finals[i].b,taken)[0]);
        }
    }

    int center(){
        // Choose one minimum-error model by mean agreement with other
        // finalists on independent, publicly distributed synthetic streams.
        Train future[4];
        for(auto &d:future){
            U prev=0;
            for(int i=0;i<256;i++){
                U x=(i>127&&i%16&&r(5)<2)?prev:(r.next()&all);
                d.add(i,p.staged?(i%16?prev:0):x,x,0);
                prev=x;
            }
        }
        struct Forecast {Pack z[4];};
        vector<Forecast> preds;
        for(auto& f:finals){
            Forecast v;
            for(int i=0;i<4;i++)v.z[i]=predict(f.b,future[i]);
            preds.push_back(v);
        }
        int pick=-1;
        double best=1.e99;
        for(int i=0;i<int(finals.size());i++)if(finals[i].err==c.errors){
            double cost=0;
            for(int j=0;j<int(finals.size());j++){
                int dis=0;
                for(int k=0;k<4;k++)dis+=sum(preds[i].z[k]^preds[j].z[k]);
                cost+=dis*exp(1.5*(c.errors-finals[j].err));
                c.picks++;
            }
            if(cost<best){best=cost;pick=i;}
        }
        return pick;
    }
};
}
extern "C" void route_solve(int n,const int*x,const int*y,int *dest,long long *work){
    routes::Puzzle p(n,x,y);
    p.rng.s^=0x166133ULL*n;
    if(p.singles){
        dest[0]=0;dest[1]=routes::idx(p.singles);
    }else{
        p.extract();
        routes::Solve s(p);
        s.search(384,24000);
        if(p.c.errors>0)s.search(160,64000);
        int pick=s.center();
        s.assignment(s.finals[pick].b,dest+1);
        dest[0]=1+p.staged;
        for(int j=0;j<int(p.known.size());j++){
            dest[31+2*j]=p.known[j].a;
            dest[32+2*j]=p.known[j].b;
        }
    }
    __builtin_memcpy(work,&p.c,sizeof(p.c));
}
extern "C" void call_route(int n,const int*x,const int*y,int *word,long long *out,int*log){
    routes::Puzzle p(n,x,y);
    p.rng.s^=0x23a41d37ULL*n;
    p.ask(word);
    if(!p.singles && (p.known.size()==6 || (p.staged && !p.known.empty() && n>=9))) {
        routes::Solve s(p);
        s.active(word,log);
    }
    __builtin_memcpy(out,&p.c,sizeof(p.c));
    for(int i=0;i<8;i++){log[i]=p.trace[i];log[8+i]=p.split[i];}
    for(int j=0;j<int(p.known.size());j++){
        log[16+2*j]=p.known[j].a;
        log[17+2*j]=p.known[j].b;
    }
}
