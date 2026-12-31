// Conditional expansion on signed rotation catalogues and finite query design.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>
namespace {
using namespace std;
using U=uint64_t;
using I=uint8_t;
using Keys=array<I,13>;
using M=array<int,9>;
using Random=mt19937_64;
constexpr int laws[4]={1,24,48,96};
constexpr double variance=.32*.32,den=2*variance;
constexpr int WIDTH=8192;
constexpr int NMAX=256;
struct Tables{
    M mat[48]{};
    I next[96][48]{};
    Tables(){
        array<int,3> a{0,1,2};
        int q=0;
        do{
            int rev=(a[0]>a[1])+(a[0]>a[2])+(a[1]>a[2]);
            for(int k=0;k<8;k++){
                if((__builtin_popcount(k)+rev)%2)continue;
                for(int j=0;j<3;j++)mat[q][3*a[j]+j]=k>>(2-j)&1?-1:1;
                q++;
            }
        }while(next_permutation(a.begin(),a.end()));
        copy_n(mat,24,mat+24);
        I mul[24][24];
        for(int i=0;i<24;i++)for(int j=0;j<24;j++){
            M c{};
            for(int v=0;v<9;v++)for(int k=0;k<3;k++)
                c[v]+=mat[i][3*(v/3)+k]*mat[j][v%3+3*k];
            mul[i][j]=I(find(mat,mat+24,c)-mat);
        }
        for(int m=0;m<96;m++)for(int s=0;s<48;s++){
            int latch=s/24,rot=s%24;
            bool left=(m/24%2)^latch;
            next[m][s]=I((left?mul[m%24][rot]:mul[rot][m%24])+24*(latch^(m/48)));
        }
    }
    inline int after(int law,const Keys&basis,int s,int key) const{
        return law>=2?next[basis[key]][s]:key?basis[key]:s;
    }
};
struct Obs{
    int n=0;double y=0,yy=0;
    void add(double v){n++;y+=v;yy+=v*v;}
};
struct Moments{
    int z=0,zz=0;double zy=0;
    void add(int v,double t){z+=v;zz+=v*v;zy+=v*t;}
};
struct Line{double g,b,sse;};
Line estimate(const Obs&o,const Moments&t,bool bound){
    double v=o.n*t.zz-t.z*t.z, u=o.n*t.zy-t.z*o.y;
    double g=v>0?u/v:0;
    if(bound)g=(g<0?-1:1)*clamp(abs(g),.90,1.10);
    double b=(o.y-g*t.z)/o.n;
    if(bound&&abs(b)>.3){
        b=clamp(b,-.3,.3);
        if(t.zz){
            double q=(t.zy-b*t.z)/t.zz;
            g=(g<0?-1:1)*clamp(g<0?-q:q,.90,1.10);
        }
    }
    return {g,b,o.yy+b*(o.n*b-2*o.y)+g*(g*t.zz+2*b*t.z-2*t.zy)};
}
double optimum(const Obs&o,const Moments&t,int sign){
    double v=o.n*t.zz-t.z*t.z,u=o.n*t.zy-t.z*o.y;
    double slope=sign*clamp(v?sign*u/v:0.,.90,1.10);
    double intercept=(o.y-slope*t.z)/o.n;
    if(abs(intercept)>.3){
        intercept=clamp(intercept,-.3,.3);
        if(t.zz)slope=sign*clamp(sign*(t.zy-intercept*t.z)/t.zz,.90,1.10);
    }
    return o.yy+intercept*(o.n*intercept-2*o.y)+slope*(slope*t.zz+2*intercept*t.z-2*t.zy);
}
struct Record{
    Keys basis{};
    I multiplicity=0;
    Moments acc;
    double criterion=0;
    U tie=0;
};
inline U mix(U h,unsigned q){
    U t=h+0x9e3779b97f4a7c15ULL+q;
    t=(t^(t>>30))*0xbf58476d1ce4e5b9ULL;
    t=(t^(t>>27))*0x94d049bb133111ebULL;
    return t^(t>>31);
}
bool before(const Record&a,const Record&b){
    return a.criterion!=b.criterion?a.criterion<b.criterion:a.tie<b.tie;
}
struct Hypothesis{
    int law;
    Record r;
    Line c;
    double logp;
};
struct Chunk{int begin,from,end;};
struct Fit{
    Tables T;
    int n;
    array<int,NMAX> key{},sensor{};
    const double*y;
    U* bill;
    int active=0;
    array<int,4096> visits{};
    array<int,12> order{};
    Obs all;
    double bound[3][NMAX][3]{};
    vector<Hypothesis> options;
    Fit(int n_,int*x,double*y_,U*bill_):n(n_),y(y_),bill(bill_){
        for(int i=0;i<n*8;i++){
            key[i]=x[i]/9;
            sensor[i]=x[i]%9;
            all.add(y[i]);
            for(int v=-1;v<=1;v++){
                for(int s=0;s<2;s++){
                    double e=max(0.,abs(y[i]-(s?-v:v))-(v?.4:.3));
                    bound[s][i][v+1]=e*e;
                }
                bound[2][i][v+1]=min(bound[0][i][v+1],bound[1][i][v+1]);
            }
        }
        // A tick is released as soon as its complete command prefix is known.
        for(int h=0;h<8*n;h+=8){
            int mask=0,seen=0;
            for(int i=h;i<h+8;i++){
                if(key[i]){mask|=1<<(key[i]-1);seen=0;}
                visits[mask]+=(seen>>sensor[i]&1)?1:3;
                seen|=1<<sensor[i];
            }
            active|=mask;
        }
        for(int k=1;k<4096;k<<=1)
            for(int s=0;s<4096;s++)if(s&k)visits[s]+=visits[s^k];
        array<int,4096> benefit{},last{};
        for(int s=1;s<=active;s++)if((s&active)==s){
            for(int u=s;u;u&=u-1){
                int k=__builtin_ctz(u);
                int gain=benefit[s^(1<<k)]+visits[s];
                bill[0]++;
                if(gain>benefit[s]){benefit[s]=gain;last[s]=k;}
            }
        }
        int cur=active;
        for(int k=__builtin_popcount(active)-1;k>=0;k--){
            order[k]=last[cur]+1;
            cur^=1<<last[cur];
        }
    }
    Moments run(int law,const Keys& k) {
        Moments t;
        for(int j=0;j<n;j++){
            int s=0;
            for(int i=8*j;i<8*j+8;i++){
                s=T.after(law,k,s,key[i]);
                t.add(T.mat[s][sensor[i]],y[i]);
            }
        }
        bill[1]+=8*n;
        return t;
    }
    void add(int law,Record r){
        auto c=estimate(all,r.acc,true);
        int d=__builtin_popcount(active);
        double det=max(1,all.n*r.acc.zz-r.acc.z*r.acc.z);
        double factor=log(min(1.,2*acos(-1.)*variance/(.12*sqrt(det))));
        double lp=-c.sse/den+factor-log(2.)-d*log(double(laws[law]))+r.multiplicity*log(2.);
        options.push_back({law,r,c,lp});
    }
    void known(){
        Record r;
        iota(r.basis.begin(),r.basis.end(),0);
        r.acc=run(0,r.basis);
        for(double s:{-1.,1.}){
            double loss=all.yy+r.acc.zz-2*s*r.acc.zy;
            options.push_back({0,r,{s,0.,loss},-loss/den});
        }
    }
    template<int law> void expand(int width,int*rows=nullptr,int*trim=nullptr){
        auto jump=[&](int s,int k,int a){
            if constexpr(law==1)return k?a:s;
            return int(T.next[a][s]);
        };
        Obs o;
        Record start;
        array<int,32> pos{};
        for(int j=0;j<n;j++){
            int h=j*8;
            while(h<8*j+8&&!key[h]){
                start.acc.add(T.mat[0][sensor[h]],y[h]);o.add(y[h++]);
            }
            pos[j]=h;
        }
        vector<Record> fringe(1,start),next;
        int mask=0;
        for(int p=0;p<12&&order[p];p++){
            const Obs prefix_data=o;
            int v=order[p];
            mask|=1<<(v-1);
            array<Chunk,32> parts{};
            int pc=0,prefix=0;
            for(int j=0;j<n;j++){
                int h=pos[j];
                if(h==8*j+8||key[h]!=v)continue;
                int m=h;
                while(m<8*j+8&&(!key[m]||(mask>>(key[m]-1)&1)))o.add(y[m++]);
                parts[pc++]={8*j,h,m};
                pos[j]=m;
                prefix+=h-8*j;
            }
            next.clear();
            next.reserve(2*width+96);
            double cut=1e99;
            const bool permit=all.yy<1e7;
            U attempted=0,steps=0,collapsed=0,bounded=0;
            for(auto&t:fringe){
                if(int(next.size())>=2*width){
                    nth_element(next.begin(),next.begin()+width,next.end(),before);
                    cut=min(cut,next[width].criterion+1.e-6);
                    next.resize(width);
                }
                double hi=optimum(prefix_data,t.acc,1),lo=optimum(prefix_data,t.acc,-1);
                double allow=permit?cut+den*log(2.)*(t.multiplicity+1):1.e99;
                int pattern=hi>allow?1:(lo>allow?0:2);
                auto limits=bound[pattern];
                double room=allow-min(hi,lo);
                int prior[32];
                for(int j=0;j<pc;j++){
                    int s=0;
                    for(int i=parts[j].begin;i<parts[j].from;i++)
                        s=jump(s,key[i],t.basis[key[i]]);
                    prior[j]=s;
                }
                steps+=prefix;
                for(int a=0;a<laws[law];a++){
                    // The identity always commutes, so one side bit is free.
                    if(law>=2&&a%48==24){collapsed++;continue;}
                    attempted++;
                    Record z=t;
                    z.basis[v]=a;
                    if(law>=2&&a%24==0)z.multiplicity++;
                    double residual=room;
                    for(int j=0;j<pc;j++){
                        int s=prior[j];
                        for(int i=parts[j].from;i<parts[j].end;i++){
                            s=jump(s,key[i],z.basis[key[i]]);
                            int entry=T.mat[s][sensor[i]];
                            residual-=limits[i][entry+1];
                            z.acc.add(entry,y[i]);
                        }
                        steps+=parts[j].end-parts[j].from;
                        if(residual<0)break;
                    }
                    if(residual<0){bounded++;continue;}
                    z.tie=mix(t.tie,a);
                    z.criterion=estimate(o,z.acc,true).sse-den*log(2.)*z.multiplicity;
                    next.push_back(z);
                }
            }
            bill[2]+=attempted;bill[3]+=steps;bill[4]+=collapsed;bill[15]+=bounded;
            if(int(next.size())>width){
                nth_element(next.begin(),next.begin()+width,next.end(),before);
                next.resize(width);
            }
            bill[5]+=attempted-next.size();
            if(trim)trim[p]=int(attempted-next.size());
            if(rows)rows[p]=int(next.size());
            sort(next.begin(),next.end(),before);
            swap(fringe,next);
        }
        for(auto&r:fringe)add(law,r);
    }
    void fit(int scale,int*counts=nullptr){
        known();
        int *p=counts;
        expand<1>(scale>1?384:96,p,p?p+12:nullptr);
        p=counts?counts+24:nullptr;
        expand<2>(scale>1?WIDTH/2:256,p,p?p+12:nullptr);
        p=counts?counts+48:nullptr;
        expand<3>(scale>1?WIDTH:384,p,p?p+12:nullptr);
    }
    void sort_by_mass(){
        stable_sort(options.begin(),options.end(),[](auto&a,auto&b){
            if(a.logp!=b.logp)return a.logp>b.logp;
            return a.r.tie<b.r.tie;
        });
    }
    // Draw a deterministic stratification with replacement. Fill unmeasured
    // keys from their prior without learning from the next answer.
    vector<Hypothesis> sample(int m,double temp,Random&rng){
        double total=0;
        vector<double> cdf;
        for(auto&h:options){
            total+=exp((h.logp-options[0].logp)/temp);
            cdf.push_back(total);
        }
        vector<Hypothesis> set;
        double jitter=((rng()>>11)+.5)*0x1.0p-53;
        for(int i=0;i<m;i++){
            double d=(i+jitter)*total/m;
            int k=min(int(options.size())-1,int(lower_bound(cdf.begin(),cdf.end(),d)-cdf.begin()));
            auto h=options[k];
            if(h.law){
                for(int j=1;j<=12;j++)if(!(active>>(j-1)&1))
                    h.r.basis[j]=rng()%laws[h.law];
            }
            set.push_back(h);
        }
        return set;
    }
};
void output(const Hypothesis&w,int*out){
    out[0]=w.law;
    for(int i=1;i<=12;i++)out[i]=w.r.basis[i];
}
struct Solver:Fit{
    using Fit::Fit;
    Random rng{583237};
    static constexpr int length=14*48;
    array<int,length> act{},which{};
    int path(const Hypothesis&m,int z,int k){
        return T.after(m.law,m.r.basis,z,k);
    }
    array<int,length> render(const Hypothesis&m){
        int s=0;
        array<int,length> pred;
        for(int j=0;j<length;j++){
            if(act[j]&16)s=0;
            s=path(m,s,act[j]&15);
            pred[j]=T.mat[s][which[j]];
        }
        bill[6]+=length;
        return pred;
    }
    void solve(int*out,int*diagnostic,double*summary){
        fit(2,diagnostic);
        sort_by_mass();
        copy(order.begin(),order.end(),diagnostic+72);
        output(options.front(),out+13);
        auto draws=sample(192,1.,rng);
        double mass=0;
        for(auto&h:options){
            double w=exp(h.logp-options[0].logp);
            mass+=w;summary[h.law]+=w;
        }
        for(int i=0;i<4;i++)summary[i]/=mass;
        summary[4]=1/mass;
        summary[5]=options.front().c.sse;
        int j=0;
        for(int word=0;word<48;word++)for(int t=0;t<(word%2?16:12);t++){
            act[j]=rng()%13+(t?0:16);which[j++]=rng()%9;
        }
        vector<array<int,length>> labels;
        vector<double> avg;
        array<array<int,3>,length> freq{};
        for(auto&h:draws){
            auto a=render(h);
            for(int i=0;i<length;i++)freq[i][a[i]+1]++;
            labels.push_back(a);
        }
        auto guess=options[0];
        auto quality=[&](const array<int,length>&a){
            int z=0;
            for(int i=0;i<length;i++){
                auto&s=freq[i];
                z+=s[a[i]+1]*2+(a[i]?s[1]:s[0]+s[2]);
            }
            bill[7]++;
            return z;
        };
        int maxscore=quality(render(guess));
        for(int i=0;i<int(draws.size());i++){
            int q=quality(labels[i]);
            if(q>maxscore){guess=draws[i];maxscore=q;}
        }
        output(guess,out+26);
        int denom=2*length*int(draws.size());
        summary[6]=double(maxscore)/denom;
        for(int pass=0;pass<3&&guess.law;pass++){
            int previous=maxscore;
            for(int m=1;m<=12;m++){
                bool used[96]{};
                used[guess.r.basis[m]]=true;
                for(auto&h:draws){
                    int a=h.r.basis[m];
                    if(h.law!=guess.law||used[a])continue;
                    used[a]=true;
                    auto trial=guess;
                    trial.r.basis[m]=a;
                    int score=quality(render(trial));
                    if(score>maxscore){guess=trial;maxscore=score;}
                }
            }
            if(previous==maxscore)break;
        }
        summary[7]=double(maxscore)/denom;
        summary[8]=estimate(all,run(guess.law,guess.r.basis),false).sse;
        output(guess,out);
    }
};
}
extern "C" void reconstruct(int n,int*x,double*y,U*ledger,int*result,int*stats,double*summary){
    Solver s(n,x,y,ledger);
    s.solve(result,stats,summary);
}

namespace {
struct Buyer:Fit{
    using Fit::Fit;
    static constexpr int count=112, pairs=count*(count-1)/2, width=8;
    struct Node{
        array<int,8> seq{};
        array<I,count> pose{};
        array<float,pairs> conf{};
        double gain=0;
    };
    struct Variant{int p,k,c;double gain;};
    vector<Hypothesis> tests;
    double gains[48][48][9];
    float factor[48][48][9];
    Random rng;
    void setup(){
        rng.seed(337420+127*n);
        for(int i=0;i<48;i++)for(int j=0;j<48;j++)for(int k=0;k<9;k++){
            int d=(i<24?1:-1)*T.mat[i%24][k]-(j<24?1:-1)*T.mat[j%24][k];
            double q=exp(-1.18*d*d);
            gains[i][j][k]=1-q;
            factor[i][j][k]=float(q);
        }
    }
    using Pose=array<I,count>;
    Pose forward(const Node&prior,int k){
        Pose poses;
        for(int a=0;a<count;a++){
            auto&h=tests[a];
            poses[a]=I(T.after(h.law,h.r.basis,prior.pose[a],k));
        }
        bill[9]+=count;
        return poses;
    }
    inline I oriented(I q,int i) const{
        return (q%24)+24*(tests[i].c.g<0);
    }
    void search(int limit,int*output,double*pre,double*meta){
        vector<Node> beam(1);
        beam[0].conf.fill(1);
        for(int depth=0;depth<8;depth++){
            vector<Variant> options;
            for(int p=0;p<int(beam.size());p++){
                auto&node=beam[p];
                for(int key=0;key<=limit;key++){
                    if(n<13&&depth==1&&node.seq[0]/9!=limit&&key!=limit)continue;
                    auto pose=forward(node,key);
                    for(int j=0;j<count;j++)pose[j]=oriented(pose[j],j);
                    double gain[9]{};
                    int ix=0;
                    for(int i=0;i<count;i++)for(int j=0;j<i;j++){
                        double score=node.conf[ix++];
                        if(pose[i]==pose[j]||score<1.e-8)continue;
                        const double* d=gains[pose[i]][pose[j]];
                        for(int c=0;c<9;c++)gain[c]+=d[c]*score;
                    }
                    for(int c=0;c<9;c++)options.push_back({p,key,c,node.gain+gain[c]});
                    bill[10]+=9;bill[11]+=pairs;
                }
            }
            stable_sort(options.begin(),options.end(),[](const Variant&a,const Variant&b){return a.gain>b.gain;});
            vector<Node> next;
            next.reserve(width);
            // Avoid filling the input beam with relabelings of one partition.
            for(auto &v:options){
                bool similar=false;
                for(auto&u:next)if(u.seq[depth]/9==v.k&&abs(u.gain-v.gain)<1.e-8)similar=true;
                if(similar){bill[12]++;continue;}
                auto &parent=beam[v.p];
                next.push_back(parent);
                auto &child=next.back();
                child.pose=forward(parent,v.k);
                child.gain=v.gain;
                child.seq[depth]=9*v.k+v.c;
                int ix=0;
                for(int i=0;i<count;i++)for(int j=0;j<i;j++){
                    int a=oriented(child.pose[i],i),b=oriented(child.pose[j],j);
                    child.conf[ix++]*=factor[a][b][v.c];
                }
                bill[13]+=pairs;
                if(next.size()==width)break;
            }
            meta[3+depth]=next.front().gain/pairs;
            beam.swap(next);
        }
        auto result=beam.front().seq;
        if(beam.front().gain==0){
            for(int j=0;j<8;j++)result[j]=int(rng()%(9*(limit+1)));
            if(n<13)result[1]=9*limit+int(rng()%9);
        }
        copy(result.begin(),result.end(),output);
        for(auto&h:tests){
            int s=0;
            for(int t=0;t<8;t++){
                s=T.after(h.law,h.r.basis,s,result[t]/9);
                pre[t]+=(h.c.g*T.mat[s][result[t]%9]+h.c.b)/count;
            }
        }
        bill[14]+=count*8;
    }
    void choose(int*word,double*pre,double*meta){
        setup();
        fit(1);
        sort_by_mass();
        double temp=n<13?1.08:clamp((options[0].logp-options[5].logp)/4.,1.,5.);
        tests=sample(count,temp,rng);
        if(n<13){
            int base=rng()%96;
            for(int i=0;i<count;i++){
                auto &v=tests[i];
                if(v.law)v.r.basis[n]=(base+31*i)%laws[v.law];
            }
        }
        double norm=0;
        for(auto&h:options)norm+=exp(h.logp-options[0].logp);
        meta[0]=1/norm;
        meta[1]=temp;
        meta[2]=options.front().law;
        bill[8]+=options.size();
        search(min(n,12),word,pre,meta);
    }
};
}
extern "C" void design(int n,int*x,double*y,U*ledger,int*word,double*pre,double*meta){
    Buyer b(n,x,y,ledger);
    b.choose(word,pre,meta);
}
