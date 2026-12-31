// Conventional partial-assignment search with online Bayesian regression.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace active {
using namespace std;
using Triple=array<int,3>;
using Vec=array<double,4>;
using Job=vector<int>;
using Labels=array<int,10>;
constexpr int powers[]={1,3,9,27,81,243,729,2187,6561,19683,59049};
constexpr int U=40950;
constexpr double NOISE=.25;
constexpr double neg=-1e100;

struct Work {
    int64_t children=0,impossible=0,duplicate=0,tests=0,trimmed=0,loose=0,
        nextcounts=0,designs=0,draws=0,simulations=0,offered=0,omitted=0,refit=0,
        choices=0,targets=0,predictions=0,repairs=0,cartesian=0,completion_draws=0,rate_draws=0,rate_clips=0;
};
struct Prior {
    vector<Labels> digits;
    vector<int> valid;
    vector<int> size[11],first[11];
    vector<Labels> partitions;
    void partition(Labels& row,int i,int used,Triple counts) {
        if(i==10) {
            sort(counts.begin(),counts.end());
            if(counts==Triple{3,3,4}) partitions.push_back(row);
            return;
        }
        for(int j=0;j<min(used+1,3);++j) {
            if(counts[j]==4)continue;
            row[i]=j; ++counts[j];
            partition(row,i+1,max(used,j+1),counts);
            --counts[j];
        }
    }
    Prior():digits(powers[10]) {
        for(int i=0;i<=10;++i) { size[i].resize(powers[i]); first[i].resize(powers[i]); }
        for(int code=0;code<powers[10];++code) {
            Triple h{};
            int v=code;
            for(int j=9;j>=0;--j) {
                digits[code][j]=v%3;
                ++h[v%3];
                v/=3;
            }
            if(*min_element(h.begin(),h.end())>=2) {
                for(int i=0;i<=10;++i) {
                    int p=code/powers[10-i];
                    if(size[i][p]++==0) first[i][p]=int(valid.size());
                }
                valid.push_back(code);
            }
        }
        Labels row{};
        partition(row,0,0,{});
        for(int j=0;j<10;++j)row[j]=j%3;
        partitions.push_back(row);
        if(valid.size()!=U||partitions.size()!=2101)throw runtime_error("prior");
    }
    int draw(int level,int prefix,mt19937& r)const {
        int n=size[level][prefix];
        return valid[first[level][prefix]+uniform_int_distribution<int>(0,n-1)(r)];
    }
};
const Prior& prior() { static const Prior p; return p; }

inline int count(const int* row,const Job& jobs,bool confirm) {
    int current=0,previous=2,n=0;
    for(int j:jobs) {
        int demand=row[j];
        if(demand!=2&&demand!=current&&(!confirm||demand==previous)) {
            current=demand; ++n;
        }
        previous=demand;
    }
    return n;
}
inline Triple fixed(const Labels& row,const Job& jobs) {
    Triple x{};
    for(int t:jobs) ++x[row[t]];
    return x;
}

inline double dot(const Vec& m,const Triple& x) {
    return m[0]+m[1]*x[0]+m[2]*x[1]+m[3]*x[2];
}

// Covariance in noise-variance units, upper triangle, row major.
struct Fit {
    Vec mean{10,3.5,3.5,3.5};
    double v[10]{64./3,0,0,0,64./3,0,0,64./3,0,64./3};
    double logp=0;
    Vec cross(const Triple& x)const {
        double a=x[0],b=x[1],c=x[2];
        return {v[0]+a*v[1]+b*v[2]+c*v[3],v[1]+a*v[4]+b*v[5]+c*v[6],
                v[2]+a*v[5]+b*v[7]+c*v[8],v[3]+a*v[6]+b*v[8]+c*v[9]};
    }
    void apply(const Triple& x,double y) {
        Vec u=cross(x);
        double d=1+dot(u,x),alpha=1/d,e=y-dot(mean,x);
        logp-=.5*log(d)+8*e*e*alpha;
        int at=0;
        for(int j=0;j<4;++j) {
            double b=u[j]*alpha;
            mean[j]+=b*e;
            for(int i=j;i<4;++i) v[at++]-=b*u[i];
        }
    }
    // Importance and Gaussian boundary approximation for uniform coefficients.
    double evidence()const {
        constexpr int ix[4]={0,4,7,9};
        double z=logp;
        for(int i=0;i<4;++i) {
            double d=abs(mean[i]-(i?3.5:10.)),gap=2-d;
            double variance=max(1.e-12,v[ix[i]]/16);
            z+=.375*min(4.,d*d);
            if(gap<0 || gap*gap<12*variance) {
                double a=gap/sqrt(variance);
                if(a< -6) z-=.5*a*a+log(-a)+.919;
                else z+=log(.5*erfc(-a*.7071067811865475));
            }
        }
        return z;
    }
    Vec sample(mt19937& r,normal_distribution<double>& gauss, Work& work)const {
        // Deterministic-order Cholesky, approximate bounded joint draw.
        double chol[4][4]{};
        int at=0;
        for(int i=0;i<4;++i)for(int j=i;j<4;++j) {
            double c=v[at++];
            for(int t=0;t<i;++t)c-=chol[i][t]*chol[j][t];
            chol[j][i]=i==j?sqrt(max(c,1.e-14)):c/chol[i][i];
        }
        Vec m=mean;
        for(int z=0;z<6;++z) {
            ++work.rate_draws;
            Vec d{};
            bool legal=true;
            for(int j=0;j<4;++j) {
                d[j]=gauss(r)*NOISE;
                double a=mean[j];
                for(int i=0;i<=j;++i)a+=chol[j][i]*d[i];
                double lo=j?1.5:8.;
                m[j]=max(lo,min(lo+4.,a));
                if(a!=m[j])legal=false;
            }
            if(legal)break;
            if(z==5)++work.rate_clips;
        }
        return m;
    }
};

struct Particle {
    Triple ids{};
    Fit fit;
    double weight=0;
};
inline bool stronger(const Particle& a,const Particle& b) {
    return a.weight==b.weight?a.ids<b.ids:a.weight>b.weight;
}
struct Recipe {
    int law=0; // 0 original, 1 rebind, 2 immediate, 3 confirm
    Triple ids{};
    bool operator<(const Recipe& x)const{return law==x.law?ids<x.ids:law<x.law;}
    bool operator==(const Recipe& x)const{return law==x.law&&ids==x.ids;}
    Triple eval(const Job& x)const {
        const auto& p=prior();
        if(law<2)return fixed(p.partitions[ids[0]],x);
        return {count(p.digits[ids[0]].data(),x,law==3),
                count(p.digits[ids[1]].data(),x,law==3),
                count(p.digits[ids[2]].data(),x,law==3)};
    }
};

struct Draw {
    Recipe rule;
    Vec mean;
    Vec sample;
};

struct Engine {
    int m=0,n=0,sign=1,cap;
    Work w;
    vector<Particle> bank[4];
    vector<Job> words;
    vector<double> y;
    double mass[4]{};
    mt19937 rng{681377};
    normal_distribution<double> normal;
    Engine(int size):cap(size) {
        Particle start;
        start.ids[0]=2100;
        start.weight=log(2.);
        bank[0].push_back(start);
        for(int j=0;j<2100;++j) {
            start.ids[0]=j;
            start.weight=-log(2100.);
            bank[1].push_back(start);
        }
        for(int k=2;k<=3;++k)bank[k].push_back(Particle{});
    }
    double prior_log(int level,Triple q)const {
        const auto& available=prior().size[level];
        int i=q[0],j=q[1],k=q[2];
        double a=available[i],b=available[j]-(i==j),c=available[k]-(i==k)-(j==k);
        if(!(a>0&&b>0&&c>0))return neg;
        int mult=(i==j&&j==k)?1:(i==j||j==k)?3:6;
        return log(a*b*c*mult)-log(double(U)*(U-1)*(U-2));
    }
    void trim(vector<Particle>& out,int limit) {
        if(int(out.size())<=limit)return;
        nth_element(out.begin(),out.begin()+limit,out.end(),stronger);
        w.trimmed+=out.size()-limit;
        out.resize(limit);
    }
    void update_dynamic(int kind,int target,const Job& x,double z) {
        auto& b=bank[kind];
        const auto& p=prior();
        int limit=cap;
        double top=neg;
        vector<int> values(powers[target]);
        for(int i=0;i<powers[target];++i)if(p.size[target][i]){
            values[i]=count(p.digits[i*powers[10-target]].data(),x,kind==3);
            ++w.nextcounts;
        }
        for(int m2=min(m+1,target);;m2++) {
            bool expand=m2>m;
            vector<Particle> updated;
            updated.reserve(min<int>(limit*2,int(b.size())*(expand?27:1)));
            const auto& feasible=p.size[m2];
            top=neg;
            double cutoff=neg;
            for(const auto& a:b) {
                auto add=[&](Triple t){
                    ++w.children;
                    double score=prior_log(m2,t);
                    if(score==neg){++w.impossible;return;}
                    Fit f=a.fit;
                    if(m2==target) {
                        ++w.tests;
                        f.apply({values[t[0]],values[t[1]],values[t[2]]},z);
                    }
                    if(score+f.logp+6<max(cutoff,top-38)) {++w.loose;return;}
                    score+=f.evidence();
                    top=max(top,score);
                    if(score<max(cutoff,top-38)) {++w.loose;return;}
                    updated.push_back({t,f,score});
                    if(int(updated.size())==2*limit) {
                        trim(updated,limit);
                        cutoff=max_element(updated.begin(),updated.end(),stronger)->weight;
                    }
                };
                w.cartesian+=expand?27:1;
                if(!expand) add(a.ids);
                else {
                    int lo=a.ids[0]*3,mid=a.ids[1]*3,hi=a.ids[2]*3;
                    for(int i=lo;i<lo+3;++i)if(feasible[i])
                        for(int j=max(i,mid);j<mid+3;++j)if(feasible[j])
                            for(int k=max(j,hi);k<hi+3;++k)if(feasible[k])add({i,j,k});
                }
            }
            auto end=remove_if(updated.begin(),updated.end(),[&](auto& a){return a.weight<top-38;});
            w.loose+=updated.end()-end;updated.erase(end,updated.end());
            trim(updated,limit);
            b.swap(updated);
            if(b.empty())throw runtime_error("empty beam");
            if(m2>=target)break;
        }
    }
    void append(Job x,double value) {
        if(n==0)sign=value<0?-1:1;
        double z=value*sign;
        y.push_back(z);words.push_back(x);
        int target=m;
        for(int j:x)target=max(target,j+1);
        if(target>m+2)throw runtime_error("probe order");
        for(int kind=0;kind<2;++kind)for(auto& a:bank[kind]) {
            a.fit.apply(fixed(prior().partitions[a.ids[0]],x),z);
            ++w.tests;
            a.weight=a.fit.evidence()+(kind?-log(2100.):log(2.));
        }
        for(int kind=2;kind<4;++kind)update_dynamic(kind,target,x,z);
        m=target;
        ++n;
        double peak=neg;
        for(auto& b:bank)for(auto& a:b)peak=max(peak,a.weight);
        double total=0;
        for(int k=0;k<4;++k) {
            mass[k]=0;
            for(auto& a:bank[k])mass[k]+=exp(a.weight-peak);
            total+=mass[k];
        }
        for(double& t:mass)t/=total;
    }
    vector<Draw> sample(int size) {
        vector<double> cumulative;
        vector<pair<int,const Particle*>> index;
        double peak=neg;
        for(auto& b:bank)for(auto& a:b)peak=max(peak,a.weight);
        double total=0;
        for(int k=0;k<4;++k)for(auto& a:bank[k]) {
            if(a.weight<peak-30)continue;
            total+=exp(a.weight-peak);
            cumulative.push_back(total);
            index.emplace_back(k,&a);
        }
        vector<Draw> out;
        out.reserve(size);
        for(int j=0;j<size;++j) {
            double u=uniform_real_distribution<double>(0,total)(rng);
            int where=min(int(index.size())-1,int(upper_bound(cumulative.begin(),cumulative.end(),u)-cumulative.begin()));
            auto [k,a]=index[where];
            Triple t=a->ids;
            if(k>=2&&m<10) {
                for(int h=0;h<3;h++) {
                    int id;
                    do {id=prior().draw(m,a->ids[h],rng);++w.completion_draws;}
                    while(find(t.begin(),t.begin()+h,id)!=t.begin()+h);
                    t[h]=id;
                }
            }
            out.push_back({{k,t},a->fit.mean,a->fit.sample(rng,normal,w)});
        }
        w.draws+=size;
        return out;
    }
    int integer(int q) {return uniform_int_distribution<int>(0,q-1)(rng);}
    Job offer(int k,int attempt) {
        int mode=attempt%10;
        int reps=(mode==0||mode==1||mode==3||mode==6)?2:1;
        int width=mode<2||mode==4?2:(mode==5?3:8/reps);
        int length=mode==8?2+integer(7):8;
        width=min(width,length/reps);
        Job slots(width);
        for(int& t:slots)t=integer(k);
        for(int j=0;j<k-m;j++)slots[j]=m+j;
        shuffle(slots.begin(),slots.end(),rng);
        Job out;
        for(int i=0;i<length;i++)out.push_back(slots[i/reps%width]);
        return out;
    }
    double entropy(const vector<Draw>& pool,const Job& x) {
        double hist[2][304]{};
        int n=pool.size();
        for(const auto& d:pool) {
            auto f=d.rule.eval(x);
            double means[2]={dot(d.mean,f),dot(d.sample,f)};
            for(int j=0;j<2;++j) {
                double val=max(0.,min(302.,2.*means[j]));
                int b=int(val);
                double t=val-b;
                hist[j][b]+=1.-t;
                hist[j][b+1]+=t;
            }
        }
        double z[2]={};
        for(int j=0;j<2;j++)
            for(double c:hist[j])if(c>0)z[j]-=(c/n)*log(c/n);
        w.simulations+=n;++w.designs;
        // Both structural spread and uncertainty in the continuous prices matter.
        return .45*z[0]+.55*z[1];
    }
    Job propose(double* stats) {
        constexpr int next[]={0,1,3,4,4,5,6,6,7,8,8,9,10,10,10,10};
        int level=n<16?next[n]:10;
        if(level<m||level>m+2)throw runtime_error("alphabet");
        auto coarse=sample(384);
        vector<Job> menu;
        for(int i=0;i<1400;++i) {
            Job v=offer(level,i);
            if(find(words.begin(),words.end(),v)==words.end())menu.push_back(v);
            ++w.offered;
        }
        sort(menu.begin(),menu.end());
        menu.erase(unique(menu.begin(),menu.end()),menu.end());
        w.omitted+=1400-menu.size();
        vector<pair<double,int>> ranked;
        for(int i=0;i<int(menu.size());++i)ranked.emplace_back(-entropy(coarse,menu[i]),i);
        sort(ranked.begin(),ranked.end());
        // Coordinate refinements include both single and paired job edits.
        // Preserve the ordered alphabet commitment whenever it is expanded.
        vector<Job> extra;
        int old=menu.size();
        for(int j=0;j<min(6,old);++j) {
            const auto& initial=menu[ranked[j].second];
            for(int pos=0;pos<int(initial.size());++pos)for(int token=0;token<level;token++)
                for(int span=1;span<=2&&pos+span<=int(initial.size());++span) {
                    ++w.offered;
                    ++w.omitted;
                    Job t=initial;
                    fill_n(t.begin()+pos,span,token);
                    bool valid=true;
                    for(int h=m;h<level;h++)if(find(t.begin(),t.end(),h)==t.end())valid=false;
                    if(valid&&!binary_search(menu.begin(),menu.end(),t)&&
                        find(words.begin(),words.end(),t)==words.end())extra.push_back(t);
                }
        }
        sort(extra.begin(),extra.end());
        extra.erase(unique(extra.begin(),extra.end()),extra.end());
        w.omitted-=extra.size();
        for(auto& v:extra) {
            ranked.emplace_back(-entropy(coarse,v),int(menu.size()));
            menu.push_back(std::move(v));
        }
        sort(ranked.begin(),ranked.end());
        auto full=sample(2048);
        int which=-1;
        double best=neg;
        for(int j=0;j<min(96,int(ranked.size()));++j) {
            int i=ranked[j].second;
            double v=entropy(full,menu[i]);
            if(v>best){best=v;which=i;}
        }
        if(which<0)throw runtime_error("no valid word");
        stats[0]=best;stats[1]=menu.size();
        for(int i=0;i<4;++i)stats[2+i]=mass[i];
        return menu[which];
    }
    Vec head(const Recipe& r) {
        ++w.refit;
        double h[4][5]{};
        for(int i=0;i<n;++i) {
            Triple x=r.eval(words[i]);
            Vec f{1.,double(x[0]),double(x[1]),double(x[2])};
            for(int j=0;j<4;++j) {
                for(int a=0;a<4;++a)h[j][a]+=f[j]*f[a];
                h[j][4]+=f[j]*y[i];
            }
        }
        for(int k=1;k<4;k++){h[k][k]+=.1;h[k][4]+=.35;}
        for(int i=0;i<4;i++) {
            double u=1./h[i][i];
            for(int j=i;j<5;j++)h[i][j]*=u;
            for(int l=0;l<4;l++)if(l!=i) {
                double b=h[l][i];
                for(int j=i;j<5;j++)h[l][j]-=b*h[i][j];
            }
        }
        return {h[0][4],h[1][4],h[2][4],h[3][4]};
    }
    static void canonicalize(Recipe& r) {
        if(r.law>=2)sort(r.ids.begin(),r.ids.end());
    }
    Recipe choose(double* stats) {
        if(m!=10)throw runtime_error("incomplete active schedule");
        constexpr int cases=384,samples=1536;
        auto posterior=sample(samples);
        vector<Job> ex;
        vector<vector<double>> truths(cases);
        for(int i=0;i<cases;++i) {
            int length=12+integer(21);
            Job v;
            while(int(v.size())<length) {
                int job=integer(10),dur=i%2?integer(3)+1:1;
                for(int t=0;t<dur&&int(v.size())<length;++t)v.push_back(job);
            }
            for(const auto& d:posterior)truths[i].push_back(dot(d.sample,d.rule.eval(v)));
            sort(truths[i].begin(),truths[i].end());
            ex.push_back(v);
        }
        w.targets+=cases;w.predictions+=cases*samples;
        vector<Recipe> menu;
        for(int i=0;i<384;i++)menu.push_back(posterior[i].rule);
        for(int law=0;law<4;law++) {
            auto& b=bank[law];
            int cnt=min(64,int(b.size()));
            partial_sort(b.begin(),b.begin()+cnt,b.end(),stronger);
            if(mass[law]>=1.e-6||law==0)for(int j=0;j<cnt;++j)menu.push_back({law,b[j].ids});
        }
        vector<pair<int,Recipe>> scores;
        vector<Recipe> seen;
        for(int round=0;round<3;++round) {
            sort(menu.begin(),menu.end());
            w.choices+=menu.size();
            auto last=unique(menu.begin(),menu.end());
            w.duplicate+=menu.end()-last;
            menu.erase(last,menu.end());
            for(const auto& choice:menu) {
                if(binary_search(seen.begin(),seen.end(),choice)){++w.duplicate;continue;}
                auto b=head(choice);
                int credit=0;
                for(int j=0;j<cases;++j) {
                    double p=dot(b,choice.eval(ex[j]));
                    const auto& s=truths[j];
                    credit+=upper_bound(s.begin(),s.end(),p+2.5)-lower_bound(s.begin(),s.end(),p-2.5);
                }
                scores.emplace_back(-credit,choice);
                w.predictions+=cases;
            }
            sort(scores.begin(),scores.end());
            if(round==2)break;
            seen.insert(seen.end(),menu.begin(),menu.end());sort(seen.begin(),seen.end());
            menu.clear();
            for(int j=0;j<min(8,int(scores.size()));j++) {
                Recipe q=scores[j].second;
                if(q.law<2)continue;
                for(int sw=0;sw<3;++sw)for(int t=0;t<10;++t) {
                    int old=prior().digits[q.ids[sw]][t];
                    for(int v=0;v<3;++v)if(v!=old) {
                        ++w.repairs;
                        Recipe u=q;
                        u.ids[sw]+=(v-old)*powers[9-t];
                        if(!prior().size[10][u.ids[sw]])continue;
                        canonicalize(u);
                        if(u.ids[0]!=u.ids[1]&&u.ids[1]!=u.ids[2])menu.push_back(u);
                    }
                }
            }
        }
        stats[0]=-scores.front().first;
        stats[1]=cases*samples;
        for(int i=0;i<4;i++)stats[2+i]=mass[i];
        return scores.front().second;
    }
};
}

extern "C" {
void* coa_create(int limit) {
    try {return new active::Engine(limit);}catch(...){return nullptr;}
}
void coa_close(void* p) {delete static_cast<active::Engine*>(p);}
int coa_append(void* p,const int* tokens,int len,double z) {
    try {
        if(!p||len<0||len>8||!std::isfinite(z))return 1;
        for(int i=0;i<len;i++)if(tokens[i]<0||tokens[i]>=10)return 1;
        auto& e=*static_cast<active::Engine*>(p);
        if(e.n>=32)return 1;
        e.append(active::Job(tokens,tokens+len),z);return 0;
    }catch(...){return 2;}
}
int coa_ask(void* p,int* out,double* stats) {
    try {
        auto& e=*static_cast<active::Engine*>(p);
        if(e.n<2||e.n>=32)return -1;
        auto word=e.propose(stats);
        std::copy(word.begin(),word.end(),out);return word.size();
    }catch(...){return -1;}
}
int coa_choose(void* p,int* out,double* stats) {
    try {
        auto& e=*static_cast<active::Engine*>(p);
        auto model=e.choose(stats);
        if(model.law>=2) {
            for(int j=0;j<3;j++)for(int t=0;t<10;t++) {
                int v=active::prior().digits[model.ids[j]][t]; out[j*10+t]=v==2?-1:v;
            }
        }else std::copy_n(active::prior().partitions[model.ids[0]].data(),10,out);
        return model.law;
    }catch(...){return -1;}
}
void coa_stats(void* p,int64_t* dst) {
    auto& e=*static_cast<active::Engine*>(p);
    auto& w=e.w;
    int64_t data[]={w.children,w.impossible,w.duplicate,w.tests,w.trimmed,w.loose,w.nextcounts,
                    w.designs,w.draws,w.simulations,w.offered,w.omitted,w.refit,w.choices,
                    w.targets,w.predictions,w.repairs,w.cartesian,w.completion_draws,w.rate_draws,w.rate_clips,e.m,e.n,int64_t(e.bank[2].size()),int64_t(e.bank[3].size())};
    std::copy(std::begin(data),std::end(data),dst);
}
}
