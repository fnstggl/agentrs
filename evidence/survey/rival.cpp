// Conventional toroidal sign inference. Single process C++17, no entropy source or fitted weights.
#include <array>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstdint>
#include <vector>
#include <map>
#include <stdexcept>

namespace {
using namespace std;
constexpr int SIDE=24,N=SIDE*SIDE;
constexpr double PI=3.14159265358979323846;
using Real=array<double,N>;
using Tag=array<int,N>;
using Bits=array<int8_t,N>;
using Path=array<int,13>;
using U=uint64_t;
inline int cell(int x,int y){return ((y+24)%24)*24+((x+24)%24);}
inline int offset(int i,int dx,int dy){return cell(i%24+dx,i/24+dy);}
inline int step(int i,int d){
 constexpr int dx[]={1,0,-1,0,0},dy[]={0,1,0,-1,0};
 return offset(i,dx[d],dy[d]);
}
struct RNG {
 U s;double saved=0;bool has=false;
 U raw(){U k=(s+=0x9e3779b97f4a7c15ull);
   k=(k^(k>>30))*0xbf58476d1ce4e5b9ull;k=(k^(k>>27))*0x94d049bb133111ebull;return k^(k>>31);}
 int pick(int n){return int(raw()%n);}
 double u(){return ((raw()>>12)+.5)*0x1p-52;}
 double normal(){
  if(has){has=false;return saved;}
  double a,b,v;
  do{a=2*u()-1;b=2*u()-1;v=a*a+b*b;}while(v<=0||v>=1);
  double k=sqrt(-2*log(v)/v);
  has=true;saved=b*k;return a*k;
 }
 template<typename T>void shuffle(vector<T>& v){for(int j=int(v.size())-1;j>0;j--)swap(v[j],v[pick(j+1)]);}
};
struct Work{
 double n[40]={};
};
enum {ORDERS,LINES,KEYS,LAG,RUN,V_SEEN,V_SETS,M_SEEN,M_SETS,
      CHAINS,FLIGHTS,REFLECTIONS,HITCAP,RESET,SAMPLES,NORMALS,SMC_STEPS,SMC_RESAMPLED,SMC_DRAWS,
      PHASES,GOAL_EDGES,SPIN_STARTS,SPIN_FLIPS,BUY_MODE,BUY_NODES,BUY_SCORE,PAID_MISS,
      LOG_LAG,LOG_RUN,HELD,PHASE_LARGEST,REGULARIZED,FALLBACK};
struct Graph{
 Tag comp{},phase{};
 vector<int> sites;
 vector<vector<int>> groups;
 bool valid=true;
 Graph(){comp.fill(-1);}
 int count()const{return int(groups.size());}
};
struct Record{
 int n;
 vector<Path> x;
 vector<array<int,12>> y;
 Record(int k,const int*X,const int*Y):n(k),x(n),y(n){
  for(int i=0;i<n;i++){
   copy(X+i*13,X+i*13+13,x[i].begin());
   for(int j=0;j<12;j++)y[i][j]=abs(Y[i*12+j])-1;
  }
 }
 template<typename F> void edges(int law,F f)const{
  for(int i=2;i<n;i++){
   int v=x[i][0],a=v,b=v,r=v,previous=-1;
   for(int j=0;j<12;j++){
    int d=x[i][1+j];if(d!=previous)r=v;
    previous=d;v=step(v,d);
    f(law==2?a:r,v,y[i][j]?-1:1);a=b;b=v;
   }
  }
 }
 int loss(int law,int key,const Bits& s)const{
  int err=0;
  if(law<2){
   for(int i=2;i<n;i++)for(int j=0;j<12;j++)err+=int(law&&x[i][j+1]==key)!=y[i][j];
  }else edges(law,[&](int a,int b,int v){err+=s[a]*s[b]!=v;});
  return err;
 }
 Graph graph(int law)const{
  Graph g;array<vector<pair<int,int>>,N> row;
  edges(law,[&](int a,int b,int d){row[a].push_back({b,d});row[b].push_back({a,d});});
  for(int i=0;i<N;i++)if(!row[i].empty()&&g.comp[i]<0){
   int c=g.count();g.groups.emplace_back();auto &q=g.groups.back();
   q.push_back(i);g.phase[i]=1;g.comp[i]=c;
   for(int j=0;j<int(q.size());j++){
    int p=q[j];g.sites.push_back(p);
    for(auto [u,d]:row[p]){
     if(g.comp[u]<0){g.comp[u]=c;g.phase[u]=g.phase[p]*d;q.push_back(u);}
     else if(g.phase[u]!=g.phase[p]*d)g.valid=false;
    }
   }
  }
  return g;
 }
};
struct GP{
 vector<Real> covariance;
 array<double,13> kernel;
 GP():covariance(N){
  double d=0;
  for(int j=-6;j<=6;j++){
   double a=exp(-double(j*j)/4.5);kernel[j+6]=a;d+=a*a;
  }
  for(double &a:kernel)a/=sqrt(d);
  double k[24]={};
  for(int i=0;i<=12;i++)for(int j=0;j<=12;j++)k[(i-j+24)%24]+=kernel[i]*kernel[j];
  for(int i=0;i<N;i++)for(int j=0;j<N;j++)
   covariance[i][j]=k[(i%24-j%24+24)%24]*k[(i/24-j/24+24)%24];
 }
 void velocity(RNG&r,Real&v){
  Real x,y;
  for(double&u:x)u=r.normal();
  for(int i=0;i<N;i++){
   double t=0;
   for(int j=-6;j<=6;j++)t+=kernel[j+6]*x[offset(i,j,0)];
   y[i]=t;
  }
  for(int i=0;i<N;i++){
   double t=0;
   for(int j=-6;j<=6;j++)t+=kernel[j+6]*y[offset(i,0,j)];
   v[i]=t;
  }
 }
};
// Sequential orthant importance sampling for relations between disjoint patches.
struct Orientation{
 vector<int> signs;
 int keep;
};
double positive(double bound,RNG&r){
 if(bound<=0){
  double v;do v=r.normal();while(v<bound);return v;
 }
 // Normal tail proposal by a translated exponential.
 double a=(bound+sqrt(bound*bound+4))/2;
 for(;;){
  double v=bound-log(r.u())/a;
  if(-2*log(r.u())>=(v-a)*(v-a))return v;
 }
}
struct Particle {
 Real z{};
 array<int8_t,32> sign{};
};
struct Orienter {
 GP& prior;const Graph& g;RNG& r;Work&w;
 vector<int> order(){
  vector<int> left=g.sites,seq;
  seq.reserve(left.size());
  // Grow in high-covariance neighborhoods. Break ties with a fixed random tape.
  r.shuffle(left);
  Real near{};
  while(!left.empty()){
   int winner=0;
   for(int j=1;j<int(left.size());j++)if(near[left[j]]>near[left[winner]])winner=j;
   int p=left[winner];seq.push_back(p);left[winner]=left.back();left.pop_back();
   for(int i:left)near[i]=max(near[i],prior.covariance[i][p]);
  }
  return seq;
 }
 double filter(int size,int draws,vector<vector<int>>&bag){
  vector<int> x=order();
  vector<Particle> cloud(size),other(size);
  vector<double> mass(size,1./size);
  vector<vector<double>> L;
  double normalizer=0;
  for(int t=0;t<int(x.size());t++){
   int i=x[t],cid=g.comp[i];
   vector<double> line(t+1);
   for(int j=0;j<=t;j++){
    double v=prior.covariance[i][x[j]]+(j==t?1e-10:0.);
    for(int k=0;k<j;k++)v-=line[k]*(j==t?line[k]:L[j][k]);
    if(j==t){
     if(v<1e-12)w.n[REGULARIZED]++;
     line[t]=sqrt(max(1e-12,v));
    }else line[j]=v/L[j][j];
   }
   double total=0,sumsq=0;
   for(int p=0;p<size;p++){
    auto &a=cloud[p];double center=0;
    for(int j=0;j<t;j++)center+=line[j]*a.z[j];
    if(!a.sign[cid]){
     a.z[t]=r.normal();a.sign[cid]=(center+line[t]*a.z[t]<0?-1:1)*g.phase[i];
    }else{
     int side=a.sign[cid]*g.phase[i];
     double threshold=-side*center/line[t];
     double probability=erfc(threshold/sqrt(2.))*.5;
     mass[p]*=probability;
     a.z[t]=side*positive(threshold,r);
    }
    total+=mass[p];sumsq+=mass[p]*mass[p];
   }
   w.n[SMC_STEPS]+=size;
   if(!(total>0)){w.n[FALLBACK]++;return -1e100;}
   normalizer+=log(total);
   bool resample=total*total<=sumsq*size*.5;
   if(resample||t+1==int(x.size())){
    bool end=t+1==int(x.size());
    int count=end?draws:size;
    double point=r.u(),z=mass[0];int p=0;
    for(int j=0;j<count;j++){
     double at=total*(point+j)/count;
     while(z<at&&p+1<size)z+=mass[++p];
     if(end){
      vector<int> signs;
      for(int k=0;k<g.count();k++)signs.push_back(cloud[p].sign[k]*cloud[p].sign[0]);
      bag.push_back(signs);
     }else{
      copy_n(cloud[p].z.begin(),t+1,other[j].z.begin());
      other[j].sign=cloud[p].sign;
     }
    }
    if(!end){cloud.swap(other);fill(mass.begin(),mass.end(),1./size);w.n[SMC_RESAMPLED]++;}
   }else for(auto &a:mass)a/=total;
   L.push_back(move(line));
  }
  w.n[SMC_DRAWS]+=draws;
  return normalizer;
 }
 vector<Orientation> resolve(bool compare,bool buy,double&logp){
  logp=0;
  if(g.count()<=1&&!compare)return {{vector<int>(g.count(),1),1}};
  vector<vector<int>> phases;
  int rounds=buy?1:3;
  vector<double> ll;
  for(int i=0;i<rounds;i++)ll.push_back(filter(buy?128:1536,buy?4:10,phases));
  double top=*max_element(ll.begin(),ll.end());
  double total=0;
  for(auto q:ll)total+=exp(q-top);
  logp=top+log(total/rounds);
  if(phases.empty())return {{vector<int>(g.count(),1),1}};
  map<vector<int>,int> freq;
  for(auto &p:phases)freq[p]++;
  vector<Orientation> out;
  for(auto &a:freq)out.push_back({a.first,a.second});
  return out;
 }
};
struct Harmonic{
 GP& gp;const Graph& g;RNG&r;Work&w;Real x{};
 void initialize(const vector<int>&sign){
  x.fill(0.);
  for(int i:g.sites)x[i]=.2*g.phase[i]*sign[g.comp[i]];
 }
 bool flight(double remain){
  Real v;
  gp.velocity(r,v);w.n[NORMALS]+=N;
  w.n[FLIGHTS]++;
  // For a signed component, first wall occurs at the smallest ratio v_i/x_i.
  for(int step=0;step<3000;step++){
   int p=-1;double earliest=1e200;
   for(int i:g.sites){
    double a=v[i]/x[i];
    if(a<earliest){earliest=a;p=i;}
   }
   double time=p<0?remain:atan2(1.,-earliest);
   if(time>=remain){
    double c=cos(remain),s=sin(remain);
    for(int j=0;j<N;j++)x[j]=x[j]*c+v[j]*s;
    return true;
   }
   remain-=time;
   double s=1./sqrt(1.+earliest*earliest),c=-earliest*s;
   double old=x[p];
   double scale=2*(c*v[p]-s*x[p])/gp.covariance[p][p];
   for(int i=0;i<N;i++){
    double z=x[i];
    x[i]=c*z+s*v[i];v[i]=c*v[i]-s*z-scale*gp.covariance[p][i];
   }
   x[p]=copysign(1.e-14,old);
   w.n[REFLECTIONS]++;
  }
  w.n[HITCAP]++;
  return false;
 }
 void simulate(const vector<int>&sign,int warm,int n,vector<Bits>&out){
  initialize(sign);w.n[CHAINS]++;
  for(int j=0;j<warm+n;j++){
   Real old=x;
   bool good=flight(PI*(.375+.25*r.u()));
   for(int i:g.sites)if(!(x[i]*sign[g.comp[i]]*g.phase[i]>0))good=false;
   if(!good){w.n[RESET]++;x=old;}
   if(j>=warm){
    Bits b;
    for(int i=0;i<N;i++)b[i]=x[i]<0?-1:1;
    out.push_back(b);
   }
  }
 }
};
struct Edge{int i,j; double weight;};
vector<Edge> geometry(int law){
 vector<Edge> z;
 auto add=[&](int dx,int dy,double v){for(int i=0;i<N;i++)z.push_back({i,offset(i,dx,dy),v});};
 if(law==2){
  add(1,0,.5/24);add(0,1,.5/24);
  for(int sign:{-1,1})add(1,sign,.5*(23./24)*(10./32));
  add(2,0,.5*(23./24)*(17./32));add(0,2,.5*(23./24)*(17./32));
 }else{
  double v[24]={};
  for(double p:{.25,.8125})for(int j=1;j<24;j++)v[min(j,24-j)]+=pow(p,j-1)*(1+(24-j)*(1-p))/48.;
  for(int j=1;j<=12;j++){add(j,0,.5*v[j]);add(0,j,.5*v[j]);}
 }
 return z;
}
struct Samples{
 vector<Bits> y;
 vector<array<U,2>> bit;
 void simulate(GP&gp,const Graph&g,RNG&r,Work&w,bool buy,const vector<Orientation>&orient){
  int width=buy?128:900,total=0;
  for(auto &o:orient)total+=o.keep;
  w.n[PHASES]=orient.size();
  Harmonic h{gp,g,r,w};
  for(auto &o:orient){
   int k=width*o.keep/total;
   w.n[PHASE_LARGEST]=max(w.n[PHASE_LARGEST],o.keep/double(total));
   h.simulate(o.signs,buy?12:24,k,y);
  }
  w.n[SAMPLES]=y.size();
  if(buy){
   if(y.size()!=128)throw runtime_error("buyer sample count");
   bit.resize(N);
   for(int k=0;k<128;k++)for(int j=0;j<N;j++)bit[j][k/64]|=U(y[k][j]>0)<<(k%64);
  }
 }
};
Bits project(const Graph&g,const Samples& s,int law,RNG&r,Work&w){
 Tag var=g.comp,orientation=g.phase;
 int size=g.count();
 for(int j=0;j<N;j++)if(var[j]<0){var[j]=size++;orientation[j]=1;}
 vector<Real> H(size);
 const auto edges=geometry(law);
 w.n[GOAL_EDGES]=edges.size();
 for(auto [i,j,weight]:edges){
  int a=var[i],b=var[j];
  if(a==b)continue;
  int v=0;
  for(auto &u:s.y)v+=int(u[i])*u[j];
  double h=weight*v*orientation[i]*orientation[j];
  H[a][b]+=h;H[b][a]+=h;
 }
 vector<int> order(size);iota(order.begin(),order.end(),0);
 vector<vector<pair<int,double>>> linked(size);
 vector<Edge> pairs;
 for(int i=0;i<size;i++)for(int j=0;j<size;j++)if(H[i][j]!=0){
  linked[i].push_back({j,H[i][j]});
  if(i<j)pairs.push_back({i,j,H[i][j]});
 }
 vector<int> seed(size),best(size);
 vector<double> field(size);
 double top=-1e100;
 for(int restart=0;restart<56;restart++){
  if(!restart){
   for(int i=0;i<N;i++){
    int total=0;for(auto &u:s.y)total+=u[i];
    seed[var[i]]=(total>=0?1:-1)*orientation[i];
   }
  }else if(restart<=40){
   const auto& p=s.y[r.pick(int(s.y.size()))];
   for(int j=0;j<N;j++)seed[var[j]]=p[j]*orientation[j];
  }else for(auto &u:seed)u=r.pick(2)?1:-1;
  fill(field.begin(),field.end(),0.);
  for(auto [i,j,v]:pairs){field[i]+=seed[j]*v;field[j]+=seed[i]*v;}
  auto flip=[&](int i){
   w.n[SPIN_FLIPS]++;seed[i]=-seed[i];for(auto [j,v]:linked[i])field[j]+=2*seed[i]*v;
  };
  for(int sweep=0;sweep<32;sweep++){
   r.shuffle(order);int changed=0;
   for(int i:order)if(field[i]*seed[i]<-1.e-8){flip(i);changed++;}
   if(changed)continue;
   for(auto [i,j,v]:pairs)if(field[i]*seed[i]+field[j]*seed[j]-2*seed[i]*seed[j]*v < -1.e-8){
    flip(i);flip(j);changed++;
   }
   if(!changed)break;
  }
  double v=inner_product(field.begin(),field.end(),seed.begin(),0.);
  w.n[SPIN_STARTS]++;
  if(v>top){top=v;best=seed;}
 }
 Bits out;
 int sign=best[var[0]]*orientation[0];
 for(int i=0;i<N;i++)out[i]=int8_t(best[var[i]]*orientation[i]*sign);
 w.n[HELD]=top/(2*s.y.size()*N);
 return out;
}
struct Candidate{
 array<int,13> site;
 double score;
 bool touch;
};
constexpr int MULTI=4;
struct Shelf{
 int count=0;
 Candidate picks[MULTI];
 void keep(Candidate trial){
  int i=count;
  if(i==MULTI && trial.score<=picks[MULTI-1].score)return;
  while(i>0 && trial.score>picks[i-1].score){if(i<MULTI)picks[i]=picks[i-1];i--;}
  if(i<MULTI)picks[i]=trial;
  count=min(count+1,MULTI);
 }
};
int torus(int i,int j){
 int x=abs(i%24-j%24),y=abs(i/24-j/24);
 return min(x,24-x)+min(y,24-y);
}
Path beam(const Graph&g,int law,const Samples*s,RNG&r,Work&w){
 // A path is allowed to touch its previously measured anchor anywhere.
 Tag dist;dist.fill(48);
 for(int i=0;i<N;i++)for(int j:g.sites)dist[i]=min(dist[i],torus(j,i));
 if(!s)dist.fill(0);
 Real value{},gain{};
 if(s){
  for(auto [i,j,weight]:geometry(law)){
   U d0=s->bit[i][0]^s->bit[j][0],d1=s->bit[i][1]^s->bit[j][1];
   double d=abs(64-__builtin_popcountll(d0)-__builtin_popcountll(d1));
   for(int a:{i,j}){
    for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++){
     int b=offset(a,dx,dy);if(!dist[b])continue;
     double e=abs(64-__builtin_popcountll(d0^s->bit[b][0])-__builtin_popcountll(d1^s->bit[b][1]));
     double k=(dx||dy)?.2:1.;
     gain[b]+=weight*max(0.,e-d-(k<1?4.:0.))*k/64;
    }
   }
  }
 }
 for(int i=0;i<N;i++){
  if(g.comp[i]>=0){value[i]=0;continue;}
  double u=1.;
  if(s)u-=abs(64-__builtin_popcountll(s->bit[i][0])-__builtin_popcountll(s->bit[i][1]))/64.;
  double space=0;
  for(int a=-3;a<=3;a++)for(int b=-3;b<=3;b++)if(g.comp[offset(i,a,b)]>=0)space+=exp(-.5*(a*a+b*b));
  value[i]=.67*sqrt(u)+.68*gain[i]+.28/(1+space)+r.u()*.016;
 }
 vector<Shelf> cur(2*N),later(2*N);
 for(int i=0;i<N;i++){
  Candidate first{{i},value[i],g.comp[i]>=0};cur[2*i+first.touch].keep(first);
 }
 for(int j=1;j<=12;j++){
  for(auto &item:later)item.count=0;
  for(int b=0;b<2*N;b++)for(int h=0;h<cur[b].count;h++){
   Candidate base=cur[b].picks[h];int from=b/2;
   for(int d=0;d<4;d++){
    int dest=step(from,d);
    bool hit=base.touch||g.comp[dest]>=0;
    if(!hit&&dist[dest]>12-j)continue;
    bool repeat=false;
    double discount=0;
    for(int u=0;u<j-1;u++){
     int len=torus(base.site[u],dest);
     if(!len){repeat=true;break;}
     if(len==1)discount+=.42;
     if(len==2 && u<j-2)discount+=.15;
    }
    if(repeat)continue;
    Candidate entry=base;
    entry.touch=hit;entry.site[j]=dest;
    entry.score+=value[dest]/(1+discount);
    w.n[BUY_NODES]++;
    later[2*dest+hit].keep(entry);
   }
  }
  cur.swap(later);
 }
 Candidate best{{},-1e50,false};
 for(int i=1;i<2*N;i+=2)if(cur[i].count&&cur[i].picks[0].score>best.score)best=cur[i].picks[0];
 if(!best.touch)throw runtime_error("anchor");
 w.n[BUY_SCORE]=best.score;
 Path q;q[0]=best.site[0];
 for(int i=1;i<=12;i++){
  int d=0;
  while(d<4 && step(best.site[i-1],d)!=best.site[i])d++;
  if(d==4)throw runtime_error("adjacency");
  q[i]=d;
 }
 return q;
}
Path acquire(const Record&t,const Graph&lag,const Graph&run,RNG&r,Work&w){
 Path p;
 if(t.n==2){
  p.fill(0);p[0]=0;w.n[BUY_MODE]=1;return p;
 }
 if(lag.valid&&run.valid){
  for(int i=2;i<t.n;i++){
   int start=t.x[i][0];
   for(int j=0;j<12;j++){
    int d=t.x[i][j+1];
    if(t.y[i][j]){
     p.fill((d+1)%4);p[0]=start;p[1]=d;p[2]=(d+2)%4;p[3]=d;
     w.n[BUY_MODE]=2;return p;
    }
    start=step(start,d);
   }
  }
 }
 if(t.n==3){w.n[BUY_MODE]=3;return {0,1,1,1,1,1,1,2,2,2,2,3,3};}
 if(!lag.valid&&!run.valid){
  w.n[BUY_MODE]=4;
  p[0]=r.pick(N);for(int j=1;j<=12;j++)p[j]=r.pick(4);return p;
 }
 int law=lag.valid?2:3;auto&g=lag.valid?lag:run;
 if(lag.valid&&run.valid){w.n[BUY_MODE]=5;return beam(g,law,nullptr,r,w);}
 GP gp;Samples s;
 double score=0.;auto orientations=Orienter{gp,g,r,w}.resolve(false,true,score);
 s.simulate(gp,g,r,w,true,orientations);
 w.n[BUY_MODE]=6;
 return beam(g,law,&s,r,w);
}
}
extern "C" int survey_rival(int n,const int*X,const int*Y,int buying,int*out,double*stats){
 try{
  if(n<2||n>32)return 1;
  Work w;
  RNG r{911362351ull+U(731*n+buying)};
  Record t(n,X,Y);
  Graph lag=t.graph(2),run=t.graph(3);
  Bits result{};
  w.n[ORDERS]=n;w.n[LAG]=lag.valid;w.n[RUN]=run.valid;
  w.n[V_SEEN]=lag.sites.size();w.n[V_SETS]=lag.count();
  w.n[M_SEEN]=run.sites.size();w.n[M_SETS]=run.count();
  int law=-1,key=0;
  if(!t.loss(0,0,result)){w.n[LINES]=1;law=0;}
  for(int d=0;d<4;d++)if(!t.loss(1,d,result)){
   if(law<0){key=d;law=1;}
   w.n[KEYS]++;
  }
  if(buying){
   auto path=acquire(t,lag,run,r,w);
   copy(path.begin(),path.end(),out);
  }else{
   if(law<0){
    if(!lag.valid&&!run.valid)throw runtime_error("empty support");
    GP gp;
    vector<Orientation> a,b;
    bool compare=lag.valid&&run.valid;
    if(lag.valid)a=Orienter{gp,lag,r,w}.resolve(compare,false,w.n[LOG_LAG]);
    if(run.valid)b=Orienter{gp,run,r,w}.resolve(compare,false,w.n[LOG_RUN]);
    law=lag.valid&&(!run.valid||w.n[LOG_LAG]>=w.n[LOG_RUN])?2:3;
    const Graph&g=law==2?lag:run;
    Samples s;s.simulate(gp,g,r,w,false,law==2?a:b);
    result=project(g,s,law,r,w);
   }
   w.n[PAID_MISS]=t.loss(law,key,result);
   out[0]=law;out[1]=key;
   for(int i=0;i<N;i++)out[i+2]=result[i]>0;
  }
  copy(w.n,w.n+33,stats);return 0;
 }catch(...){return 2;}
}
