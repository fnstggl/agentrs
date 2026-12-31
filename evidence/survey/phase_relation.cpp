// Fit factorized integer changes from the frozen Phase approximation.
// Only calls on the paid prefix. Nothing indexed by a pair is exported.
#include "phase.cpp"
namespace {
constexpr int BINS=7;
using Thresholds=array<int,BINS>;
constexpr int LIMITS[BINS]={1,2,4,9,16,36,288};
constexpr double EPS=1.e-11;
struct Feature{
 Tag v{};
 Thresholds tau{};
};
struct Compare{
 int i,j,d;
 double gain;
};
struct Incident{
 int j,d;
 double gain;
};
int distance_bin(int i,int j){
 int x=abs(i%24-j%24),y=abs(i/24-j/24);
 x=min(x,24-x);y=min(y,24-y);
 int d=x*x+y*y;
 return int(lower_bound(LIMITS,LIMITS+BINS,d)-LIMITS);
}
bool change(int a,int b,int tau){
 if(abs(a)==31||abs(b)==31)return (a>0)!=(b>0);
 return a*b < -tau;
}
struct Projection {
 double *bill;
 vector<Compare> terms;
 array<vector<Incident>,N> neighbors;
 vector<int> unknown;
 Feature prior,point;
 double constant=1.;
 RNG order{86273927u};
 Projection(const Graph&g,int law,const Samples&s,const Bits&selected,const int*distance,double*work):bill(work){
  int count=int(s.y.size());
  int base=g.sites.front();
  for(int i=0;i<N;i++){
   if(g.comp[i]>=0){
    prior.v[i]=point.v[i]=31*selected[i];
   }else{
    unknown.push_back(i);
    int m=0;
    for(const auto&sample:s.y)m+=sample[i]*sample[base]*selected[base];
    int size=(30*abs(m)+count-1)/count;
    prior.v[i]=m>=0?size:-size;
    point.v[i]=30*selected[i];
   }
  }
  copy_n(distance,BINS,prior.tau.begin());
  double oracle=0.;
  for(auto [i,j,weight]:geometry(law)){
   int sum=0;
   for(const auto&sample:s.y)sum+=sample[i]*sample[j];
   double delta=-weight*sum/count;
   constant-=weight*(count-sum)/(2.*N*count);
   int d=distance_bin(i,j);
   oracle+=max(0.,delta);
   terms.push_back({i,j,d,delta});
   if(g.comp[i]<0)neighbors[i].push_back({j,d,delta});
   if(g.comp[j]<0)neighbors[j].push_back({i,d,delta});
  }
  bill[0]=N-unknown.size();bill[1]=terms.size();bill[2]=double(terms.size())*count;
  bill[3]=constant;bill[4]=constant+oracle/N;bill[5]=constant+score(point)/N;
  bill[6]=constant+score(prior)/N;
 }
 double score(const Feature&f)const{
  double gain=0.;
  for(auto e:terms)if(change(f.v[e.i],f.v[e.j],f.tau[e.d]))gain+=e.gain;
  return gain;
 }
 // For each neighboring feature the change region in v[i] is an integer
 // interval. Accumulate interval endpoints to score all 61 legal candidates.
 bool site(Feature&f,int i)const{
  double events[62]={};
  for(auto a:neighbors[i]){
   int v=f.v[a.j];
   if(!v)continue;
   int lo=-30,hi=30;
   if(v>0)hi=v==31?0:-(f.tau[a.d]/v+1);
   else lo=v==-31?1:f.tau[a.d]/(-v)+1;
   if(lo>hi)continue;
   events[lo+30]+=a.gain;
   events[hi+31]-=a.gain;
  }
  double gain=0.,old=0.,top=-1.e50;
  int best=0;
  for(int j=-30;j<=30;j++){
   gain+=events[j+30];
   if(j==f.v[i])old=gain;
   if(gain>top+EPS||(abs(gain-top)<=EPS && abs(j-prior.v[i])<abs(best-prior.v[i]))){
    best=j;top=gain;
   }
  }
  bill[10]++;bill[11]+=61;bill[12]+=neighbors[i].size();
  if(top>old+EPS){f.v[i]=best;bill[13]++;return true;}
  return false;
 }
 bool thresholds(Feature&f)const{
  double bins[BINS][901]={};
  for(auto e:terms){
   int a=f.v[e.i],b=f.v[e.j];
   if(abs(a)==31||abs(b)==31||a*b>=0)continue;
   bins[e.d][-a*b]+=e.gain;
  }
  bill[14]++;bill[15]+=terms.size();bill[16]+=BINS*901;
  bool changed=false;
  for(int d=0;d<BINS;d++){
   int best=900;double peak=0.,value=0.,old=0.;
   for(int tau=899;tau>=0;tau--){
    value+=bins[d][tau+1];
    if(tau==f.tau[d])old=value;
    if(value>peak+EPS||(abs(value-peak)<=EPS && abs(tau-prior.tau[d])<abs(best-prior.tau[d]))){
     peak=value;best=tau;
    }
   }
   if(peak>old+EPS){f.tau[d]=best;changed=true;bill[17]++;}
  }
  return changed;
 }
 Feature fit(){
  Feature chosen=prior;double best=score(chosen);
  for(int run=0;run<20;run++){
   Feature candidate=run==1?point:prior;
   if(run>=2){
    for(int j:unknown){
     int a=prior.v[j];
     int b=point.v[j]>0?1:-1;
     if(run==2)candidate.v[j]=b*max(1,abs(a));
     else if(run==3)candidate.v[j]=a>0?30:(a<0?-30:0);
     else if(run%4==0)candidate.v[j]=b*(1+order.pick(30));
     else if(run%4==1)candidate.v[j]=(order.pick(2)?1:-1)*order.pick(31);
     else candidate.v[j]=max(-30,min(30,a+order.pick(31)-15));
    }
    for(int j=0;j<BINS;j++){
     if(run==3)candidate.tau[j]=0;
     else if(run>3)candidate.tau[j]=order.pick(901);
    }
   }
   bill[8]++;
   for(int pass=0;pass<24;pass++){
    bill[9]++;
    bool more=false;
    if(run%2==0)more=thresholds(candidate);
    order.shuffle(unknown);
    for(int i:unknown)more=site(candidate,i)||more;
    if(run%2==1)more=thresholds(candidate)||more;
    if(!more)break;
    if(pass==23)bill[18]++;
   }
   double s=score(candidate);bill[19]++;
   if(s>best+EPS){chosen=candidate;best=s;}
  }
  bill[7]=constant+best/N;
  if(bill[7]+1.e-9<max(bill[5],bill[6])||bill[7]>bill[4]+1.e-9)throw runtime_error("utility ordering");
  for(auto e:terms){
   bool a=change(prior.v[e.i],prior.v[e.j],prior.tau[e.d]);
   bool b=change(chosen.v[e.i],chosen.v[e.j],chosen.tau[e.d]);
   bool c=point.v[e.i]*point.v[e.j]<0;
   bill[20]+=a!=b;bill[21]+=c!=b;
  }
  return chosen;
 }
};
}
// Preserve Phase call order and random tape. This wrapper keeps the same samples
// for the two extra projections instead of sampling a second posterior.
extern "C" int survey_phase_relation(int n,const int*x,const int*y,const int*fixed,
                                     int*out,double*stats){
 try{
  if(n<2||n>32)return 1;
  Work w;PhaseWork log;
  RNG r{911362351ull+U(731*n)};
  Record t(n,x,y);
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
  if(law<0){
   if(!lag.valid&&!run.valid)throw runtime_error("empty support");
   GP gp;
   vector<Orientation> a,b;
   bool compare=lag.valid&&run.valid;
   if(lag.valid)a=PhaseEstimator{lag,gp,log,0,{}}.resolve(w.n[LOG_LAG],compare);
   if(run.valid)b=PhaseEstimator{run,gp,log,0,{}}.resolve(w.n[LOG_RUN],compare);
   law=lag.valid&&(!run.valid||w.n[LOG_LAG]>=w.n[LOG_RUN])?2:3;
   const auto &g=law==2?lag:run;
   Samples s;s.simulate(gp,g,r,w,false,law==2?a:b);
   result=project(g,s,law,r,w);
   Projection post(g,law,s,result,fixed,stats+48);
   Feature chosen=post.fit();
   copy(post.prior.v.begin(),post.prior.v.end(),out+578);
   copy(chosen.v.begin(),chosen.v.end(),out+578+N);
   copy(chosen.tau.begin(),chosen.tau.end(),out+578+2*N);
  }
  w.n[PAID_MISS]=t.loss(law,key,result);
  out[0]=law;out[1]=key;
  for(int j=0;j<N;j++)out[j+2]=result[j]>0;
  copy(w.n,w.n+33,log.v);
  copy(log.v,log.v+48,stats);return 0;
 }catch(...){return 2;}
}
