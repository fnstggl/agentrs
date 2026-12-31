// Additional frozen-history estimator. Uses the same parity equations,
// conditional field sampler and comparison-space projection as the first fit.
#include "rival.cpp"
namespace {
enum {PASSES=33, CREATED, PRUNED, OBS_UPDATES, ENTRIES, TAILS, VAR_GUARDS,
      CLIPS, OMISSION, LOWEST, BOUND, DISTINCT, TOTAL_MASS};
struct Half {
 double logmass,shift,curvature;
};
// For Z standard normal retain Z>-x. In the lower tail use the
// continued fraction for the inverse Mills ratio and its excess over -x.
Half truncate_site(double x){
 const double halfLogTwoPi=.91893853320467274178;
 if(x< -8.){
  double a=-x,d=0.;
  for(int j=32;j>=1;j--)d=j/(a+d);
  return {-.5*a*a-halfLogTwoPi-log(a+d),a+d,(a+d)*d};
 }
 double ll=log(.5*erfc(-x/sqrt(2.)));
 double eta=exp(-.5*x*x-halfLogTwoPi-ll);
 return {ll,eta,eta*(x+eta)};
}
struct PhaseWork{
 double v[48]={};
};
struct Gaussian {
 vector<double> cov;
 vector<double> mean;
 vector<int> signs;
 double score=0.;
 void site(int i,int side,PhaseWork&work){
  int n=int(mean.size());
  double* source=cov.data()+i*n;
  if(source[i]<1.e-12)work.v[VAR_GUARDS]++;
  double norm=1./sqrt(max(1.e-12,source[i]));
  double z=side*mean[i]*norm;
  work.v[LOWEST]=min(z,work.v[LOWEST]);
  work.v[TAILS]+=z< -8.;
  Half v=truncate_site(z);
  score+=v.logmass;
  double b=side*v.shift*norm,c=v.curvature*norm*norm;
  for(int j=i+1;j<n;j++){
   mean[j]+=b*source[j];
   double mul=c*source[j];
   double* target=cov.data()+j*n;
   for(int t=j;t<n;t++)target[t]-=mul*source[t];
  }
  work.v[OBS_UPDATES]++;
  work.v[ENTRIES]+=double(n-i-1)*(n-i)/2;
 }
};
struct PhaseEstimator{
 const Graph&g;
 GP&gp;
 PhaseWork&work;
 int width;
 using Key=vector<int>;
 map<Key,double> vote;
 vector<int> sequence(int pass){
  RNG rng{78153719ull+U(pass)};
  vector<int> order,remaining(g.count());
  iota(remaining.begin(),remaining.end(),0);
  Real proximity{};
  while(!remaining.empty()){
   int chosen=-1;
   double best=-1;
   for(int k:remaining){
    double near=0;
    for(int i:g.groups[k])near=max(near,proximity[i]);
    double v=near*30+sqrt(double(g.groups[k].size()))+rng.u()*.01;
    if(v>best){best=v;chosen=k;}
   }
   remaining.erase(find(remaining.begin(),remaining.end(),chosen));
   vector<int> set=g.groups[chosen];rng.shuffle(set);
   while(!set.empty()){
    int pick=0;
    for(int j=1;j<int(set.size());j++){
     if((pass==0&&proximity[set[j]]>proximity[set[pick]]) ||
        (pass==1&&proximity[set[j]]<proximity[set[pick]]))pick=j;
    }
    int i=set[pick];order.push_back(i);set.erase(set.begin()+pick);
    for(int j:g.sites)proximity[j]=max(proximity[j],gp.covariance[i][j]);
   }
  }
  return order;
 }
 double pass(int k){
  auto order=sequence(k);int n=int(order.size());
  vector<Gaussian> branches(1);auto &first=branches[0];
  first.mean.resize(n);first.cov.resize(n*n);first.signs.resize(g.count());
  for(int i=0;i<n;i++)for(int j=i;j<n;j++)
   first.cov[i*n+j]=gp.covariance[order[i]][order[j]]+(i==j?1.e-10:0.);
  for(int pos=0;pos<n;){
   int cid=g.comp[order[pos]],end=pos+int(g.groups[cid].size());
   size_t initial=branches.size();
   if(pos>0){
    branches.reserve(2*initial);
    for(size_t j=0;j<initial;j++)branches.push_back(branches[j]);
   }
   for(size_t j=0;j<branches.size();j++){
    Gaussian &state=branches[j];
    int direction=j<initial?1:-1;
    state.signs[cid]=direction;
    for(int i=pos;i<end;i++)state.site(i,direction*g.phase[order[i]],work);
   }
   pos=end;
   work.v[CREATED]+=branches.size();
   if(int(branches.size())>width){
    stable_sort(branches.begin(),branches.end(),[](const Gaussian&a,const Gaussian&b){return a.score>b.score;});
    double omitted=0.,denominator=0.;
    for(int j=0;j<int(branches.size());j++){
     double value=exp(branches[j].score-branches[0].score);
     denominator+=value;if(j>=width)omitted+=value;
    }
    work.v[OMISSION]=max(work.v[OMISSION],omitted/denominator);
    work.v[PRUNED]+=branches.size()-width;work.v[CLIPS]++;
    branches.resize(width);
   }
  }
  double best=-1.e200,denom=0.;
  for(auto &v:branches)best=max(best,v.score);
  for(auto &v:branches)denom+=exp(v.score-best);
  for(auto &v:branches){
   int sign=v.signs.front();
   for(int &z:v.signs)z*=sign;
   vote[v.signs]+=exp(v.score-best)/denom/3;
  }
  work.v[PASSES]++;
  return log(2.)+best+log(denom);
 }
 vector<Orientation> resolve(double& value,bool compare){
  if(g.count()<=1&&!compare){value=0.;return {{Key(g.count(),1),1}};}
  int n=int(g.sites.size());
  width=max(4,min(128,700000000/(n*n*n)));
  work.v[BOUND]=width;
  double z[3];
  for(int i=0;i<3;i++)z[i]=pass(i);
  sort(z,z+3);value=z[1];
  if(!isfinite(value))throw runtime_error("nonfinite sign score");
  work.v[DISTINCT]+=vote.size();
  vector<Orientation> result;
  int prev=0;double cumulative=0.;
  for(auto &v:vote){
   cumulative+=v.second;
   int count=int(cumulative*30+.5);
   if(count>prev)result.push_back({v.first,count-prev});
   prev=count;
  }
  if(prev!=30)throw runtime_error("orientation mass");
  work.v[TOTAL_MASS]+=cumulative;
  return result;
 }
};
}
extern "C" int survey_phase(int n,const int*x,const int*y,int*out,double*stats){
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
  }
  w.n[PAID_MISS]=t.loss(law,key,result);
  out[0]=law;out[1]=key;
  for(int j=0;j<N;j++)out[j+2]=result[j]>0;
  copy(w.n,w.n+33,log.v);
  copy(log.v,log.v+48,stats);return 0;
 }catch(...){return 2;}
}
