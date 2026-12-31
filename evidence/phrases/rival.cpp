// Empirical posterior proposal on public prefix constraints. C++17, single thread.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>
#include <limits>
#include <ctime>
using namespace std;
namespace {
using U=uint32_t; using L=uint64_t;
constexpr int N=24, S=N*N;
constexpr U ALL=(1u<<N)-1;
inline int pop(U x){return __builtin_popcount(x);}
inline int low(U x){return __builtin_ctz(x);}
inline int take(U &x){int p=low(x); x&=x-1;return p;}
struct RNG{
 L s=935102473827ull;
 L raw(){s+=0x9e3779b97f4a7c15ull;L z=s;z=(z^(z>>30))*0xbf58476d1ce4e5b9ull;
  z=(z^(z>>27))*0x94d049bb133111ebull;return z^(z>>31);}
 int pick(int n){return int(raw()%L(n));}
 double u(){return (raw()>>11)*0x1p-53;}
 int one(U x){int j=pick(pop(x));while(j--)x&=x-1;return low(x);}
 U subset(U set,int k){U r=0;while(k--){U b=1u<<one(set);r|=b;set^=b;}return r;}
};
struct Meter{
 L steps=0,quads=0,states=0,scans=0,covers=0,sampled=0,valid=0,independent=0,branches=0;
 L discards=0,winners=0,proxy=0,earliest=0,repaired=0,choices=0,clipped=0,timeout=0;
 int isolated=0,bits[2]={},rest[2]={},loss=100000,feasible[2]={},posterior[2]={},fallback=0;
 double normal[2]={};
};
using Matrix=array<U,N>;
struct Model{
 Matrix r={};
 int law=2; // 0 line, 1 key, 2 optimal, 3 suffix
 int key=0;
 bool edge(int i,int j) const {return i<N && j<N && (r[i]>>j&1);}
 int price(int p,int q,int now,int a,int b,int c) const {
  int v=c+4;
  if(law<=1)return v-int(law && now==key);
  if(edge(q,now))v=law==3?b+5:min(v,b+5);
  if(edge(p,q)&&edge(now,q))v=law==3?a+8:min(v,a+8);
  return v;
 }
 bool operator==(const Model&m)const{return law==m.law && key==m.key && r==m.r;}
};
struct Inputs {
 int x[32][28],d[32][29]={},n;
 Inputs(int count,const int* a,const int*y):n(count){
  int orient=(*y<0?-1:1);
  for(int i=0;i<n;i++)for(int j=0;j<28;j++){
   int v=a[i*28+j];x[i][j]=v?v-1:N;
   d[i][j+1]=d[i][j]+orient*y[i*28+j];
  }
 }
 int loss(const Model&m)const{
  int z=0;
  for(int i=0;i<n;i++){
   int a=0,b=0,c=0,p=N,q=N;
   for(int j=0;j<28;j++){
    int r=x[i][j],v=m.price(p,q,r,a,b,c);
    z+=v-c!=d[i][j+1]-d[i][j];a=b;b=c;c=v;p=q;q=r;
   }
  }
  return z;
 }
};
inline int id(int a,int b){return a==N||b==N?S:N*a+b;}
struct Clause{
 int v[3]; U allow;
 U outcome(const Matrix &r)const{
  U out=0;for(int j=0;j<3;j++)if(v[j]!=S)out|=((r[v[j]/N]>>(v[j]%N))&1)<<j;
  return out;
 }
 bool pass(const Matrix&r)const{return allow>>outcome(r)&1;}
};
struct Fixed{
 Matrix pos={},neg={};
 int value(int j)const{
  if(j==S)return 0;
  int a=j/N;U b=1u<<(j%N);
  return pos[a]&b ? 1 : neg[a]&b ? 0 : -1;
 }
 int known()const{int n=0;for(int i=0;i<N;i++)n+=pop(pos[i]|neg[i]);return n;}
 void fix(int j,int v){(v?pos:neg)[j/N]|=1u<<(j%N);}
};
struct Constraints{
 Fixed f;
 vector<Clause> clauses;
 static constexpr U mask[3]={170,204,240};
 bool prepare(const Inputs&t,int law){
  for(int i=0;i<t.n;i++)for(int j=1;j<28;j++){
   int p=j>=2?t.x[i][j-2]:N,q=t.x[i][j-1],c=t.x[i][j];
   Clause e{{id(q,c),id(p,q),id(c,q)},0};
   for(int z=0;z<8;z++){
    int r=t.d[i][j]+4;
    if(z&1)r=law==3?t.d[i][j-1]+5:min(r,t.d[i][j-1]+5);
    if((z&6)==6 && j>=2)r=law==3?t.d[i][j-2]+8:min(r,t.d[i][j-2]+8);
    if(r==t.d[i][j+1])e.allow|=1u<<z;
   }
   if(e.allow!=255)clauses.push_back(e);
  }
  for(int i=0;i<t.n;i++)if(t.d[i][1]!=4)return false;
  return propagate();
 }
 bool propagate(){
  int previous=-1;
  while(previous!=f.known()){
   previous=f.known();
   int kept=0;
   for(auto e:clauses){
    U total=255;
    for(int j=0;j<3;j++){
     int z=f.value(e.v[j]);
     if(z!=-1)total&=z?mask[j]:255^mask[j];
     for(int k=0;k<j;k++)if(e.v[j]==e.v[k])total&=255^(mask[k]^mask[j]);
    }
    U possible=total&e.allow;
    if(!possible)return false;
    if(total==possible)continue;
    for(int j=0;j<3;j++)if(f.value(e.v[j])==-1){
     if(!(possible&mask[j]))f.fix(e.v[j],0);
     else if(!(possible&~mask[j]))f.fix(e.v[j],1);
    }
    e.allow=possible;clauses[kept++]=e;
   }
   clauses.resize(kept);
   for(int i=0;i<N;i++){
    int p=pop(f.pos[i]),m=pop(f.neg[i]);
    if(p>12||m>12)return false;
    if(p==12)f.neg[i]=ALL^f.pos[i];
    if(m==12)f.pos[i]=ALL^f.neg[i];
   }
  }
  return true;
 }
 int bad(const Matrix&r)const{int c=0;for(auto &v:clauses)c+=!v.pass(r);return c;}
};
struct HardStop{};
struct Limits{
 clock_t deadline;
 L maxstates,maxscans,maxdraw;
 bool expired(){return clock()>=deadline;}
 void timecheck(Meter&m){if(expired()){m.timeout++;throw HardStop{};}}
};
struct Quad{U group;L weight;};
constexpr int LEN=25*13*256;
struct DP{
 Meter &fee;
 const Fixed &f;Limits&cap;
 vector<L> cache=vector<L>(LEN);
 vector<U> stamp=vector<U>(LEN);
 U step=0,group=0;
 U yes[N],no[N],hidden=0;
 int idx[N],rows[4],len,positive[4],negative[4];
 L choose[25][25]={};
 DP(const Fixed& a,Meter&m,Limits &c):fee(m),f(a),cap(c){
  for(int j=0;j<=24;j++){choose[j][0]=1;for(int k=1;k<=j;k++)choose[j][k]=choose[j-1][k-1]+choose[j-1][k];}
 }
 void reset(U g){
  if(group==g)return;
  step++;group=g;
  hidden=ALL;
  for(int j=0;j<4;j++){
   int i=rows[j]=take(g);positive[j]=pop(f.pos[i]);negative[j]=pop(f.neg[i]);
   hidden&=~(f.pos[i]|f.neg[i]);
  }
  int rank[N];len=0;
  for(int i=0;i<N;i++)if(!(hidden>>i&1)){
   U y=0,n=0;
   for(int j=0;j<4;j++){y|=((f.pos[rows[j]]>>i)&1)<<j;n|=((f.neg[rows[j]]>>i)&1)<<j;}
   yes[i]=y;no[i]=n<<4;
   rank[i]=min(pop(y),pop(n))*8+pop(y|n);
   int k=len++;while(k&&rank[idx[k-1]]<rank[i]){idx[k]=idx[k-1];k--;} idx[k]=i;
  }
 }
 // low four flags mark required additions, high flags mark required removals.
 L choices(int m){
  L a=1;
  for(int j=0;j<4;j++){
   int add=(m>>j)&1,rem=(m>>(j+4))&1;
   if(!rem)a*=12-positive[j]+add;
   if(!add)a*=12-negative[j]+rem;
  }
  return a;
 }
 L count(int at,int k,int m){
  if(k<0||k>N-at)return 0;
  if(at==len)return choose[N-at][k]*choices(m);
  int id=(at*13+k)*256+m;
  if(stamp[id]==step)return cache[id];
  if(++fee.states>cap.maxstates)throw HardStop{};
  int i=idx[at];L c=0;
  if(!(m&yes[i]))c=count(at+1,k,m|yes[i]);
  if(!(m&no[i]))c+=count(at+1,k-1,m|no[i]);
  stamp[id]=step;return cache[id]=c;
 }
 void sample(RNG&r,Matrix&o){
  U C=0;int k=12,m=0;
  for(int a=0;a<len;a++){
   int i=idx[a];
   L out=(m&yes[i])?0:count(a+1,k,m|yes[i]);
   L in=(m&no[i])?0:count(a+1,k-1,m|no[i]);
   if(out+in==0)throw HardStop{};
   if(!out||(in&&r.raw()%(in+out)<in)){C|=1u<<i;m|=no[i];k--;}
   else m|=yes[i];
  }
  C|=r.subset(hidden,k);
  for(int i:rows){
   U forcedRemove=C&f.neg[i],forcedAdd=f.pos[i]&~C;
   U del=forcedRemove?forcedRemove:1u<<r.one(C&~f.pos[i]);
   U add=forcedAdd?forcedAdd:1u<<r.one(ALL&~C&~f.neg[i]);
   o[i]=(C^del)|add;
  }
 }
};
struct Pool{
 const Constraints &t;
 Meter&m; Limits&cap;RNG&r; Fixed conditioned; DP dp;
 vector<Quad> possible;
 array<vector<int>,N> rows;
 static constexpr U H=1u<<19;
 vector<U> key=vector<U>(H);vector<double> memo=vector<double>(H);

 bool complete=false;
 Pool(const Constraints&a,Meter&f,Limits&c,RNG&rr):t(a),m(f),cap(c),r(rr),conditioned(a.f),dp(conditioned,f,c){}
 int pivot(U free)const{
  int best=low(free);
  while(free){int j=take(free);if(rows[j].size()<rows[best].size())best=j;}
  return best;
 }
 void prepare(){
  U compatible[N]={};
  for(int j=0;j<N;j++)for(int k=j+1;k<N;k++)
   if(pop(t.f.pos[j]&t.f.neg[k])<=2 && pop(t.f.pos[k]&t.f.neg[j])<=2)
    compatible[j]|=1u<<k;
  for(int i=0;i<N;i++)for(U a=compatible[i];a;){
   int j=take(a);
   for(U b=a&compatible[j];b;){
    int k=take(b);
    for(U c=b&compatible[k];c;){
     int l=take(c);U z=(1u<<i)|(1u<<j)|(1u<<k)|(1u<<l);
     if(!(++m.quads&127))cap.timecheck(m);
     dp.reset(z);L w=dp.count(0,12,0);
     if(w){
      for(int h:{i,j,k,l})rows[h].push_back(int(possible.size()));
      possible.push_back({z,w});
     }
    }
   }
  }
 }
 U loc(U s)const {
  U h=(s*2654435761u)>>(32-19);
  while(key[h]&&key[h]!=s)h=(h+1)&(H-1);
  return h;
 }
 int entries=0;
 double mass(U free,int layer){
  if(!free)return 1.;
  U p=loc(free);
  if(key[p])return memo[p];
  double y=0.;
  for(int j:rows[pivot(free)]){
   if(++m.scans>cap.maxscans)throw HardStop{};
   auto &q=possible[j];
   if((q.group&free)==q.group){

    y+=q.weight*mass(free^q.group,layer+1);
   }
  }
  if(++entries>int(H*.75))throw HardStop{};
  if(!(entries&8191))cap.timecheck(m);
  p=loc(free);key[p]=free;memo[p]=y;return y;
 }
 double get(U s)const{
  if(!s)return 1.;
  U p=loc(s);return key[p]?memo[p]:-1.;
 }
 // Complete sum if available, otherwise a bounded conditional proposal.
 bool draw(array<int,6>&out,double&weight){
  U free=ALL;weight=1.;
  for(int h=0;h<6;h++){
   int anchor=pivot(free),chosen=-1;
   double mass0=get(free);
   bool exact=(mass0>0);
   if(mass0==0)return false;
   double pick=mass0*r.u(),sum=0.;
   for(int j:rows[anchor]){
    if(++m.steps>cap.maxdraw)throw HardStop{};
    auto q=possible[j];
    if((q.group&free)!=q.group)continue;
    double weight=get(free^q.group);
    if(weight==0.)continue;
    if(exact){
     pick-=q.weight*weight;
     chosen=j;
     if(pick<=0.)break;
    }else{
     sum+=q.weight;
     if(r.u()*sum<q.weight)chosen=j;
    }
   }
   if(chosen<0)return false;
   if(!exact){weight*=sum;double tail=get(free^possible[chosen].group);if(tail>0)weight*=tail;}
   out[h]=chosen;
   free^=possible[chosen].group;
  }
  m.covers++;
  return true;
 }
 double build(){
  prepare();
  try{double v=mass(ALL,0);complete=true;return v;}
  catch(HardStop&){m.clipped++;if(cap.expired())throw;}
  return -1.;
 }
 // Extend a partial quartet assignment by the literals forced by all paid clauses.
 bool simplify(){
  for(;;){
   bool changed=false;
   for(const auto&e:t.clauses){
    U ok=e.allow;
    for(int j=0;j<3;j++){
     int b=conditioned.value(e.v[j]);U mask=Constraints::mask[j];
     if(b>=0)ok&=b?mask:255^mask;
    }
    if(!ok)return false;
    for(int j=0;j<3;j++)if(conditioned.value(e.v[j])<0){
     U mask=Constraints::mask[j];
     if(!(ok&mask)||!(ok&~mask)){
      conditioned.fix(e.v[j],!!(ok&mask));changed=true;
     }
    }
   }
   if(!changed)return true;
  }
 }
 bool conditional(Model&z,double&weight){
  array<int,6> cover;
  if(!draw(cover,weight))return false;
  conditioned=t.f;
  for(int j=0;j<6;j++){
   int index=j+r.pick(6-j);swap(cover[j],cover[index]);
   auto &q=possible[cover[j]];
   dp.group=0;dp.reset(q.group);
   for(int i:dp.rows)if(pop(conditioned.pos[i])>12||pop(conditioned.neg[i])>12)return false;
   L ways=dp.count(0,12,0);
   if(ways==0)return false;
   weight*=double(ways)/q.weight;
   dp.sample(r,z.r);
   for(int i:dp.rows){conditioned.pos[i]=z.r[i];conditioned.neg[i]=ALL^z.r[i];}
   if(!simplify())return false;
  }
  return t.bad(z.r)==0;
 }
};
struct Law{
 Constraints rules;
 vector<Model> bank;vector<double> weights;
 int conflict=10000;
 Model candidate;
 double volume=0;
 bool approximate=false;
};
void relaxed(Law&a,int law,RNG&r,Meter&m,int n,bool repair){
 auto& t=a.rules;
 for(int k=0;k<n;k++){
  Model z;z.law=law;
  for(int i=0;i<N;i++){
   z.r[i]=t.f.pos[i]|r.subset(ALL&~(t.f.pos[i]|t.f.neg[i]),12-pop(t.f.pos[i]));
  }
  m.independent++;
  int loss=t.bad(z.r);
  if(repair&&loss){
   for(int step=0;step<50&&loss;step++){
    Clause clause{};
    int from=r.pick(int(t.clauses.size()));
    for(int q=0;q<int(t.clauses.size());q++){
     auto&e=t.clauses[(q+from)%t.clauses.size()];
     if(!e.pass(z.r)){clause=e;break;}
    }
    for(int j=0;j<3;j++){
     int pos=clause.v[(r.pick(3)+j)%3];
     if(t.f.value(pos)!=-1)continue;
     U b=1u<<(pos%N);
     int i=pos/N;U row=z.r[i];
     U alt=ALL&~(t.f.pos[i]|t.f.neg[i])&(row&b?~row:row);
     if(!alt)continue;
     z.r[i]=row^b^(1u<<r.one(alt));
     int next=t.bad(z.r);m.repaired++;
     if(next<=loss||r.pick(16)==0){loss=next;break;}
     z.r[i]=row;
    }
   }
  }
  if(loss<a.conflict){a.candidate=z;a.conflict=loss;}
  if(!loss||!repair)a.bank.push_back(z);
 }
}
void posterior(Law&a,int law,bool buying,Meter&m,RNG&r,clock_t deadline){
 size_t target=buying?192:1792;
 Limits cap{deadline,m.states+(buying?6000000:64000000),m.scans+(buying?3500000:50000000),
            m.steps+(buying?2000000:40000000)};
 double val=0.,sq=0.;
 L tried=0;
 int j=law-2;
 try{
  Pool q(a.rules,m,cap,r);
  a.volume=q.build();
  m.normal[j]=a.volume;
  a.approximate=!q.complete;
  if(a.volume==0){m.feasible[j]=0;return;}
  L attempts=a.rules.f.known()==S?1:(buying?1400:24000);
  for(L n=0;n<attempts;n++){
   if(!(n%64))cap.timecheck(m);
   Model z;z.law=law;double w=1.;
   tried++;m.sampled++;
   if(q.conditional(z,w)){
    a.bank.push_back(z);a.weights.push_back(w);
    m.valid++;
    val+=w;sq+=w*w;
    if(a.bank.size()>=target*3||(a.bank.size()>=target&&val*val>=sq*.2*target))break;
   }else m.discards++;
  }
 }catch(HardStop&){m.clipped++;}
 m.posterior[j]=int(a.bank.size());
 if(!a.bank.empty()){
  a.volume=max(a.volume,1.)*val/double(max(tried,L(1)));
  return;
 }
 a.approximate=true;
}
struct Bank{
 vector<Model> selected;

 Model fallback,control;
 int penalty=100000;
 bool shortcut=false;
 void consider(const Inputs&t,Model z){
  int l=t.loss(z);
  if(l<penalty){penalty=l;fallback=z;}
  if(l==0&&z.law<=1){shortcut=true;control=z;}
 }
 void make(const Inputs&t,RNG&r,bool buying,Meter&m,clock_t deadline){
  Model base;base.law=0;consider(t,base);
  for(int j=0;j<N;j++){Model v;v.law=1;v.key=j;if(!shortcut)consider(t,v);}
  if(shortcut&&(!buying||control.law==1)){
   selected.push_back(control);return;
  }
  Law laws[2];
  for(int z=0;z<2;z++){
   auto&a=laws[z];
   if(!a.rules.prepare(t,z+2))continue;
   m.bits[z]=a.rules.f.known();m.rest[z]=int(a.rules.clauses.size());
   m.feasible[z]=1;
   if(!buying||t.n>=12){
    posterior(a,z+2,buying,m,r,deadline);
    if(!m.feasible[z])continue;
   }
   if(a.bank.empty()){
    bool early=buying&&t.n<12;
    relaxed(a,z+2,r,m,early?192:(buying?128:768),!early);
    if(!early)m.fallback++;
    if(a.conflict<10000)consider(t,a.candidate);
    if(a.bank.empty())a.bank.push_back(a.candidate);
    a.weights.assign(a.bank.size(),1.);
    a.volume=1.;
   }
  }
  // Both structural laws have equal initial mass. Clamp cross-law inference
  // to equal proportions if a normalizing constant was not computed.
  if(m.feasible[0]&&m.feasible[1]&&(m.normal[0]<=0||m.normal[1]<=0))
   laws[0].volume=laws[1].volume=1.;
  vector<double> cumul;
  vector<const Model*> ptr;
  double total=0;
  for(auto&a:laws)if(!a.bank.empty()){
   double wt=accumulate(a.weights.begin(),a.weights.end(),0.);
   for(int i=0;i<int(a.bank.size());i++){
    total+=a.volume*(a.weights[i]/wt);cumul.push_back(total);ptr.push_back(&a.bank[i]);
   }
  }
  if(cumul.empty()){selected.push_back(fallback);return;}
  int size=buying?224:384;
  double base_q=r.u();
  for(int i=0;i<size;i++){
   double q=(base_q+i)*total/size;
   int idx=int(lower_bound(cumul.begin(),cumul.end(),q)-cumul.begin());
   selected.push_back(*ptr[min(idx,int(cumul.size())-1)]);
  }
 }
};
Model medoid(Bank&bank,RNG&r,Meter&m){
 vector<Model> z;
 vector<int> freq;
 for(auto&a:bank.selected){
  int j=0;while(j<int(z.size())&&!(z[j]==a))j++;
  if(j==int(z.size())){z.push_back(a);freq.push_back(0);}
  freq[j]++;
 }
 m.winners=z.size();
 if(z.size()==1)return z[0];
 constexpr int trials=128;
 vector<L> quality(z.size());
 vector<int> previous(z.size()),next(z.size()),tmp(z.size()),pred(z.size());
 for(int i=0;i<trials;i++){
  array<int,N> subset; iota(subset.begin(),subset.end(),0);
  int count=N;
  if(i>=trials/2){
   count=8;
   for(int j=0;j<count;j++)swap(subset[j],subset[j+r.pick(N-j)]);
  }
  for(auto*u:{&previous,&next,&tmp})fill(u->begin(),u->end(),0);
  int p=N,q=N;
  for(int j=0;j<44;j++){
   int v=subset[r.pick(count)];
   int tally[513]={};
   for(int k=0;k<int(z.size());k++){
    int t=z[k].price(p,q,v,previous[k],next[k],tmp[k]);
    pred[k]=t-tmp[k]+256;tally[pred[k]]+=freq[k];
    previous[k]=t;
   }
   for(int k=0;k<int(z.size());k++)quality[k]+=tally[pred[k]];
   p=q;q=v;previous.swap(next);next.swap(tmp);
  }
 }
 m.proxy=L(z.size())*trials*44;
 return z[max_element(quality.begin(),quality.end())-quality.begin()];
}
// Greedy local chain design. For each prefix the next tile decision only
// needs the two preceding cost increments and the queried incidence bits.
using Word=array<int,28>;
Word acquire(const Inputs&t,const Bank&bank,RNG&r,Meter&m){
 Word best{};
 if(t.n==2){
  iota(best.begin(),best.begin()+N,0);
  for(int i=0;i<N;i++)swap(best[i],best[i+r.pick(N-i)]);
  fill(best.begin()+N,best.end(),best[N-1]);return best;
 }
 const auto &samples=bank.selected;
 int B=int(samples.size());
 U known[N]={};int cc=0;
 for(int j=0;j<2;j++){
  if(!m.feasible[j])continue;
  Constraints c;
  if(!c.prepare(t,j+2))continue;
  for(int i=0;i<N;i++)known[i]=cc?(known[i]&(c.f.pos[i]|c.f.neg[i])):(c.f.pos[i]|c.f.neg[i]);
  cc++;
 }
 // At most nine isolated pairs per order. Once the remaining paid
 // capacity permits, force all but one unknown of each row directly.
 if(cc==1){
  vector<int> missing;
  for(int i=0;i<N;i++){
   U open=ALL^known[i];
   while(pop(open)>1)missing.push_back(i*N+take(open));
  }
  if(!missing.empty()&&int(missing.size())<=9*(32-t.n)){
   best.fill(N);
   m.isolated=min(9,int(missing.size()));
   for(int j=0;j<m.isolated;j++){
    best[3*j]=missing[j]/N;best[3*j+1]=missing[j]%N;
   }
   return best;
  }
 }
 int prior[N][N]={};
 for(int i=0;i<t.n;i++)for(int j=1;j<28;j++){
  int a=t.x[i][j-1],b=t.x[i][j];
  if(a<N&&b<N)prior[a][b]++;
 }
 double ambiguity[N][N],scale[N]={};
 for(int a=0;a<N;a++)for(int b=0;b<N;b++){
  int c=0;for(auto &v:samples)c+=v.edge(a,b);
  double entropy=double(c)*(B-c)*4/(B*B);
  double unknown=(!(known[a]>>b&1))?1.:0.;
  ambiguity[a][b]=.82*entropy+.18*unknown;
  scale[a]+=ambiguity[a][b];
 }
 for(int b=0;b<N;b++)for(int a=0;a<N;a++)scale[b]+=.25*ambiguity[a][b];
 double maximum=max(1.,*max_element(scale,scale+N));
 // Incremental histogram cost h(k+1)-h(k) for entropy h(k)=k log2 k.
 vector<double> weight(B+1);for(int i=1;i<=B;i++)weight[i]=i*log2(i);
 vector<int> freq((B+1)*256),visited((B+1)*256);
 int tick=0;
 double top=-1e30;
 for(int cycle=0;cycle<4;cycle++){
  Word trial{};
  double sum=0;
  int count[N]={},seen[N][N]={};
  int a=N,b=N;
  vector<int> last(B),before(B),group(B),next(B),base(B),members(B);
  int bins=0;
  for(int j=0;j<28;j++){
   double bestValue=-1e30,quality=0.;
   int pick=0;
   bins=0;
   // Group particles by the last two visible changes.
   for(int k=0;k<B;k++){
    int code=(last[k]+120)*256+before[k]+120;
    int i=0;while(i<bins&&base[i]!=code)i++;
    if(i==bins){base[i]=code;members[i]=0;bins++;}
    group[k]=i;members[i]++;
   }
   double gross=0;
   for(int q=0;q<bins;q++)gross+=weight[members[q]];
   for(int c=0;c<N;c++){
    tick++;m.choices++;
    double h=gross;
    for(int k=0;k<B;k++){
     int delta=samples[k].price(a,b,c,-last[k]-before[k],-last[k],0);
     int at=group[k]*256+delta+120;
     if(visited[at]!=tick){visited[at]=tick;freq[at]=0;}
     int q=freq[at]++;
     h+=weight[q]-weight[q+1];
    }
    double score=h/B;
    if(j){
     double novelty=(ambiguity[b][c]+.28*ambiguity[c][b]);
     score+=.052*novelty+.012/(1+prior[b][c]);
     score/=1.+3*seen[b][c]+1.4*seen[c][b];
    }
    double future=(j<27?.09*scale[c]/maximum:0.);
    double value=score+future-(j?.021:.001)*count[c]+r.u()*(.008+.012*cycle);
    if(value>bestValue){bestValue=value;pick=c;quality=score;}
   }
   trial[j]=pick;sum+=quality;
   if(j)seen[b][pick]++;
   count[pick]++;
   for(int k=0;k<B;k++)next[k]=samples[k].price(a,b,pick,-last[k]-before[k],-last[k],0);
   before.swap(last);last.swap(next);a=b;b=pick;
  }
  if(sum>top){top=sum;best=trial;}
 }
 return best;
}
}
extern "C" int phrase_rival(int n,const int*x,const int*y,int buy,int*out,double*stats){
 try{
  if(n<2||n>32)return 1;
  const clock_t deadline=clock()+clock_t((buy?.55:3.8)*CLOCKS_PER_SEC);
  RNG r;r.s+=n*7264413ull+int(buy);
  Inputs data(n,x,y); Bank pool;Meter m;
  pool.make(data,r,buy,m,deadline);
  if(buy){
   auto w=acquire(data,pool,r,m);
   for(int i=0;i<28;i++)out[i]=w[i]==N?0:w[i]+1;
  }else{
   auto z=medoid(pool,r,m);
   if(data.loss(z)>pool.penalty)z=pool.fallback;
   m.loss=data.loss(z);
   out[0]=z.law;out[1]=z.key+1;
   for(int i=0;i<N;i++)for(int j=0;j<N;j++)out[2+24*i+j]=z.edge(i,j);
  }
  int j=0;
  for(L h:{m.quads,m.states,m.scans,m.steps,m.covers,m.sampled,m.valid,m.independent,m.discards,
           m.winners,m.proxy,m.repaired,m.choices,m.clipped,m.timeout})stats[j++]=double(h);
  for(int h:{m.bits[0],m.bits[1],m.rest[0],m.rest[1],m.feasible[0],m.feasible[1],m.posterior[0],m.posterior[1],
             m.fallback,m.isolated,buy?-1:m.loss})stats[j++]=h;
  stats[j++]=m.normal[0];stats[j++]=m.normal[1];
  return 0;
 }catch(...){return 2;}
}
