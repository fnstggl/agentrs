// Exact Delta fan-out and first-choice obstruction. Requires 128-bit integers.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace std;
using U=uint64_t;
using I=int64_t;
using Big=__int128;
static_assert(sizeof(unsigned)==4);
void check(bool ok){if(!ok)throw runtime_error("certificate failed");}
int cost(int x){return x?32-__builtin_clz(abs(x)):0;}

namespace fan {
int w[10];
U edge[16][65536],visited,checked,attained;

// Bits of a state identify the most recent record in each occupied context.
// Bits of its value encode reachable totals in half-cost units.
int actual(){
 U dp[2][1024]={};
 dp[0][0]=1;
 for(int t=0;t<10;t++){
  U* old=dp[t&1];U* now=dp[1-(t&1)];
  int add=1<<t;
  fill(now+add,now+2*add,0);
  for(int i=add/2;i<add;i++){
   U v=old[i];
   if(!v)continue;
   if(__builtin_popcount(i)<6)now[i+add]|=v<<cost(w[t]);
   for(int p=i;p;p&=p-1){
    int j=__builtin_ctz(p);
    now[(i^(1<<j))+add]|=v<<cost(w[t]-w[j]);
   }
  }
 }
 U all=0;
 for(int i=512;i<1024;i++)all|=dp[0][i];
 return __builtin_popcountll(all);
}

void visit(int t,int values,U scores){
 if(t==10){
  visited++;
  if(__builtin_popcountll(scores)>=35){
   checked++;
   int n=actual();
   check(n<=35);
   attained+=(n==35);
  }
  return;
 }
 for(int x=0;x<16;x++){
  U next=0;
  for(U row=edge[x][values];row;row&=row-1)
   next|=scores<<__builtin_ctzll(row);
  int range=64-__builtin_clzll(next)-__builtin_ctzll(next);
  if(range+4*(9-t)<35)continue;
  w[t]=x;
  visit(t+1,values|(1<<x),next);
 }
}

void prove(){
 for(int x=0;x<16;x++)for(int v=1;v<65536;v++)
  for(int i=0;i<16;i++)if(v&(1<<i))edge[x][v]|=1<<cost(x-i);
 visit(0,1,1);
 check(attained>0);
 cout<<"{\"fan\":{\"visited\":"<<visited<<",\"checked\":"<<checked
     <<",\"relaxed_35\":"<<attained<<"},";
}
}

namespace pairs {
int order[6],len[6],ix[6][10],v[6],edges[128];
U steps,immediate,dfs;

// Change in half cost when merging two previously separate channels.
int price(int x,int y){
 int credit=0,last=0,a=0,b=0,u=0,t=0;
 while(a<len[x]||b<len[y]){
  bool first=b==len[y]||(a<len[x]&&ix[x][a]<ix[y][b]);
  int next=first?(v[x]>>(4*a++))&15:(v[y]>>(4*b++))&15;
  credit+=cost(next-last)-cost(next-(first?u:t));
  last=next;
  (first?u:t)=next;
 }
 return credit;
}

bool escape(int h){
 if(h==6)return true;
 int i=order[h],used[6]={};
 for(v[i]=0;v[i]<(1<<(4*len[i]));++v[i]){
  steps++;
  bool ok=true;
  int u=0;
  for(int k=0;k<h;k++){
   int j=order[k],z=price(i,j),bit=(1<<i)|(1<<j);
   if(!z||edges[64+z]||(edges[64-z]&&!(edges[64-z]&bit))){ok=false;break;}
   edges[64+z]=bit;
   used[u++]=64+z;
  }
  if(ok&&escape(h+1))return true;
  while(u)edges[used[--u]]=0;
 }
 return false;
}

void prove(int w[]){
 fill(len,len+6,0);
 for(int t=0;t<10;t++)ix[w[t]][len[w[t]]++]=t;
 if(len[w[9]]==1){immediate++;return;}
 dfs++;
 for(int k=0;k<6;k++){order[k]=k;check(len[k]>0&&len[k]<=5);}
 stable_sort(order,order+6,[](int u,int v){return len[u]<len[v];});
 check(!escape(0));
}
}

namespace spread {
struct Partition{array<int,10> labels;U n;};
U capacities[11];
int w[10],sizes[6];
vector<Partition> tables[11];

void generate(int j,int k,Partition p){
 tables[j].push_back(p);
 if(j==10)return;
 for(int h=0;h<6&&h<=k;h++){
  if(sizes[h]>=6)continue;
  auto r=p;
  r.labels[j]=h;
  r.n*=6-sizes[h];
  if(h==k)r.n*=6-k;
  sizes[h]++;
  generate(j+1,max(k,h+1),r);
  sizes[h]--;
 }
}

// The floating work only proposes two witnesses. Integer residuals certify them.
constexpr I Q=1000000000000LL;
constexpr I threshold=817*Q/10;
I certificate(int q){
 U n=capacities[q];
 U cnt[10][10][10][10]={},sums[10][10]={};
 for(const auto& p:tables[q]){
  int last[6]={},a[10];
  for(int j=0;j<10;j++){
   int t=p.labels[w[j]];
   a[j]=last[t];
   last[t]=j+1;
   sums[j][a[j]]+=p.n;
   for(int i=1;i<j;i++)cnt[i][j][a[i]][a[j]]+=p.n;
  }
 }
 double R[54][54]={},D[54]={},L[54][54]={},S[54][54]={};
 I exact[54][54];
 int row[54],pred[54],m=0;
 for(int i=1;i<10;i++)for(int a=0;a<=i;a++)if(sums[i][a]>0){
  row[m]=i;pred[m++]=a;
 }
 for(int i=0;i<m;i++){
  D[i]=.08;
  for(int j=0;j<m;j++){
   int a=row[i],b=row[j],x=pred[i],y=pred[j];
   U both=a==b?(x==y?sums[a][x]:0):a<b?cnt[a][b][x][y]:cnt[b][a][y][x];
   Big num=Big(both)*n-Big(sums[a][x])*sums[b][y];
   exact[i][j]=I((num*100000000)/(Big(n)*n))*10000;
   S[i][j]=double(both)/n-double(sums[a][x])/n*(double(sums[b][y])/n);
   D[i]+=abs(S[i][j]);
  }
 }
 auto factor=[&](){
  for(int i=0;i<m;i++)for(int j=0;j<=i;j++){
   double v=(i==j?D[i]:0)-S[i][j];
   for(int k=0;k<j;k++)v-=L[i][k]*L[j][k];
   check(isfinite(v)&&(i!=j||v>0));
   L[i][j]=i==j?sqrt(v):v/L[j][j];
  }
 };
 // Coordinate descent for a diagonal upper bound, via inverse updates.
 for(double eta:{.08,.04,.02,.01,.005,.002,.001,.0005,.0002,.0001}){
  factor();
  for(int i=m-1;i>=0;i--)for(int j=m-1;j>=i;j--){
   double v=i==j?1/L[i][i]:0;
   for(int k=i+1;k<m;k++)v-=L[k][i]*R[k][j];
   R[j][i]=R[i][j]=v/L[i][i];
  }
  for(int step=0;step<5;step++)for(int i=0;i<m;i++){
   double z=1/R[i][i]-eta;
   D[i]-=z;
   double tmp[54];
   for(int j=0;j<m;j++)tmp[j]=R[i][j];
   double f=z/(eta*R[i][i]);
   for(int j=0;j<m;j++)for(int k=0;k<m;k++)R[j][k]+=f*tmp[j]*tmp[k];
  }
  double score=0;
  for(int i=0;i<m;i++)score+=4*D[i];
  if(score<80)break;
 }
 factor();
 I d[54],b[54][54];
 Big total=0;
 for(int i=0;i<m;i++){
  check(D[i]>=0&&D[i]<100);
  d[i]=llround(D[i]*Q);
  total+=d[i];
  for(int j=0;j<=i;j++){
   check(abs(L[i][j])<10);
   b[i][j]=llround(L[i][j]*1000000);
  }
 }
 for(int i=0;i<m;i++)for(int j=0;j<m;j++){
  I error=exact[i][j]-(i==j?d[i]:0);
  for(int k=0;k<=min(i,j);k++)error+=b[i][k]*b[j][k];
  total+=abs(error)+10000;
 }
 if(4*total>threshold)return -1;
 return I(4*total);
}

int counts[11],passed[11];
I worst[11];
void walk(int t,int q){
 if(t==10){
  counts[q]++;
  if(q<6)return;
  I x=certificate(q);
  if(x<0){
   check(q==6);
   pairs::prove(w);
  }else{
   worst[q]=max(worst[q],x);
   passed[q]++;
  }
  return;
 }
 for(int s=0;s<=q;s++){w[t]=s;walk(t+1,max(q,s+1));}
}

void prove(){
 generate(0,0,Partition{{},1});
 U n=1;
 for(int i=0;i<=10;i++){
  if(i)n*=37-i;
  for(auto&p:tables[i])capacities[i]+=p.n;
  check(n==capacities[i]&&n<=922393263052800ULL);
 }
 // Genuine 35-level example with ten distinct channels. Every positive
 // partial partition in tables[10] extends to a balanced full assignment.
 const int vals[]={8,0,8,8,8,9,1,0,9,1};
 U keys=0;
 for(const auto& p:tables[10]){
  int last[6]={},sum=0;
  for(int j=0;j<10;j++){
   int g=p.labels[j];
   sum+=cost(vals[j]-last[g]);
   last[g]=vals[j];
  }
  keys|=U(1)<<sum;
 }
 check(__builtin_popcountll(keys)==35);
 // Compare each probability with rho=319/10000, strictly above 35^13/N.
 Big N=1,leaves=1;
 for(int j=0;j<6;j++){
  U binomial=1;
  for(int i=1;i<=6;i++)binomial=binomial*(36-6*j-i+1)/i;
  N*=binomial;
 }
 N/=720;
 for(int i=0;i<13;i++)leaves*=35;
 check(leaves*10000<319*N);
 check(319*319*(10+12*817)<1000000000);
 U clean=720*46656,merge=720*7776*5,two=360*1296*25;
 check(10000ULL*720*7776>319*capacities[5]); // all distinct through five
 check(10000*(clean+merge)>319*capacities[6]);
 check(10000*2*merge>319*capacities[6]);
 check(10000*(clean+two)>319*capacities[6]);
 walk(0,0);
 cout<<"\"first\":[";
 for(int q=1;q<=10;q++){
  if(q>1)cout<<",";
  cout<<"{\"channels\":"<<q<<",\"schedules\":"<<counts[q]<<",\"variance_checked\":"<<passed[q]
      <<",\"bound_times_1e12\":"<<worst[q]<<"}";
 }
 cout<<"],\"last_single\":"<<pairs::immediate<<",\"fallback\":"<<pairs::dfs
     <<",\"partial_assignments\":"<<pairs::steps<<"}"<<endl;
}
}

int main(){fan::prove();spread::prove();}
