#include <array>
#include <vector>
#include <algorithm>
#include <iostream>
#include <cmath>
#include <random>
#include <cstdint>
using namespace std;
using row=array<int,9>;
using word=array<int,10>;
mt19937 rng(123908);
int cost[31],mode,m;
uint64_t blocks=0,tries=0;
vector<row> labels;
int s(int b){return rng()%b;}
int query(const word &w,const row&r){
 ++blocks;
 int p[6]={}, pp[6]={},ans=0;
 for(int t:w){
  int j=r[t>>4],x=t&15;
  ans+=cost[abs(mode?x-2*p[j]+pp[j]:x-p[j])];
  pp[j]=p[j];p[j]=x;
 }
 return ans;
}
int get_label(){int a=s(3+m);return a<m?a:a+6-m;}
int drawval(){int v[]={0,1,2,3,4,7,8,14,15};return s(2)?s(16):v[s(9)];}
word randomw(){
 word w;
 for(int j=0;j<10;j++)w[j]=(j<m?j:j<m+3?6+j-m:get_label())*16+drawval();
 shuffle(w.begin(),w.end(),rng);
 return w;
}
word shift(word w){
 int u=s(10),v=s(10);
 switch(s(8)){
 case 0:case 1:swap(w[u],w[v]);break;
 case 2:w[u]=get_label()*16+(w[u]&15);break;
 case 3:w[u]=get_label()*16+drawval();break;
 case 4:if(v<u)swap(u,v);reverse(w.begin()+u,w.begin()+v+1);break;
 default: w[u]=(w[u]&240)+(s(3)?drawval():((w[u]+(s(2)?1:-1))&15));
 }
 return w;
}
vector<row> bucket(const word&w,int k){
 vector<row> out;
 for(auto& r:labels)if(query(w,r)==k)out.push_back(r);
 return out;
}
void print(const word&w){for(int x:w)cout<<x<<" ";cout<<endl;}
int loss(const word&w,const vector<row>&rows,bool outer){
 ++tries;
 int bins[51]={},maximum=0,coll=0;int64_t l=0;
 for(auto &r:rows){
  int x=query(w,r);coll+=bins[x];
  maximum=max(maximum,++bins[x]);
 }
 if(!outer)return coll;
 for(int k:bins)l+=k*k*k;
 return maximum*400+l/120;
}
pair<int,word> find(const vector<row>&rows,bool outer,int reps,int steps){
 int record=100000000;word best={};
 for(int i=0;i<reps;i++){
  word w=randomw();
  int score=loss(w,rows,outer);
  for(int j=0;j<steps;j++){
    auto alt=shift(w);
    int val=loss(alt,rows,outer);
    if(val<record){record=val;best=alt;if(!record)return {0,best};}
    if(val<=score||s(100000)<100000*exp((score-val)/((outer?1100.:2.0)*(steps-j)/steps))){w=alt;score=val;}
  }
 }
 return {record,best};
}
int solve(){
 for(int i=0;i<31;i++)cost[i]=i?32-__builtin_clz(i):0;
 for(int x=0;x<=min(5,m);x++)for(int y=0;y<=min(5,max(x+1,m));y++)for(int z=0;z<=min(5,max({m,x+1,y+1}));z++)labels.push_back({0,1,2,3,4,5,x,y,z});
 auto [sc,a]=find(labels,true,20,3000);
 cout<<"main ";print(a);
 vector<pair<int,int>> cases;
 for(int i=0;i<51;i++){
  auto v=bucket(a,i);if(v.size())cases.emplace_back(-v.size(),i);
 }
 sort(cases.begin(),cases.end());
 int failures=0;
 for(auto [n,k]:cases){
  auto v=bucket(a,k);
  auto [score,w]=find(v,false,40,2500);
  cout<<k<<" "<<-n<<" "<<score<<" ";print(w);
  failures+=score>0;
 }
 return failures;
}
int main(int argc,char**argv){m=atoi(argv[1]);mode=atoi(argv[2]);int failures=solve();cerr<<tries<<" "<<blocks<<endl;return failures;}
