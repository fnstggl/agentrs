// Independent reconstruction on paid records. Enumerate every unordered
// binary computation with distinct leaves. No interpreter, prior, or beam.
#include <bits/stdc++.h>
using namespace std;
struct Term {array<short,32> z;string code;};
int f(int a,int b,int op) {
    switch(op){case 0:return a+b;case 1:return max(a,b);
               case 2:return min(a,b);default:return abs(a-b);}
}
int main(){
  int n;
  while(cin>>n){
    if(n<1 || n>32)return 1;
    int x[32],y[32];
    for(int q=0;q<n;q++)cin>>x[q]>>y[q];
    vector<Term> bank[64];
    double err=1e99;
    string best;
    long long tried=0,exact=0,steps=0;
    for(int d=1;d<=6;d++){
      for(int mask=1;mask<64;mask++){
        if(__builtin_popcount(mask)!=d)continue;
        auto visit=[&](const Term* a,const Term* b,int op,int bit){
          Term c{};
          tried++;
          int su=0,sv=0,uu=0,vv=0;
          for(int q=0;q<n;q++){
            ++steps;
            int z=c.z[q]=a?f(a->z[q],b->z[q],op):((x[q]>>(bit*2))&3);
            int u=z-y[q],v=z+y[q];
            su+=u;sv+=v;uu+=u*u;vv+=v*v;
            if(d==6 && err==0 && q && u!=c.z[0]-y[0] && v!=c.z[0]+y[0])return;
          }
          double loss=min(n*uu-su*su,n*vv-sv*sv);
          exact+=loss==0;
          if(d<6||loss<err)c.code=a?("["+to_string(op)+","+a->code+","+b->code+"]"):to_string(bit);
          if(loss<err){err=loss;best=c.code;}
          if(d<6)bank[mask].push_back(move(c));
        };
        if(d==1)visit(nullptr,nullptr,0,__builtin_ctz(mask));
        for(int sub=(mask-1)&mask;sub;sub=(sub-1)&mask){
          int other=mask^sub;
          if(sub>=other)continue;
          for(auto &a:bank[sub])for(auto &b:bank[other])
            for(int op=0;op<4;op++)visit(&a,&b,op,0);
        }
      }
      if(d==4||d==5||d==6)cout<<"["<<best<<","<<tried<<","<<steps<<","<<exact<<","<<err<<"]\n";
    }
  }
}
