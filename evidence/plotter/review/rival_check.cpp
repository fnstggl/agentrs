// Separate coordinate-and-visits implementation for all template inputs.
#include <array>
#include <algorithm>
#include <cstdint>
using U=std::uint64_t;
using W=std::uint32_t;
using B=std::uint8_t;
using Script=std::array<B,32>;
using Code=std::array<B,6>;
constexpr U allowed=((U(1)<<49)-1)^1^2^128;
W simulate(const Script &w,const Code &v,bool toggle){
 B visits[7][7]{};
 int u=0,t=0;
 visits[0][0]=1;
 W result=0;
 for(int k=0;k<32;++k){
  int d=v[w[k]];
  u=(u+d/7)%7;
  t=(t+d%7)%7;
  B &c=visits[u][t];
  if(toggle?c%2:c>0)result|=W(1)<<k;
  ++c;
 }
 return result;
}
#include <iostream>
#include <vector>
#include <cassert>
struct Entry{
 W y;
 std::array<B,4> p;
};
Script read(){
 std::string s;
 std::cin>>s;
 assert(s.size()==32);
 Script w;
 for(int i=0;i<32;++i)w[i]=s[i]-'0';
 return w;
}
int main(){
 Script lead[2]={read(),read()};
 Script duo[2]={read(),read()};
 Script backup[3];
 for(auto &w:backup)w=read();
 for(int m=0;m<2;++m){
  std::vector<Entry> data;
  data.reserve(46*45*44*43);
  std::vector<W> last;
  for(U a=allowed;a;a&=a-1){
   B i=__builtin_ctzll(a);
   U c1=allowed^(U(1)<<i);
   for(U b=c1;b;b&=b-1){
    B j=__builtin_ctzll(b);
    last.push_back(simulate(duo[m],{1,7,i,j},m));
    U c2=c1^(U(1)<<j);
    for(U c=c2;c;c&=c-1){
     B k=__builtin_ctzll(c);
     for(U d=c2^(U(1)<<k);d;d&=d-1){
      B l=__builtin_ctzll(d);
      data.push_back({simulate(lead[m],{1,7,i,j,k,l},m),{i,j,k,l}});
     }
    }
   }
  }
  assert(last.size()==2070&&data.size()==46*45*44*43);
  std::sort(last.begin(),last.end());
  assert(std::unique(last.begin(),last.end())==last.end());
  std::sort(data.begin(),data.end(),[](auto a,auto b){return a.y<b.y;});
  int worst=0;
  U volume=0, used[4]{};
  for(int i=0;i<int(data.size());){
    int j=i+1;
    while(j<int(data.size())&&data[j].y==data[i].y)++j;
    int size=j-i;
    worst=std::max(worst,size);
    volume+=size*size;
    if(size==1)++used[0];
    else{
      assert(size<128);
      W other[128];
      int q=0;
      for(;q<3;++q){
       for(int t=i;t<j;++t){
         auto [a,b,c,d]=data[t].p;
         other[t-i]=simulate(backup[q],{1,7,a,b,c,d},m);
       }
       std::sort(other,other+size);
       if(std::unique(other,other+size)==other+size)break;
      }
      assert(q<3);
      ++used[q+1];
    }
    i=j;
  }
  std::cout<<"mode "<<m+2<<" inputs "<<data.size()<<" worst "<<worst<<" summed sizes "<<volume<<" split table";
  for(int q=0;q<=3;q++)std::cout<<" "<<used[q];std::cout<<std::endl;
 }
}
