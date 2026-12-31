// Enumerate 8 by 8 stamps from pair counts. Every lift is an integer check.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <map>
#include <vector>
using namespace std;
using U = uint64_t;
using Four = array<int,4>;
using Vec = array<int,16>;
using Tallies = array<U,12>;
struct Limit {};
int chi(int z,int h) {return __builtin_parity(z&h)?-1:1;}
int sub(int r,int c) {return 4*(r&3)+(c&3);}
int pos(int q,int h) {return (q/4+4*(h/2))*8+(q%4+4*(h%2));}
int add(int p,int t) {return ((p/8+t/8)&7)*8+((p+t)&7);}
struct Small {Four values,autocorr;};
struct SignedRow {Vec f; int even,negative;};
struct Rebuild {
    array<int,64> pair_count;
    array<Vec,4> wanted{};
    array<vector<Small>,17> parts;
    int step[16][16]{},factor[4][16][16]{};
    Tallies bills{};
    vector<U> matches;
    Vec a{};
    int odd=0,even=0,invert=0,first=0;
    U cap;
    explicit Rebuild(array<int,64> k,U amount):pair_count(k),cap(amount) {
        for (int t=0;t<16;t++) {
            for (int h=0;h<4;h++) for (int z=0;z<4;z++)
                wanted[z][t]+=chi(z,h)*k[pos(t,h)];
            for (int p=0;p<16;p++) {
                int r=p/4+t/4,c=p%4+t%4;
                step[t][p]=sub(r,c);
                for (int z=0;z<4;z++)factor[z][t][p]=chi(z,2*(r/4)+c/4);
            }
        }
        for(int raw=0;raw<625;raw++) {
            int n=raw,total=0;
            Small x{};
            for(int &v:x.values){v=n%5;n/=5;total+=v;}
            for(int j=0;j<4;j++) for(int i=0;i<4;i++)
                x.autocorr[j]+=x.values[i]*x.values[i^j];
            parts[total].push_back(x);
        }
    }
    bool agree(int z,int t,const Vec &f) {
        ++bills[7];
        int sum=0;
        for(int i=0;i<16;i++)sum+=f[i]*f[step[t][i]]*factor[z][t][i];
        return sum==wanted[z][t];
    }
    void lift(int z,vector<SignedRow> &out) {
        int count = wanted[z][0]-__builtin_popcount(odd);
        if(count<0 || count%4)return;
        count/=4;
        for(int s=even;;s=(s-1)&even){
            if(__builtin_popcount(s)==count){
                Vec f{};
                for(int j=0;j<16;j++)f[j]=((odd>>j)&1)+2*((s>>j)&1);
                int freebits=(s|odd) ^ (z==3?0:first);
                for(int negative=freebits;;negative=(negative-1)&freebits){
                    if(++bills[5]>cap)throw Limit{};
                    Vec trial=f;
                    for(int b=negative;b;b&=b-1){
                        int j=__builtin_ctz(b);
                        trial[j]=-trial[j];
                    }
                    bool good=agree(z,z==1?8:z==2?2:10,trial);
                    if(good)for(int t:{1,5,9,13})if(!agree(z,t,trial)){good=false;break;}
                    if(good){++bills[6];out.push_back({trial,s,negative&odd});}
                    if(!negative)break;
                }
            }
            if(!s)break;
        }
    }
    void validate(const Vec& f,const Vec& g,const Vec& h) {
        U mask=0;
        for(int i=0;i<16;i++) for(int u=0;u<4;u++){
            int x=a[i]+chi(1,u)*f[i]+chi(2,u)*g[i]+chi(3,u)*h[i];
            if(x==4)mask|=U(1)<<pos(i,u);
            else if(x!=0)throw 1;
        }
        if(__builtin_popcountll(mask)!=17)throw 2;
        for(int t=0;t<64;t++)if(pair_count[t]>=0){
            int v=0;
            for(U active=mask;active;active&=active-1)
                v+=(mask>>add(__builtin_ctzll(active),t))&1;
            if(v!=pair_count[t])throw 3;
            ++bills[10];
        }
        matches.push_back(mask);
        if(matches.size()>200000)throw Limit{};
    }
    void combine(){
        odd=even=invert=0;
        for(int p=0;p<16;p++){
            if(a[p]%2)odd|=1<<p;
            if(a[p]==2)even|=1<<p;
            if(a[p]==3)invert|=1<<p;
        }
        first=odd&-odd;
        vector<SignedRow> one,two,three;
        lift(1,one);
        if(one.empty())return;
        lift(2,two);
        if(two.empty())return;
        lift(3,three);
        if(three.empty())return;
        map<pair<int,int>,vector<int>> by_key;
        for(size_t i=0;i<three.size();++i)
            by_key[{three[i].even,three[i].negative}].push_back(i);
        for(auto &f:one)for(auto &g:two){
            if(++bills[8]>cap)throw Limit{};
            if(f.even&g.even)continue;
            auto it=by_key.find({even^f.even^g.even,invert^f.negative^g.negative});
            if(it!=by_key.end())for(int idx:it->second){
                ++bills[9];
                validate(f.f,g.f,three[idx].f);
            }
        }
    }
    void coarse(const Four &b){
        Four target={wanted[0][0],wanted[0][2],wanted[0][8],wanted[0][10]};
        map<Four,vector<pair<const Small*,const Small*>>> left;
        for(auto &x:parts[b[0]])for(auto &y:parts[b[1]]){
            Four key;
            for(int j=0;j<4;j++)key[j]=x.autocorr[j]+y.autocorr[j];
            left[key].push_back({&x,&y});
            ++bills[2];
        }
        for(auto &z:parts[b[2]])for(auto &w:parts[b[3]]){
            ++bills[2];
            Four key;
            for(int j=0;j<4;j++)key[j]=target[j]-z.autocorr[j]-w.autocorr[j];
            auto it=left.find(key);
            if(it==left.end())continue;
            for(auto xy:it->second){
                if(++bills[3]>cap)throw Limit{};
                const Small *row[]={xy.first,xy.second,&z,&w};
                for(int p=0;p<4;p++)for(int j=0;j<4;j++)
                    a[(p/2)*4+(p%2)+8*(j/2)+2*(j%2)]=row[p]->values[j];
                // Keep one orientation under the remaining even translations.
                bool good=true;
                for(int t:{2,8,10}){
                    for(int i=0;i<16;i++)if(a[i]!=a[step[t][i]]){
                        if(a[i]<a[step[t][i]])good=false;
                        break;
                    }
                    if(!good)break;
                }
                if(!good)continue;
                for(int t:{1,5,9,13})if(!agree(0,t,a)){good=false;break;}
                if(!good)continue;
                ++bills[4];
                combine();
            }
        }
    }
    void run(){
        Four total{};
        for(int t=0;t<16;t++){
            int parity=2*((t/4)&1)+(t&1);
            if(parity!=2)total[parity]+=wanted[0][t];
        }
        total[2]=289-total[0]-total[1]-total[3];
        for(int i=0;i<=16;i++)for(int j=0;j<=17-i;j++)for(int k=0;k<=17-i-j;k++){
            ++bills[0];
            Four b={i,j,k,17-i-j-k};
            bool good=true;
            for(int t=0;t<4;t++){
                Four shifted{};
                int value=0;
                for(int q=0;q<4;q++){ shifted[q]=b[q^t];value+=b[q]*shifted[q];}
                if(value!=total[t] || shifted>b){good=false;break;}
            }
            if(good){++bills[1];coarse(b);}
        }
        bills[11]=matches.size();
    }
};

int main(){
    U cap=0;
    array<int,64> known;
    while(cin>>cap){
        for(int &v:known)if(!(cin>>v))return 2;
        if(known[0]!=17)return 3;
        for(int t=0;t<64;t++){
            int v=known[t];
            if((v<0)!=bool((t&8)&&!(t&1)) || v>17)return 4;
        }
        Rebuild checker(known,cap);
        bool complete=true;
        try {checker.run();}
        catch(Limit&){complete=false;}
        cout<<complete;
        for(U value:checker.bills)cout<<' '<<value;
        cout<<' '<<checker.matches.size();
        for(U value:checker.matches)cout<<' '<<value;
        cout<<endl;
    }
}
