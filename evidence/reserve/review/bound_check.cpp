// Count labeled supports through minimum-degree extension and orbit weights.
// No graph isomorphism or generating function routines.
#include <algorithm>
#include <array>
#include <iostream>
#include <vector>
#include <map>
#include <cstdint>
using namespace std;
namespace {
using U=uint64_t;
constexpr U M=36288000000001ULL; // 10! times 10^7 plus one
U coeff[11][11];
int degree(int x){return __builtin_popcount(x);}
int first(int x){return __builtin_ctz(x);}
U times(U a,U b){return U((__uint128_t(a)*b)%M);}
struct Census{
    int target,links;
    array<int,11> need{},adj{};
    U ways[2][11]{};  // first dimension 0 biconnected, 1 triconnected
    U visited=0,children=0;
    vector<int> masks[11][11];
    explicit Census(int n,int e):target(n),links(e){
        need[n]=e;
        for(int h=n;h>0;h--)need[h-1]=need[h]-(2*need[h])/h;
        for(int i=0;i<n;i++)for(int a=0;a<(1<<i);a++)masks[i][degree(a)].push_back(a);
    }
    int component(int active){
        int reached=0,frontier=active&-active;
        while(frontier){
            int bit=frontier&-frontier;
            reached|=bit;
            frontier=(frontier|adj[first(bit)])&active&~reached;
        }
        return reached;
    }
    void collect(int size,int total,U weight,int least,int mask_min){
        int d=links-total; // degree of last (minimum-degree) vertex
        if(d<2||d>size||d>least+1)return;
        int mandatory=d>least?mask_min:0;
        if(degree(mandatory)>d)return;
        int all=(1<<size)-1;
        if(component(all)!=all)return;
        // The new vertex must hit every component after each possible
        // earlier cut. Deleting the new vertex itself tests the parent.
        int cuts[2][410]{},count[2]={};
        bool higher=d>=3;
        for(int i=0;i<size;i++){
            int remaining=all^(1<<i);
            int c=component(remaining);
            if(c!=remaining){
                higher=false;
                do{cuts[0][count[0]++]=c;remaining^=c;
                    if(remaining)c=component(remaining);
                }while(remaining);
            }
        }
        if(higher)for(int i=0;i<size;i++)for(int j=0;j<i;j++){
            int remaining=all^(1<<i)^(1<<j);
            int c=component(remaining);
            if(c!=remaining)do{
                cuts[1][count[1]++]=c;
                remaining^=c;if(remaining)c=component(remaining);
            }while(remaining);
        }
        int low=0,twos=0,ones=0;
        for(int i=0;i<size;i++){
            int v=degree(adj[i]);
            if(v==d)low|=1<<i;
            if(v==2)twos|=1<<i;
            if(v==1)ones|=1<<i;
        }
        visited++;
        for(int a:masks[size][d]){
            if((a&mandatory)!=mandatory)continue;
            int p=0;
            while(p<count[0]&&(cuts[0][p]&a))p++;
            if(p<count[0])continue;
            bool triple=higher;
            for(p=0;triple&&p<count[1];p++)if(!(cuts[1][p]&a))triple=false;
            int ties=1+degree(mandatory)+degree(low&~a);
            int n2=(d==2)+degree(ones&a)+degree(twos&~a);
            U add=times(weight,coeff[size+1][ties]);
            (ways[0][n2]+=add)%=M;
            if(triple)(ways[1][n2]+=add)%=M;
            children++;
        }
    }
    // Coalesce only proven permutations of the same small parent.
    map<U,U> batches[8];
    U encode(int n){
        int perm[8]{},p[8][8]{},width[8]{},k=0;
        if(n>7)abort();
        for(int d=0;d<n;d++){
            for(int j=0;j<n;j++)if(degree(adj[j])==d)p[k][width[k]++]=j;
            if(width[k])k++;
        }
        U best=~U(0);
        while(true){
            int t=0;
            for(int i=0;i<k;i++)for(int j=0;j<width[i];j++)perm[t++]=p[i][j];
            U key=0;
            for(int i=n-1;i>0;i--)for(int j=i-1;j>=0;j--)
                key=(key<<1)|((adj[perm[i]]>>perm[j])&1);
            best=min(best,key);
            int i=0;
            while(i<k&&!next_permutation(p[i],p[i]+width[i]))i++;
            if(i==k)return best;
        }
    }
    void decode(int n,U key){
        adj.fill(0);
        for(int i=1;i<n;i++)for(int j=0;j<i;j++){
            if(key&1){adj[i]|=1<<j;adj[j]|=1<<i;}key>>=1;
        }
    }
    void grow(int n,int total,U weight){
        if(n>target-1||n>9)return;
        int least=n,low=0;
        for(int j=0;j<n;j++){
            int d=degree(adj[j]);
            if(d<least){low=0;least=d;}
            if(d==least)low|=1<<j;
        }
        if(n==target-1){collect(n,total,weight,least,low);return;}
        for(int d=max(0,need[n+1]-total);d<=min({least+1,n,links-total});d++){
            int mandatory=d>least?low:0;
            if(degree(mandatory)>d)continue;
            int eligible=0;
            for(int h=0;h<n;h++)if(degree(adj[h])==d)eligible|=1<<h;
            for(int a:masks[n][d]){
                if((a&mandatory)!=mandatory)continue;
                int ties=1+degree(mandatory)+degree(eligible&~a);
                adj[n]=a;
                for(int z=a;z;z&=z-1)adj[first(z)]^=1<<n;
                U scale=times(weight,coeff[n+1][ties]);
                if(n<7)(batches[n+1][encode(n+1)]+=scale)%=M;
                else grow(n+1,total+d,scale);
                for(int z=a;z;z&=z-1)adj[first(z)]^=1<<n;
                adj[n]=0;
            }
        }
    }
    void answer(){
        batches[0][0]=1;
        for(int j=0;j<=min(target-1,7);j++)for(auto t:batches[j]){
            decode(j,t.first);
            grow(j,degree(t.first),t.second);
        }
        cout<<"{\"n\":"<<target<<",\"m\":"<<links<<",\"parents\":"<<visited<<",\"extensions\":"<<children;
        for(int k=0;k<2;k++){
            cout<<(k?",\"three\":[":",\"two\":[");
            for(int i=0;i<=target;i++){if(i)cout<<',';cout<<ways[k][i];}
            cout<<']';
        }
        cout<<"}"<<endl;
    }
};
}
int main(int argc,char** argv){
    for(int n=1;n<=10;n++)for(int k=1;k<=n;k++){
        U reciprocal=(M*(k-1)+1)/k;
        coeff[n][k]=times(n,reciprocal);
    }
    if(argc==3){
        int n=stoi(argv[1]),m=stoi(argv[2]);
        if(n<4||n>10||m<0||2*m>n*(n-1))return 1;
        Census(n,m).answer();
        return 0;
    }
    for(int n=8;n<=10;n++)Census(n,24).answer();
}
