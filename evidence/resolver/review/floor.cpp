// Fixed coverage diagnostic. All macros and arithmetic local to this file.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <array>
using namespace std;
namespace {
using U=uint64_t; using W=uint32_t;
constexpr int N=120, D=2048, H=1<<15, NT=1+2*N;
constexpr int mult(int a,int b,int c) {return a==c?1:a==b||b==c?3:6;}
U power(int n){U x=1;while(n-->0)x*=3;return x;}

// Traverse *observations* including both versions of all divided votes.
void split(U* result,int a,int b,int c,W x,W majority,W varying,U likelihood,U& leaves) {
    if (!varying) {
        U* row=result+x*N;
        row[a]+=likelihood; row[b]+=likelihood; row[c]+=likelihood;
        leaves++;
        return;
    }
    W bit=varying & -varying;
    split(result,a,b,c,x,majority,varying^bit,likelihood*(1+!(majority&bit)),leaves);
    split(result,a,b,c,x|bit,majority,varying^bit,likelihood*(1+!!(majority&bit)),leaves);
}

using Plan=array<int,6>;
struct Belief {
    double m[NT]{}, mass=0, second=0;
    int compatible=0;
};
// One likelihood, never tied to the generating law. 'out' retains all
// component sums for scoring the decision after it is locked.
void dynamic(const W* z,W actual,const int* ids,const double* K,Belief& out) {
    double inverse[32];inverse[0]=1.;
    for(int j=1;j<=31;j++)inverse[j]=inverse[j-1]/3.;
    W wrong[N];
    for(int i=0;i<N;i++)wrong[i]=z[i]^actual;
    for(int a=0;a<N;a++)for(int b=a;b<N;b++){
        W both=wrong[a]&wrong[b], either=wrong[a]|wrong[b];
        for(int c=b;c<N;c++){
            W v=wrong[c];
            if (v&both)continue;
            W all=either|v;
            W dissent=both|(v&either);
            double w=mult(a,b,c)*inverse[__builtin_popcount(all)]*
                     (W(1)<<__builtin_popcount(all^dissent));
            out.mass+=w;
            out.m[a]+=w;out.m[b]+=w;out.m[c]+=w;
            int p=ids[a],q=ids[b],r=ids[c];
            out.second+=w*(K[D*p+p]+K[D*q+q]+K[D*r+r]+
                      2*(K[D*p+q]+K[D*p+r]+K[D*q+r]));
            out.compatible++;
        }
    }
    out.second/=9;
    for(int i=0;i<N;i++) out.m[i]/=3;
}

Plan project(const int* ids,const double* K,const double* m,U& scored) {
    double q[D]{},diag[D],row[D];
    for(int i=0;i<NT;i++)if(m[i]>0){
        const double* g=K+ids[i]*D;
        for(int j=0;j<D;j++)q[j]+=m[i]*g[j];
    }
    for(int j=0;j<D;j++)diag[j]=K[D*j+j];
    Plan p;
    for(int k=0;k<6;k++){
        for(int j=0;j<D;j++)row[j]=diag[j]-2*(k+1)*q[j];
        for(int i=0;i<k;i++){
            const double* g=K+p[i]*D;
            for(int j=0;j<D;j++)row[j]+=2*g[j];
        }
        p[k]=int(min_element(row,row+D)-row);
        scored+=D;
    }
    for(int it=0;it<10;it++){
        bool changed=false;
        for(int k=0;k<6;k++){
            for(int j=0;j<D;j++)row[j]=diag[j]-12*q[j];
            for(int i=0;i<6;i++)if(i!=k) {
                const double* g=K+p[i]*D;
                for(int j=0;j<D;j++)row[j]+=2*g[j];
            }
            int best=int(min_element(row,row+D)-row);
            if(row[best]<row[p[k]]-1.e-12){p[k]=best;changed=true;}
            scored+=D;
        }
        if(!changed)break;
    }
    return p;
}

// Build the joint posterior and lock the six votes before looking up
// any law-specific grade. No conditional-on-law output selects a plan.
bool cold(const W* z,W y,const int* ids,const double* K,int* votes,
          double* loss,U* work) {
    Belief post[4];
    if (z[0]==y) {post[0].mass=2.*N*N*N;post[0].m[0]=post[0].mass;
        post[0].second=post[0].mass*K[ids[0]*D+ids[0]];post[0].compatible++;}
    for(int i=0;i<N;i++)if(z[1+i]==y){
        post[1].mass+=N*N; post[1].m[i]+=N*N;
        post[1].second+=N*N*K[ids[i+1]*D+ids[i+1]];post[1].compatible++;
    }
    dynamic(z+1,y,ids+1,K,post[2]);
    dynamic(z+1+N,y,ids+1+N,K,post[3]);
    double m[NT]={},sum=0;
    const int begin[]={0,1,1,N+1};
    for(int a=0;a<4;a++){
        sum+=post[a].mass;
        work[a]=post[a].compatible;
        for(int i=0;i<(a?N:1);i++) m[i+begin[a]]+=post[a].m[i];
    }
    if(!(sum>0))return false;
    for(double& w:m)w/=sum;
    work[4]=0;
    Plan p=project(ids,K,m,work[4]);
    copy(p.begin(),p.end(),votes);
    double norm=0;
    for(int i:p)for(int j:p)norm+=K[i*D+j]/36;
    for(int a=0;a<4;a++){
        auto& u=post[a];
        loss[a]=-1;
        if(!u.mass)continue;
        double inner=0;
        for(int i=0;i<(a?N:1);i++)if(u.m[i]>0)
            for(int j:p)inner+=K[ids[begin[a]+i]*D+j]*u.m[i];
        loss[a]=norm+(u.second-inner/3)/u.mass;
    }
    return true;
}
}
extern "C" U prefix16(const W* z,U* result){
    U leaves=0;
    for(int a=0;a<N;a++)for(int b=a;b<N;b++)for(int c=b;c<N;c++){
        W x=z[a],y=z[b],w=z[c],ones=x&y&w, varying=(x|y|w)^ones;
        W majority=(x&y)|(y&w)|(w&x);
        if((x|y|w)>=H)return 0;
        U scale=mult(a,b,c)*power(15-__builtin_popcount(varying));
        split(result,a,b,c,ones,majority,varying,scale,leaves);
    }
    return leaves;
}
extern "C" int cold32(int n,const W* z,const W* y,const int* ids,const double* K,
                      int* votes,double* loss,U* work,double* seconds){
    for(int j=0;j<NT;j++)if(z[j]>>31||ids[j]<0||ids[j]>=D)return -1;
    for(int t=0;t<n;t++){
        auto start=clock();
        if((y[t]>>31)||!cold(z,y[t],ids,K,votes+6*t,loss+4*t,work+5*t))return -1;
        seconds[t]=double(clock()-start)/CLOCKS_PER_SEC;
    }
    return 0;
}
