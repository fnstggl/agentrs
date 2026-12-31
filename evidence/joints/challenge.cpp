// Standalone search kernels. The assignment bit at position i is mount i.
#include <type_traits>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
namespace {
using namespace std;
using Word=const uint8_t*; // length, then at most ten fields
constexpr int N=1058, D=1<<20;
constexpr int pitch=11;
using I=int32_t;
struct Coef {int mask;int value;};
static_assert(sizeof(Coef)==8);
bool accept(int c,int m,int t) {
    if(t<8){
        int i=t/2;
        if(c>=D&&(t&1)&&i>0)i=i%3+1;
        return ((m>>i)&1)==(t&1);
    }
    t-=8;
    int x=m>>(t/4%4), y=m>>(t%4);
    return 1&(c>>(4*(t/16)+2*(x&1)+(y&1)));
}
void evaluate(int n,Word words,const I* codes,uint8_t* out) {
    // One 16-bit survivor set per possible true installation.
    uint16_t table[88][N];
    for(int i=0;i<88;i++)for(int j=0;j<N;j++){
        uint16_t m=0;
        for(int a=0;a<16;a++)m|=int(accept(codes[j],a,i))<<a;
        table[i][j]=m;
    }
    for(int t=0;t<n;t++,words+=pitch,out+=N){
        uint16_t bits[N];
        fill_n(bits,N,uint16_t(-1));
        for(int k=1;k<=words[0];k++){
            auto p=table[words[k]];
            for(int j=0;j<N;j++)bits[j]&=p[j];
        }
        for(int j=0;j<N;j++)out[j]=bits[j]!=0;
    }
}
// For each clamp-compatible assignment collect all local bits the candidate
// must enable. Keep distinct minimal conjunctions of these requirements.
int requirements(Word w,int shift,int* need) {
    int n=0;
    for(int a=0;a<16;a++){
        int key=0;
        for(int t=1;t<=w[0];t++){
            int j=w[t];
            if(j<8){
                if(!accept(shift*D,a,j)){key=-1;break;}
            }else{
                j-=8;
                int x=(a>>(j/4%4))&1, y=(a>>(j%4))&1;
                key|=1<<(4*(j/16)+2*x+y);
            }
        }
        if(key<0)continue;
        bool seen=false;
        for(int j=0;j<n;j++)if((need[j]&key)==need[j]){seen=true;break;}
        if(!seen) {
            for(int j=n-1;j>=0;j--)if((need[j]&key)==key)need[j]=need[--n];
            need[n++]=key;
        }
    }
    return n;
}
struct Polynomial {
    vector<int> index;
    vector<Coef> in,out;
    Polynomial():index(D,-1),in(1<<16),out(1<<16){}
    int expand(const int *p,int n) {
        if(n==0)return 0;
        if(p[0]==0){in[0]={0,1};return 1;}
        // Multiply -1 by product of (1 - indicator(requirement)).
        int count=1;
        in[0]={0,-1};
        for(int k=0;k<n;k++){
            int m=0;
            for(int i=0;i<count;i++){
                auto t=in[i];
                int q=t.mask|p[k];
                if(q==t.mask||!t.value)continue; // self-cancellation
                out[m++]=t; // does not cover p[k], all such masks distinct
                int& j=index[q];
                if(j<0){j=m;out[m++]={q,-t.value};}
                else out[j].value-=t.value;
            }
            for(int j=0;j<m;j++)index[out[j].mask]=-1;
            count=m;
            in.swap(out);
        }
        // Add 1, removing the constant -1.
        int keep=0;
        for(int j=0;j<count;j++)if(in[j].mask&&in[j].value)in[keep++]=in[j];
        return keep;
    }
};
// In-place subset sum on 20 binary sites, acting on either real values or
// 32 simultaneous logical units encoded by the purchase bits.
template<class T> void zeta(T* v){
    for(int b=1;b<D;b*=2)for(int j=0;j<D;j+=2*b)
        for(int i=j;i<j+b;i++){
            if constexpr (std::is_same_v<T,uint32_t>)v[i+b]|=v[i];
            else v[i+b]+=v[i];
        }
}
}
extern "C" void joint_truth(int n,Word w,const I* ids,uint8_t* out){
    evaluate(n,w,ids,out);
}
extern "C" int joint_expand(int n,Word words,int space,uint32_t* terms,I* offsets,double* freq,
                             int64_t* stats){
    Polynomial a;
    int used=0;
    for(int s=0;s<2;s++,freq+=D){
        fill_n(freq,D,0.);
        for(int j=0;j<n;j++){
            Word w=words+pitch*j;
            // Reuse the same polynomial if no clamp can move.
            bool moves=false;
            for(int i=1;i<=w[0];i++)if(w[i]==3||w[i]==5||w[i]==7)moves=true;
            int start=0,t=0;
            if(s&&!moves){
                start=offsets[2*j]; t=offsets[2*j+1];
            }else{
                int need[16];
                int m=requirements(w,s,need);
                t=a.expand(need,m);
                if(t+used>space)return -1;
                start=used;
                for(int i=0;i<t;i++){
                    Coef x=a.in[i];
                    if(x.value< -2048||x.value>2047)return -3;
                    terms[used++]=x.mask|(uint32_t(x.value+2048)<<20);
                }
                stats[0]+=m;
                stats[1]=max(stats[1],int64_t(t));
                stats[2]++;
            }
            for(int i=start;i<start+t;i++){
                uint32_t x=terms[i];
                freq[x&(D-1)]+=int(x>>20)-2048;
            }
            offsets[2*(s*n+j)]=start;
            offsets[2*(s*n+j)+1]=t;
            stats[3]+=t;
        }
        zeta(freq);
        for(int j=0;j<D;j++)if(freq[j]<0||freq[j]>n)return -2;
    }

    return used;
}
// One global minimizer over all cleaned predictions after fitting the same head.
extern "C" int joint_score(int n,Word paid,uint32_t Y,int goals,
                const uint32_t* terms,const I* offsets,const double* freq,const double* pred,
                const double* head,double* scores,uint32_t* traces,double* avg){
    double mean=0;
    for(int i=0;i<goals;i++)mean+=pred[i];
    *avg=mean/=goals;
    vector<double> weighted(D);
    int best=0;
    for(int s=0;s<2;s++){
        auto obs=traces+s*D;
        fill_n(obs,D,0u);
        for(int i=0;i<n;i++){
            int p[16];
            int len=requirements(paid+i*pitch,s,p);
            for(int k=0;k<len;k++)obs[p[k]]|=1u<<i;
        }
        zeta(obs);
        fill(weighted.begin(),weighted.end(),0.);
        for(int i=0;i<goals;i++){
            double target=pred[i];
            int j=2*(goals*s+i),a=offsets[j],stop=a+offsets[j+1];
            for(;a<stop;a++){
                uint32_t x=terms[a];
                weighted[x&(D-1)]+=target*(int(x>>20)-2048);
            }
        }
        zeta(weighted.data());
        for(int i=0;i<D;i++){
            uint32_t m=obs[i];
            int count=__builtin_popcount(m),hits=__builtin_popcount(m&Y);
            const double* r=head+2*(count*(n+1)+hits);
            double p=r[0],q=r[1],fraction=freq[s*D+i]/goals;
            double loss=p*p-2*mean*p+(q-p)*((q+p)*fraction-2*weighted[i]/goals);
            if(!isfinite(loss))return -1;
            int j=s*D+i;
            scores[j]=loss;
            if(loss<scores[best]-1.e-12)best=j;
        }
    }
    return best;
}
extern "C" void joint_goal_mean(int n,const uint8_t* clean,const double* weights,
                                  double base,double* out) {
    constexpr int row=(N+7)/8;
    double table[row][256];
    for(int i=0;i<row;i++){
        table[i][0]=0;
        for(int j=1;j<256;j++){
            int b=i*8+__builtin_ctz(j);
            table[i][j]=table[i][j&(j-1)]+(b<N?weights[b]:0.);
        }
    }
    for(int t=0;t<n;t++,clean+=row){
        double v=base;
        for(int i=0;i<row;i++)v+=table[i][clean[i]];
        out[t]=v;
    }
}
// Columns of the synthetic design table are bit vectors. The uncentered
// Gram entries are pairwise population counts from their intersections.
extern "C" void joint_kernel(int width,const uint64_t* x,double* out){
    for(int i=0;i<N;i++)for(int j=0;j<=i;j++){
        int sum=0;
        const auto a=x+width*i,b=x+width*j;
        for(int k=0;k<width;k++)sum+=__builtin_popcountll(a[k]&b[k]);
        out[i*N+j]=out[j*N+i]=sum;
    }
}
