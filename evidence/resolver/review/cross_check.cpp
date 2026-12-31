// Ordered route positions, grouped by rows of mismatches. Distinct route
// positions may still hold the same eligibility predicate.
#include <cstdint>
using Count = unsigned __int128;
struct Pattern { uint32_t x; int n,err; };
extern "C" int route_pair(int n,int r,int k,const uint32_t* errors,double* answer) {
    if(n<1 || n>32 || k<1 || k>120 || r<1) return 1;
    Count power[33]={1};
    for(int i=1;i<=n;i++) power[i]=3*power[i-1];
    for(int clause=0;clause<r;clause++,errors+=k,answer+=k*k){
        Pattern g[120]={};
        int inv[120]={};
        int size=0;
        for(int i=0;i<k;i++){
            if(n<32 && errors[i]>>n) return 2;
            int u=0;
            while(u<size && g[u].x!=errors[i]) u++;
            if(u==size){
                g[u].x=errors[i];
                g[u].err=__builtin_popcount(errors[i]);
                size++;
            }
            g[u].n++;
            inv[i]=u;
        }
        Count pair[120][120];
        Count first[120]={};
        for(int i=0;i<size;i++) for(int j=0;j<=i;j++){
            Count sum=0;
            uint32_t absent=g[i].x & g[j].x;
            uint32_t either=g[i].x | g[j].x;
            int miss=g[i].err+g[j].err;
            for(int c=0;c<size;c++){
                if(g[c].x&absent) continue;
                int any=__builtin_popcount(either|g[c].x);
                int singleton=2*any-g[c].err-miss;
                if(singleton<0 || singleton>any) return 3;
                sum+=g[c].n*(power[n-any]<<singleton);
            }
            pair[i][j]=pair[j][i]=sum;
            first[i]+=sum*g[j].n;
            if(i!=j) first[j]+=sum*g[i].n;
        }
        for(int a=0;a<k;a++) for(int b=0;b<k;b++){
            int i=inv[a],j=inv[b];
            Count v=2*pair[i][j]+(a==b?first[i]:0);
            answer[a*k+b]=double(v)/double(power[n]*k*k*k*3);
        }
    }
    return 0;
}
