// Independent posterior draws per hypothetical history. Reuse the editor semantics.
#include "pooled.cpp"
extern "C" int minority(int k,int n,int m,const U* rules,const U* ids,const U* words,U* ones){
    if((k!=2&&k!=3)||n!=16384||m!=256)return -1;
    for(int j=0;j<n;++j){
        U a=0;
        for(int i=0;i<m;++i){
            U r=ids[j*m+i];
            if(r>=N)return -1;
            a+=k==2?display<2>(rules+4*r,words+13*j):display<3>(rules+4*r,words+13*j);
        }
        ones[j]=a;
    }
    return 0;
}
