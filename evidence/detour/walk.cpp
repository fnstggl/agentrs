// Execute nine conditional references on two pages. Terminal votes only.
#include <cstdint>
namespace {
inline void page(const uint8_t*p,int &r,int &s,const int*a,const int*b,int back){
    int u=r,v=s;
    for(int i=0;i<9;i++){
        int x=p[a[i]+r],y=p[a[i]+s];
        if(x==(back?u:r))x=p[b[i]+r];
        if(y==(back?v:s))y=p[b[i]+s];
        u=r;v=s;r=x;s=y;
    }
}
}
extern "C" void match(int n,int count,const uint8_t*x,const uint8_t*y,
                      const uint8_t*w,int*out){
    for(int i=0;i<count;i++,w+=10,out+=4){
        int a[9],b[9];
        for(int j=0;j<9;j++){
            int q=w[j+1]/5,k=w[j+1]%5;
            a[j]=1+4*q;b[j]=1+4*(k+(k>=q));
        }
        for(int j=0;j<n;j++){
            const auto *p=x+50*j;
            int r=p[0],s=(r+1)&3;
            page(p,r,s,a,b,w[0]);
            page(p+25,r,s,a,b,w[0]);
            out[(4+y[2*j]-r)&3]++;
            out[(4+y[2*j+1]-s)&3]++;
        }
    }
}
