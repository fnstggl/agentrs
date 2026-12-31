// Counterfactual propagation through any subset of up to six item slots.
#include <cstdint>
#include <numeric>
#include <array>
#include <cmath>
#include <algorithm>
#include <random>
namespace {
using Mask=std::uint64_t;
constexpr Mask COL=0x010101010101ULL;
struct Link{
    int a,b;
    Mask one,bit,head,end;
    Link()=default;
    Link(int q,int n){
        a=q/(n-1);
        b=q%(n-1);
        b+=b>=a;
        one=Mask(1)<<a;
        bit=Mask(1)<<b;
        head=Mask(1)<<(8*a);
        end=Mask(1)<<(8*b+a);
    }
};
using Codes=std::array<Link,30>;
template<bool gated>
int run(const int *x,const int *y,int n,int width,int h,int mode,
        const Codes &links,int selection,unsigned char *out){
    int errors=0;
    for(int i=0;i<n;++i){
        Mask p=0;
        for(int j=0;j<width;j++){
            const Link &v=links[*x++];
            int bad=int((p&v.end)!=0);
            if(gated)*out++=bad;
            else errors+=bad^*y++^h;
            if(bad){
                if(mode==2)continue;
                p&=~(COL<<v.a);
            }
            Mask right=v.bit;
            Mask rows=v.head;
            if(!gated||(selection&v.bit))right|=(p>>(8*v.b))&63;
            if(!gated||(selection&v.one))rows|=(p>>v.a)&COL;
            p|=rows*right;
        }
    }
    return errors;
}
}
extern "C" void subsets(int n,int width,const int *x,int dim,const int *map,int mode,
                         unsigned char *out){
    Codes code;
    for(int j=0;j<dim*(dim-1);j++)code[j]=Link(map[j],dim);
    for(int mask=0;mask<(1<<dim);++mask){
        run<true>(x,nullptr,n,width,0,mode,code,mask,out);
        out+=n*width;
    }
}
extern "C" void propose5(int n,int width,const int *x,const int *y,int seed,int *out){
    std::mt19937 gen(seed);
    int pos=std::accumulate(y,y+2*width,0)>width;
    int best=n*width+1;
    for(int m=2;m<=3;m++)for(int t=0;t<2;t++){
        int p[20];
        Codes code;
        std::iota(p,p+20,0);
        for(int j=19;j>0;--j)std::swap(p[j],p[gen()%(j+1)]);
        for(int j=0;j<20;j++)code[j]=Link(p[j],5);
        int last=best+n*width;
        for(int k=0;k<512;k++){
            int a=gen()%20,b=(a+1+gen()%19)%20;
            std::swap(p[a],p[b]);
            std::swap(code[a],code[b]);
            int val=run<false>(x,y,n,width,pos,m,code,0,nullptr);
            if(val<best){
                out[0]=m;
                std::copy(p,p+20,out+1);
                best=out[21]=val;
            }
            if(val<=last||(gen()+.5)/4294967296.<std::exp((last-val)/(2.8*std::exp(-.007*k)))){
                last=val;
            }else{
                std::swap(p[a],p[b]);
                std::swap(code[a],code[b]);
            }
        }
    }
}
