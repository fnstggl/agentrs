// Oracle losses. Truth enters only through an explicit complement grant.
// Densities for individual rows differ from a fair bit by factors .2 to 1.8.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <vector>
using namespace std;
using Law=array<double,17>;
constexpr int gains[]={-2,-1,1,2};
struct Row {
    int8_t c[14]={};
    int y=0;
    int phase=0;
    int bits=0;
};
void unpack(const uint8_t *data,Row *r,int n,bool undo,const int8_t *ref){
    int q[]={0,0,0};
    for(int i=0;i<n;i++){
        int tok=data[i]&31;
        int d=2*(tok&1)-1;
        Row& a=r[i];
        a.y=(data[i]&32)?1:-1;
        for(int j=0;j<3;j++){
            int k=abs(q[j]);
            if(k)a.c[k]+=d*(q[j]<0?-1:1)*(j?1:2);
        }
        for(int k=1;k<14;k++){
            if(k>=2&&a.c[k])a.bits|=1<<k;
            a.phase+=a.c[k]*ref[k];
        }
        if(a.y>0){q[2]=q[1];q[1]=q[0];q[0]=d*(tok/2);}
        else if(undo){q[0]=q[1];q[1]=q[2];q[2]=0;}
    }
}
struct Estimate {double loss,exact; int median;};
Estimate assess(const Law& dist){
    double sum=0,peak=0;
    for(double w:dist){sum+=w;peak=max(peak,w);}
    double run=0; int med=0;
    for(int j=0;j<17;j++){
        run+=dist[j];
        if(run>=sum*.5){med=j;break;}
    }
    double loss=0;
    for(int j=0;j<17;j++)loss+=dist[j]*abs(j-med);
    return {loss/(sum*16),peak/sum,med-8};
}
Law uniform(const Row *trial,const Row *fresh,int n,int t,const int8_t *ref){
    const auto& cur=fresh[t];
    int ids[3]={},size=0;
    for(int k=2;k<14;k++)if(cur.c[k])ids[size++]=k;
    int count=1<<(2*size);
    double w[64];fill_n(w,count,1.);
    int diff[3][64];
    for(int i=0;i<3;i++)for(int j=0;j<count;j++)
        diff[i][j]=i<size?gains[(j>>(2*i))&3]-ref[ids[i]]:0;
    for(int s=0;s<n+t;s++){
        const Row& e=s<n?trial[s]:fresh[s-n];
        if(!(cur.bits&e.bits))continue;
        int a=e.c[ids[0]],b=e.c[ids[1]],c=e.c[ids[2]];
        for(int j=0;j<count;j++) {
            int z=e.phase+a*diff[0][j]+b*diff[1][j]+c*diff[2][j];
            w[j]*=(10+e.y*z)*.1;
        }
    }
    Law out{};
    for(int j=0;j<count;j++) {
        int z=cur.phase;
        for(int i=0;i<size;i++)z+=cur.c[ids[i]]*diff[i][j];
        out[z+8]+=w[j];
    }
    return out;
}
using Margins=array<array<double,4>,14>;
Margins prior(const Row *paid,int n){
    Margins p;
    for(auto& m:p)m.fill(1);
    for(int s=0;s<n;s++){
        const auto& e=paid[s];
        if(!e.bits)continue;
        int k=__builtin_ctz(e.bits);
        for(int j=0;j<4;j++)p[k][j]*=.1*(10+e.y*e.c[k]*gains[j]);
    }
    for(auto& m:p){
        double z=m[0]+m[1]+m[2]+m[3];
        for(auto& w:m)w/=z;
    }
    return p;
}
struct Factor {
    int pos[14]={};
    int count=0;
    vector<double> mass={1.};
    void attach(int k,const Margins& p) {
        if(pos[k])return;
        int n=mass.size();
        pos[k]=n;
        mass.resize(4*n);
        for(int s=3;s>=0;s--)
            for(int j=0;j<n;j++)mass[j+n*s]=mass[j]*p[k][s];
        count++;
    }
    void forget(int k){
        int step=pos[k];
        if(!step)return;
        int n=mass.size()/4;
        for(int m=0;m<n;m+=step)for(int j=0;j<step;j++) {
            int at=4*m+j;
            mass[m+j]=mass[at]+mass[at+step]+mass[at+2*step]+mass[at+3*step];
        }
        mass.resize(n);
        pos[k]=0;
        for(auto& v:pos)if(v>step)v/=4;
        count--;
    }
};
Law repeated(const Row *e,int t,const Margins& p,int b1,bool online,int& peak) {
    // Contract only the past and the current predictor. No future outcomes.
    int last[14]={};
    int start=online?0:t;
    for(int i=start;i<=t;i++)for(int k=2;k<14;k++)if(e[i].c[k])last[k]=i;
    Factor f;
    Law out{};
    for(int i=start;i<=t;i++){
        const auto& a=e[i];
        if(i<t&&!a.bits)continue;
        int ids[3],n=0;
        for(int k=2;k<14;k++)if(a.c[k]){
            f.attach(k,p);
            ids[n++]=k;
        }
        peak=max(peak,f.count);
        for(int j=0;j<int(f.mass.size());j++){
            int z=a.c[1]*b1;
            for(int s=0;s<n;s++){
                int k=ids[s];
                z+=a.c[k]*gains[(j/f.pos[k])&3];
            }
            if(i==t)out[z+8]+=f.mass[j];
            else f.mass[j]*=.1*(10+a.y*z);
        }
        for(int s=0;s<n;s++)if(last[ids[s]]==i)f.forget(ids[s]);
    }
    return out;
}

extern "C" int run_queue(int undo,int block,const int8_t *ref,
                         const uint8_t *paid,const uint8_t *fresh,double *out) {
    if(undo<0 || undo>1 || block<0 || block>1 || ref[0]!=0 || abs(ref[1])!=2)return -1;
    for(int j=2;j<14;j++)if(abs(ref[j])<1||abs(ref[j])>2)return -2;
    for(int j=0;j<408;j++){
        int v=j<384?paid[j]:fresh[j-384];
        if(v>=60 || (v&31)>=28)return -3;
        if(block && j<384 && v%32/2!=paid[j-j%12]%32/2)return -4;
    }
    Row trial[384],g[24];
    for(int j=0;j<384;j+=12)unpack(paid+j,trial+j,12,undo,ref);
    unpack(fresh,g,24,undo,ref);
    int peak=0;
    for(int n:{192,384}){
        Margins p;
        if(block)p=prior(trial,n);
        for(int t=0;t<24;t++) {
            auto dist=block?repeated(g,t,p,ref[1],true,peak):uniform(trial,g,n,t,ref);
            double z=0;
            for(double w:dist)z+=w;
            if(!isfinite(z)||z<=0)return -5;
            auto r=assess(dist);
            *out++=r.loss;*out++=r.exact;
            double excess=0;
            if(block){
                auto static_r=assess(repeated(g,t,p,ref[1],false,peak));
                for(int i=0;i<17;i++)excess+=dist[i]*(abs(i-8-static_r.median)-abs(i-8-r.median));
                excess/=z*16;
            }
            *out++=excess;
            for(double w:dist)*out++=w/z;
        }
    }
    return peak;
}
