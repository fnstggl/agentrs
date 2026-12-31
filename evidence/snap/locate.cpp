// Geometry with profiled binary colors. All searches see only a paid prefix.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <utility>
using namespace std;
namespace {
using Handle=array<int,8>;
using RNG=mt19937_64;
struct Dist {
    int d[256][256];
    Dist(){
        for(int q=0;q<256;q++)for(int p=0;p<256;p++){
            int x=q%16-p%16,y=q/16-p/16;
            d[q][p]=x*x+y*y;
        }
    }
};
const Dist grid;
struct Model {
    int b=0,credit=0,loss=0;
    Handle p{},c{};
    void write(int*z)const{
        z[0]=b; z[1]=credit;
        copy_n(p.begin(),8,z+2);copy_n(c.begin(),8,z+10);
    }
    void load(const int*z){
        b=z[0];credit=z[1];
        copy_n(z+2,8,p.begin());copy_n(z+10,8,c.begin());
    }
    int win(int q,int prev)const{
        auto d=grid.d[q];
        int best=d[0]*8,idx=0;
        for(int j=1;j<8;j++)best=min(best,d[p[j]]*8+j);
        idx=best%8;
        return (d[p[prev]]-credit)*8+prev<best ? prev:idx;
    }
};
struct Session {
    int n;
    const int *x,*y;
    int ones=0;
    RNG rng;
    uint64_t*bill;
    Session(int n,const int*x,const int*y,int seed,uint64_t*v):n(n),x(x),y(y),rng(seed),bill(v){
        for(int j=0;j<n;j++)ones+=y[j];
    }
    int pick(int k){return rng()%k;}
    double uniform(){return ((rng()>>11)+.5)*0x1p-53;}
    bool valid(const Model&m,int j,int pos,int stop){
        bill[0]++;
        if(grid.d[pos][0]<16)return false;
        for(int k=1;k<stop;k++)if(k!=j&&grid.d[pos][m.p[k]]<9)return false;
        return true;
    }
    Model draw(int cred){
        Model m;
        m.credit=cred;
        for(int j=1;j<8;j++){
            int a;
            do a=pick(256);while(!valid(m,j,a,j));
            m.p[j]=a;
        }
        sort(m.p.begin()+1,m.p.end());
        return m;
    }
    Model divider(){
        int hist[16]={};
        for(int j=0;j<n;j++)hist[x[j]%16]+=1-2*y[j];
        int score=ones;
        Model best;
        best.loss=n+1;
        for(int i=15;i>0;i--){
            score+=hist[i];
            int v=min(score,n-score);
            if(v<best.loss||(v==best.loss&&abs(i-8)<abs(best.b-8))){
                best.b=i;best.loss=v;
            }
        }
        bill[1]+=15;
        return best;
    }
    void fit(Model&m,bool free){
        bill[2]++;
        int last=0;
        int diff[8]={};
        for(int j=0;j<n;j++){
            last=m.win(x[j],j%4?last:0);
            diff[last]+=1-2*y[j];
        }
        int high=0,low=0;
        m.c.fill(0);
        if(free){
            for(int i=1;i<8;i++){
                high+=max(0,diff[i]);
                low+=min(0,diff[i]);
            }
            bool rev=ones+low>n-ones-high;
            for(int i=1;i<8;i++)m.c[i]=rev?diff[i]>0:diff[i]<0;
        }else{
            int ix[7];
            for(int i=1;i<=7;i++){
                int k=i-1;
                while(k&&diff[ix[k-1]]>diff[i]){
                    ix[k]=ix[k-1];k--;
                }
                ix[k]=i;
            }
            for(int j=0;j<4;j++){
                low+=diff[ix[j]];high+=diff[ix[6-j]];
            }
            bool rev=ones+low>n-ones-high;
            for(int j=0;j<4;j++)m.c[ix[rev?6-j:j]]=1;
        }
        m.loss=min(ones+low,n-ones-high);
    }
    void mutate(Model&m,bool free){
        if(free&&pick(8)==0){
            m.credit=pick(17);
            return;
        }
        int moves=pick(8)?1:2;
        for(int h=0;h<moves;h++){
            int j=1+pick(7),a=m.p[j],q=a;
            int radius=1+pick(3);
            for(int z=0;;z++){
                if(z>10||pick(4)==0)q=pick(256);
                else{
                    int u=clamp(a%16+pick(1+2*radius)-radius,0,15);
                    int v=clamp(a/16+pick(1+2*radius)-radius,0,15);
                    q=u+16*v;
                }
                if(q!=a&&valid(m,j,q,8))break;
            }
            m.p[j]=q;
        }
        sort(m.p.begin()+1,m.p.end());
    }
    void search(int chains,int count,int style,bool force,int*out,int*loss){
        Model first=divider();
        first.write(out);
        loss[0]=first.loss;
        // Three standard deviations above the expected number of flips.
        if(!force && first.loss<=int(.05*n+3*sqrt(n*.05*.95))){bill[3]=1;return;}
        bool free=style==1;
        Model leader[2];
        int total=1;
        for(int j=0;j<chains*2;j++){
            int side=j%2,credit=16*side;
            Model m=draw(credit);
            if(free && j>=4 && pick(3)==0)m=leader[side];
            fit(m,free);
            Model best=m;
            double temp=free?3.1:2.2;
            double decay=pow(.155/temp,1./count);
            for(int it=1;it<count;it++){
                Model trial;
                if(style==2)trial=draw(credit);
                else{
                    trial=m;
                    mutate(trial,free);
                }
                fit(trial,free);
                // A fixed stream of positions cannot branch on a fitted loss.
                bool replace_tie=style!=2 && trial.loss==best.loss && pick(8)==0;
                if(trial.loss<best.loss || replace_tie)best=trial;
                if(style!=2 && (trial.loss<=m.loss ||
                               uniform()<exp((m.loss-trial.loss)/temp))){
                    m=trial;
                    bill[4]++;
                }
                temp*=decay;
            }
            if(j<2||best.loss<leader[side].loss)leader[side]=best;
            best.write(out+total*18);loss[total++]=best.loss;
        }
    }
};
}
extern "C" void locate(int n,int chains,int count,int style,int seed,int force,
                       int*x,int*y,int*out,int*loss,uint64_t*bill){
    Session s(n,x,y,seed,bill);
    s.search(chains,count,style,force,out,loss);
}
extern "C" void render(int m,int n,int width,int*models,int*x,uint8_t*out){
    for(int i=0;i<m;i++){
        Model a;
        a.load(models+i*18);
        int last=0;
        for(int j=0;j<n;j++){
            if(a.b)out[i*n+j]=x[j]%16>=a.b;
            else{
                last=a.win(x[j],j%width?last:0);
                out[i*n+j]=a.c[last];
            }
        }
    }
}
