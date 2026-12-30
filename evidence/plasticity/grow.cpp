// Recurrent circuit proposal and execution. No examiner link.
#include <array>
#include <vector>
#include <algorithm>
#include <random>
#include <cstdint>
#include <cmath>
using namespace std;
constexpr int N=8,K=5,L=13,W=24,S=12;
using Gene=array<int,W>;
using Weights=array<double,5>;
struct Rng {
    mt19937 r;
    Rng(unsigned s):r(s){}
    int pick(int n){return r()%n;}
    double unit(){return r()/4294967296.;}
};
struct Fit {
    Gene g{};
    int used=0,mem=0,sign=1,mask=0,loss=0,wrong=0;
    // No partial graph sees an examiner output beyond the purchased tape.
    void trace(){
        mask=1<<(N-1);
        mem=0;
        int last;
        do {
            last=mask;
            for(int i=N-1;i>=0;i--) if((mask>>i)&1) {
                for(int e:{1,2}) {
                    int x=g[3*i+e];
                    if(x>=L) {mem|=1<<(x-L); x-=L;}
                    if(x>=K) mask|=1<<(x-K);
                }
            }
        }while(mask!=last);
        used=__builtin_popcount(mask);
    }
    inline int tick(int *a,int u) const {
        a[0]=u;
        for(int i=0;i<N;i++){
            int x=a[g[i*3+1]],y=a[g[i*3+2]];
            switch(g[i*3]){
            case 0:a[K+i]=min(x,y);break;
            case 1:a[K+i]=max(x,y);break;
            case 2:a[K+i]=min(8,x+y);break;
            case 3:a[K+i]=max(0,x-y);break;
            default:a[K+i]=(x+y)/2;
            }
        }
        copy_n(a,L,a+L);
        return a[L-1];
    }
    void grade(const int *data,int n,int steps){
        int w[2]{},d[2]{};
        for(int i=0;i<n;i++){
            int a[2*L]={0,0,1,4,8};
            for(int j=0;j<steps;j++){
                int z=tick(a,*data++),t=*data++;
                w[0]+=(z!=t); w[1]+=(8-z!=t);
                d[0]+=abs(z-t); d[1]+=abs(8-z-t);
            }
        }
        int k=(d[1]+2*w[1]<d[0]+2*w[0]);
        wrong=w[k];loss=2*wrong+d[k];sign=1-2*k;
    }
    bool operator<(const Fit& t) const {
        if(loss!=t.loss)return loss<t.loss;
        if(used!=t.used)return used<t.used;
        return __builtin_popcount(mem)<__builtin_popcount(t.mem);
    }
};
int wire(Rng &r,int i){
    if(!r.pick(5))return 0;
    if(!r.pick(4))return L+(r.pick(3)?K+r.pick(N):0);
    return r.pick(K+i);
}
Gene random_g(Rng &r){
    Gene g;
    for(int i=0;i<N;i++){
        g[i*3]=r.pick(5);
        for(int e:{1,2})g[i*3+e]=wire(r,i);
    }
    return g;
}
Gene edit(const Fit& parent,int mode,Rng &r,const Fit &second){
    Gene g=parent.g;
    int i;
    do{i=r.pick(N);}while(!(parent.mask>>i&1));
    int pos=3*i+1+r.pick(2);
    if(mode==0)g[3*i]=(g[3*i]+1+r.pick(4))%5;
    if(mode==1)g[pos]=wire(r,i);
    if(mode==2)g[pos]=L+(r.pick(4)?K+r.pick(N):0);
    if(mode==3){
        // Insert an expression with one inherited wire. Keep acyclic current edges.
        int from=g[pos];
        int lo=from>=K&&from<L?from-K+1:0;
        if(lo<i){
            int j=lo+r.pick(i-lo);
            g[3*j]=r.pick(5);g[3*j+1]=from;g[3*j+2]=wire(r,j);
            g[pos]=K+j;
        }else{
            g[3*i]=r.pick(5);g[pos]=wire(r,i);
        }
    }
    if(mode==4){
        int j=r.pick(N);
        for(int e=0;e<3;e++)g[3*j+e]=second.g[3*j+e];
        g[pos]=j<i?K+j:L+K+j;
    }
    return g;
}
struct Beam {
    vector<Fit> b;
    bool add(Fit f) {
        for(auto &p:b)if(p.g==f.g)return false;
        b.insert(upper_bound(b.begin(),b.end(),f),f);
        if(b.size()>S)b.pop_back();
        return true;
    }
};
extern "C" void forecasts(int *g,int *x,int n,int steps,int *out){
    Fit f;copy_n(g,W,f.g.begin());
    for(int i=0;i<n;i++){
        int a[2*L]={0,0,1,4,8};
        for(int j=0;j<steps;j++)*out++=f.tick(a,*x++);
    }
}
// costs: all proposals including duplicates and all carried graphs are regraded
extern "C" int step(int *input,int keep,int *data,int n,int steps,int trials,unsigned seed,
                     double *w,int *out,int *meta,int *stats){
    Beam beam;
    Rng r(seed);
    for(int it=0;it<trials;it++){
        Fit f;
        int kind=5;
        if(it<keep)copy_n(input+W*it,W,f.g.begin());
        else if(it==0){
            f.g=random_g(r);f.g[W-3]=2;f.g[W-2]=0;f.g[W-1]=1;
        }else if(it<S||r.pick(20)==0)f.g=random_g(r);
        else{
            int count=beam.b.size();
            auto &p=beam.b[min(r.pick(count),r.pick(count))];
            int row=2*(p.mem!=0)+(p.used>3);
            double u=r.unit();kind=0;
            while(kind<4&&u>w[5*row+kind]){u-=w[5*row+kind];kind++;}
            f.g=edit(p,kind,r,beam.b[r.pick(count)]);
        }
        f.trace();f.grade(data,n,steps);
        stats[kind]++;
        if(!beam.b.empty()&&f.loss<beam.b[0].loss)stats[6+kind]++;
        if(!beam.add(f))stats[12]++;
    }
    int i=0;
    for(auto &p:beam.b){
        copy(p.g.begin(),p.g.end(),out+i*W);
        int info[]={p.loss,p.wrong,p.used,p.mem,p.sign};
        copy_n(info,5,meta+i*5);i++;
    }
    return i;
}
