// Single-threaded finite structural proposals. Internal scoring only.
// All exported sums are subsequently recomputed by D01 in a fresh fit.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>
using std::array;
namespace {
struct Rand {
    uint64_t z;
    uint32_t next(){
        z ^= z<<13; z ^= z>>7; z ^= z<<17; return z>>32;
    }
    int operator()(int n){return int((uint64_t(next())*n)>>32);}
    double unit(){return (next()+.5)/4294967296.;}
    int other(int n,int a){return (a+1+(*this)(n-1))%n;}
};
using Model=array<int,86>; // mode, rows of routes then speeds, older taps
using Row=array<int,5>;
Model sample(int m,Rand& u){
    Model a{};
    a[0]=m;
    for(int i=0;i<8;i++){
        int* p=a.data()+1+10*i;
        std::iota(p,p+5,0);
        for(int j=4;j>0;j--) std::swap(p[j],p[u(j+1)]);
        for(int j=5;j<10;j++) p[j]=1+u(3);
    }
    for(int j=0;j<5;j++) a[81+j]=u.other(5,j);
    return a;
}
template<int m>
inline int tick(const Model& s,int cmd,Row& last,Row& delay){
    const int* r=&s[1+10*(m==1?0:cmd>>10)];
    Row v{};
    int sum=0;
    for(int j=0;j<5;j++){
        int b=(cmd>>(5+(m==0?j:r[j])))&1;
        int h=m==3?(last[j]+delay[s[81+j]]+1)/2:last[j];
        int rate=r[5+j];
        v[j]=m<2?8*b:((4-rate)*h+2)/4+2*rate*b;
        sum+=v[j]*((cmd>>j)&1);
    }
    if(m==3) delay=last;
    if(m>=2) last=v;
    return sum;
}
struct Stats {
    int z=0,zz=0;
    double zy=0;
    Stats& operator+=(Stats b){z+=b.z; zz+=b.zz; zy+=b.zy; return *this;}
    Stats operator-(Stats b)const{return {z-b.z,zz-b.zz,zy-b.zy};}
};
struct Tape {
    int n;
    const int* x;
    const double* y;
    double sy=0,yy=0;
    array<unsigned,9> touched{};
    Tape(int count,const int* a,const double* b):n(count),x(a),y(b){
        for(int i=0;i<n*6;i++){
            sy+=y[i]; yy+=y[i]*y[i];
            touched[x[i]>>10]|=1u<<(i/6);
            touched[8]|=1u<<(i/6);
        }
    }
    // Projected likelihood uses the known gain range and a soft bias penalty.
    // Final deployment does not apply either constraint.
    double loss(const Stats& h)const{
        double count=6*n+.35;
        double xy=h.zy-sy*h.z/count;
        double xx=h.zz-double(h.z)*h.z/count;
        double a=std::clamp(xy/std::max(1e-10,xx),.85,1.15);
        double b=std::clamp(xy/std::max(1e-10,xx),-1.15,-.85);
        return yy-sy*sy/count+std::min(a*(a*xx-2*xy),b*(b*xx-2*xy));
    }
    template<int m>
    Stats order(const Model& a,int i)const{
        Row u{},v{};
        Stats h;
        for(int j=i*6;j<i*6+6;j++){
            int z=tick<m>(a,x[j],u,v);
            h.z+=z; h.zz+=z*z; h.zy+=z*y[j];
        }
        return h;
    }
};
struct Winner {
    Model a{};
    double score=1e100;
    int index=-1;
    void observe(const Model& z,double c,int i){
        if(c<score){a=z; score=c; index=i;}
    }
    void save(int* out,double* log,int visited,int accepts,int work)const{
        std::copy(a.begin(),a.end(),out);
        log[0]=score; log[1]=index; log[2]=visited; log[3]=accepts; log[4]=work;
    }
};
template<int m>
Winner generate(const Tape& t,Rand& u,int steps,int style,int trial,const Winner* friend_,
                int* out,double* log){
    Winner best;
    Model a=sample(m,u);
    if(friend_ && style==1 && trial%4) a=friend_->a;
    Stats total;
    array<Stats,32> old{},newer{};
    int accepted=0,work=t.n;
    for(int i=0;i<t.n;i++) total+=(old[i]=t.order<m>(a,i));
    double c=t.loss(total);
    best.observe(a,c,0);
    for(int i=1;i<=steps;i++){
        Model b=a;
        int p=u(8);
        if(style==2){
            b=sample(m,u);
            p=8;
        }else{
            int j=u(5),k=u.other(5,j),op=u(100);
            int* r=&b[1+10*p];
            if(m==3 && op<12){
                int& d=b[81+j];
                do {d=u.other(5,j);} while(d==a[81+j]);
                p=8;
            }else if(op<50){
                r[5+j]=1+u.other(3,r[5+j]-1);
            }else if(op<93){
                std::swap(r[j],r[k]);
                if(op>=73 && op<82) std::swap(r[5+j],r[5+k]);
                if(op>=82){
                    r[5+j]=1+u(3);
                    r[5+k]=1+u(3);
                }
            }else{
                Model donor=sample(m,u);
                std::copy_n(donor.begin()+1+10*p,10,r);
            }
        }
        Stats cur=total;
        unsigned mask=t.touched[p];
        work+=__builtin_popcount(mask);
        for(unsigned left=mask;left;left&=left-1){
            int j=__builtin_ctz(left);
            newer[j]=t.order<m>(b,j);
            cur+=newer[j]-old[j];
        }
        double score=t.loss(cur);
        best.observe(b,score,i);
        if(style==2) continue;
        double f=double(i)/steps;
        if(style==1) f=std::fmod(f*3,1.);
        double temp=(style==1?5.:11.)*(t.n/16.)*std::exp(-4.5*f)+.05;
        if(score<=c || u.unit()<std::exp((c-score)/temp)){
            accepted++;
            c=score; total=cur; a=b;
            for(unsigned left=mask;left;left&=left-1){
                int j=__builtin_ctz(left);
                old[j]=newer[j];
            }
        }
    }
    best.save(out,log,steps+1,accepted,work);
    return best;
}
}
extern "C" int pool(int n,const int* x,const double* y,int seed,int chains,int steps,int style,
                    int* out,double* log){
    Tape t(n,x,y);
    Rand u{0xd2cd59a021fb37e9ull+unsigned(seed)};
    Model a{};
    a[0]=1;
    std::iota(&a[1],&a[6],0);
    Winner routing;
    int rows=0;
    do{
        Stats h;
        for(int i=0;i<n;i++) h+=t.order<1>(a,i);
        routing.observe(a,t.loss(h),rows++);
    }while(std::next_permutation(&a[1],&a[6]));
    routing.save(out,log,120,0,120*n);
    if(routing.score<1.75*n*6) return 1;
    int count=1;
    for(int m:{2,3}){
        Winner champ;
        for(int i=0;i<chains;i++){
            int* d=out+count*86;
            double* z=log+count*5;
            Winner w=m==2?generate<2>(t,u,steps,style,i,&champ,d,z):
                          generate<3>(t,u,steps,style,i,&champ,d,z);
            if(w.score<champ.score) champ=w;
            count++;
        }
    }
    return count;
}
extern "C" void simulate(int num,int n,int length,const int* models,const int* x,int* out){
    for(int i=0;i<num;i++){
        Model a{};
        std::copy_n(models+86*i,86,a.begin());
        for(int j=0;j<n;j++){
            Row u{},v{};
            for(int l=0;l<length;l++){
                int cmd=x[j*length+l];
                *out++=a[0]==3?tick<3>(a,cmd,u,v):a[0]==2?tick<2>(a,cmd,u,v):
                       a[0]==1?tick<1>(a,cmd,u,v):tick<0>(a,cmd,u,v);
            }
        }
    }
}
