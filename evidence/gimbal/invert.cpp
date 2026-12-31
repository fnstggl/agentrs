// Paid likelihood and progressive reconstruction on the finite orientation group.
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
using std::array;
namespace {
using Model=array<int,37>;
struct Random {
    uint64_t state;
    int pick(int n){
        state^=state<<13; state^=state>>7; state^=state<<17;
        return int(((state>>32)*n)>>32);
    }
    double unit(){return (pick(1<<30)+.5)/(1<<30);}
};
struct Grid {
    const int* read;
    const int* mul;
    template<int m>
    int tick(const Model& a,int x,int& u,int& t)const{
        int k=x/9;
        if(k){
            int p=m==0?k:a[k];
            if(m<=1) u=p;
            else{
                u=mul[(a[12+k]^t)?24*p+u:24*u+p];
                if(m==3)t^=a[24+k];
            }
        }
        return read[9*u+x%9];
    }
};
struct Sum {
    int z=0,zz=0;
    double zy=0;
    void push(int v,double y){z+=v;zz+=v*v;zy+=v*y;}
    Sum& operator+=(Sum q){z+=q.z;zz+=q.zz;zy+=q.zy;return *this;}
    Sum operator-(Sum q)const{return {z-q.z,zz-q.zz,zy-q.zy};}
};
struct Tape {
    Grid g;
    int n;
    const int* x;
    const double* y;
    double yy=0,sy=0;
    int count=0;
    array<unsigned,13> affected{};
    Tape(Grid grid,int orders,const int* w,const double* h):g(grid),n(orders),x(w),y(h){}
    void horizon(int length){
        yy=sy=0;count=n*length;
        affected.fill(0);
        for(int i=0;i<n;i++)for(int j=0;j<length;j++){
            int k=8*i+j;
            yy+=y[k]*y[k];sy+=y[k];affected[x[k]/9]|=1u<<i;
        }
    }
    template<int m>
    Sum evaluate(const Model& a,int i,int length)const{
        Sum v;
        int u=0,t=0;
        for(int j=8*i;j<8*i+length;j++)v.push(g.tick<m>(a,x[j],u,t),y[j]);
        return v;
    }
    double loss(Sum v)const{
        // Integrated intercept is approximated by profiling with a ridge.
        double xx=v.zz-double(v.z)*v.z/(count+1);
        double xy=v.zy-sy*v.z/(count+1);
        double slope=std::clamp(std::abs(xy)/std::max(xx,1.e-10),.9,1.1);
        return yy-sy*sy/(count+1)+slope*(slope*xx-2*std::abs(xy));
    }
};
struct Best {
    double value=1e100;
    Model a{};
    int step=-1;
    void visit(const Model& b,double score,int i){
        if(score<value){value=score;a=b;step=i;}
    }
    void save(int* out,double* log,int tried,int changes,int work)const{
        std::copy(a.begin(),a.end(),out);
        log[0]=value;log[1]=step;log[2]=tried;log[3]=changes;log[4]=work;
    }
};
Best static_fit(Tape& t,Model& seed,int* out,double* log){
    // For the replacement rule each non-hold key has independent readings.
    // Iterate a constrained slope / intercept fit and the exact local choice.
    t.horizon(8);
    double bias=0;
    for(int j:{1,2,3,5,6}) bias+=t.y[j]/5.;
    double sign=t.y[0]+t.y[4]+t.y[7]>3*bias?1:-1;
    double gain=sign;
    Best best;
    Model a{};a[0]=1;
    int work=0;
    for(int iter=0;iter<4;iter++){
        double energy[13][24]{};
        for(int i=0;i<t.n;i++){
            int active=0;
            for(int j=8*i;j<8*i+8;j++){
                int key=t.x[j]/9;
                if(key)active=key;
                if(!active)continue;
                for(int r=0;r<24;r++){
                    double e=t.g.read[9*r+t.x[j]%9]*gain+bias-t.y[j];
                    energy[active][r]+=e*e;
                    work++;
                }
            }
        }
        for(int j=1;j<=12;j++)
            a[j]=std::min_element(energy[j],energy[j]+24)-energy[j];
        Sum v;
        for(int i=0;i<t.n;i++)v+=t.evaluate<1>(a,i,8);
        best.visit(a,t.loss(v),iter);
        double xx=v.zz-double(v.z)*v.z/(t.count+1);
        gain=sign*std::clamp(sign*(v.zy-t.sy*v.z/(t.count+1))/std::max(1.e-10,xx),.9,1.1);
        bias=(t.sy-gain*v.z)/(t.count+1);
    }
    seed=best.a;
    Model old{};
    Sum direct;
    for(int i=0;i<t.n;i++)direct+=t.evaluate<0>(old,i,8);
    double loss=t.loss(direct);
    if(loss<=best.value+1.e-8)best={loss,old,4};
    best.save(out,log,5,0,40*t.n+work);
    return best;
}
Model random_model(int m,Random& r){
    Model a{};a[0]=m;
    for(int j=1;j<=12;j++){
        a[j]=r.pick(24);a[j+12]=r.pick(2);
        if(m==3)a[j+24]=r.pick(2);
    }
    return a;
}
template<int m>
Best search(Tape t,Random& r,Model a,int iters,int scheme,int run,int* out,double* log){
    int visited=0,changes=0,work=0;
    Best best;
    bool staged=scheme==0 && run%3;
    for(int stage=staged?0:2;stage<3;stage++){
        int len=stage==0?3:stage==1?5:8;
        int count=staged?(stage==2?iters-2*(iters/4):iters/4):iters;
        t.horizon(len);
        array<Sum,32> cache{},probe{};
        Sum total;
        for(int j=0;j<t.n;j++) total+=(cache[j]=t.evaluate<m>(a,j,len));
        double score=t.loss(total);
        work+=len*t.n;
        if(stage==2) best.visit(a,score,visited);
        visited++;
        for(int i=0;i<count;i++){
            Model b=a;
            int k=r.pick(12)+1;
            unsigned want=t.affected[k];
            if(scheme==2){
                b=random_model(m,r);
                want=(t.n==32?~0u:(1u<<t.n)-1);
            }else{
                int kind=r.pick(100);
                if(kind<50 || kind>=85)b[k]=(b[k]+1+r.pick(23))%24;
                if((kind>=50 && kind<68) || (m==2 && kind>=68) || kind>=85)b[k+12]^=1;
                if(m==3 && kind>=68 && kind<95)b[k+24]^=1;
            }
            Sum alt=total;
            work+=len*__builtin_popcount(want);
            for(unsigned q=want;q;q&=q-1){
                int j=__builtin_ctz(q);
                probe[j]=t.evaluate<m>(b,j,len);
                alt+=probe[j]-cache[j];
            }
            double test=t.loss(alt);
            if(stage==2)best.visit(b,test,visited);
            visited++;
            if(scheme==2)continue;
            double temp=std::max(.5,t.n/16.)*(stage==2?2.6:1.4)*std::exp(-4.1*i/count)+.018;
            if(test<=score || r.unit()<std::exp((score-test)/temp)){
                for(unsigned q=want;q;q&=q-1){
                    int j=__builtin_ctz(q);
                    cache[j]=probe[j];
                }
                a=b;score=test;total=alt;changes++;
            }
        }
    }
    best.save(out,log,visited,changes,work);
    return best;
}
}
extern "C" void forecast(int size,int n,int length,const int* read,const int* mul,
                         const int* models,const int* x,int* out){
    Grid g{read,mul};
    for(int i=0;i<size;i++){
        Model a{};
        std::copy_n(models+37*i,37,a.begin());
        for(int j=0;j<n;j++){
            int u=0,t=0;
            for(int s=0;s<length;s++){
                int v=x[j*length+s];
                *out++=a[0]==3?g.tick<3>(a,v,u,t):a[0]==2?g.tick<2>(a,v,u,t):
                       a[0]==1?g.tick<1>(a,v,u,t):g.tick<0>(a,v,u,t);
            }
        }
    }
}
extern "C" int invert(int n,int runs,int steps,int mode,int seed,int force,
                      const int* read,const int* mul,const int* x,const double* y,
                      int* out,double* log){
    Tape t({read,mul},n,x,y);
    Model initial;
    Best b=static_fit(t,initial,out,log);
    if(!force && b.value<.145*8*n)return 1;
    Random r{0xf52b03a77390cab5ull+unsigned(seed)};
    int count=1;
    Best champion;
    for(int m:{2,3}){
        for(int j=0;j<runs;j++){
            Model a=random_model(m,r);
            if(mode!=2 && j%3==0)std::copy_n(initial.begin()+1,12,a.begin()+1);
            if(mode==1 && j%3==1){
                a=champion.a;
                a[0]=m;
            }
            if(m==3 && mode!=2 && j==0){a=champion.a;a[0]=3;}
            int* dest=out+count*37;
            double* info=log+count*5;
            Best item=m==2?search<2>(t,r,a,steps,mode,j,dest,info):
                           search<3>(t,r,a,steps,mode,j,dest,info);
            if(!j || item.value<champion.value)champion=item;
            count++;
        }
    }
    return count;
}
