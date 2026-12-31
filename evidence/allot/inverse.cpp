// Bounded annealed particle search over dense integer projections.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace inverse {
using namespace std;
using code=uint8_t;
using Vector=array<int32_t,16>;
using Count=int64_t;
constexpr int sample=4096, width=384;
constexpr double r=.0243,s=.3888, temp=.0648;

struct Prefix {
    int n;
    const code *x;
    double y[32],total=0,sq=0;
    Prefix(int n,const code* x,const double* z):n(n),x(x){
        for(int i=0;i<n;++i){
            y[i]=z[i]*(z[0]>=0?1:-1)-8;
            total+=y[i];sq+=y[i]*y[i];
        }
    }
    double loss(double t,double u,double c)const {
        double a=n+r,d=u+s,b=c+2.5*s;
        double det=a*d-t*t;
        double mu=(d*total-t*b)/det,beta=(a*b-t*total)/det;
        double gap=max(0.,abs(mu)-2.),delta=max(0.,abs(beta-2.5)-.5);
        return sq+s*6.25-total*mu-b*beta+8*(gap*gap+delta*delta);
    }
    // Data rows are lengths then two padded lists of 6 byte codes.
    double score(int k,const Vector& v,code* output=nullptr)const {
        int left[256],right[256];
        left[0]=right[0]=0;
        for(int j=0;j<8;j++) {left[0]-=v[j];right[0]-=v[8+j];}
        for(int j=0;j<8;j++) {
            int off=1<<j;
            for(int i=0;i<off;++i){
                left[i+off]=left[i]+2*v[j];
                right[i+off]=right[i]+2*v[j+8];
            }
        }
        double t=0,u=0,c=0;
        for(int i=0;i<n;i++){
            const code *p=x+i*14;
            int a=p[0],b=p[1],z=0;
            auto f=[&](int l,int h){return left[p[2+l]]<=right[p[8+h]];};
            if(k==0) {
                for(int h=0;h<min(a,b);++h)z+=f(h,h);
            }else if(k==1) {
                for(int h=0;h<b && z<a;++h)z+=f(z,h);
            }else{
                int dp[7]={};
                for(int h=0;h<b;++h) {
                    int prev=0;
                    for(int j=1;j<=a;++j){
                        int up=dp[j];
                        dp[j]=f(j-1,h)?prev+1:max(up,dp[j-1]);
                        prev=up;
                    }
                }
                z=dp[a];
            }
            t+=z;u+=z*z;c+=z*y[i];
            if(output)output[i]=z;
        }
        return loss(t,u,c);
    }
};

struct Particle {
    Vector v{};
    double loss=1e100;
};

struct Population {
    const Prefix& prefix;
    int k;
    mt19937 rng;
    Count *bill;
    double evidence=0;
    Particle best;
    Population(const Prefix& a,int kind,int seed,Count *b):prefix(a),k(kind),rng(seed),bill(b){}
    double rand01(){return uniform_real_distribution<double>(0.,1.)(rng);}
    int pick(int a,int b){return uniform_int_distribution<int>(a,b)(rng);}
    double test(const Vector& v) {
        double loss=prefix.score(k,v);
        if(loss<best.loss)best={v,loss};
        ++bill[0];return loss;
    }
    int bounce(int i){
        if(i>64)return 129-i;
        if(i< -64)return -129-i;
        return i;
    }
    bool attempt(Particle& p,double scale) {
        auto v=p.v;
        int c=pick(0,15),m=pick(0,9);
        if(m<=2){
            v[c]=pick(-64,64);
        }else if(m<=6){
            int d=1<<pick(1,5);
            v[c]=bounce(v[c]+pick(-d,d));
        }else{
            int d=1<<pick(0,3);
            for(int j=0;j<16;j++)v[j]=bounce(v[j]+pick(-d,d));
        }
        ++bill[1];
        if(v==p.v){++bill[2];return false;}
        double a=test(v);
        if(a<=p.loss||rand01()<exp((p.loss-a)*scale)){
            p={v,a};++bill[3];return true;
        }
        ++bill[4];return false;
    }
    array<Particle,4> run(){
        array<Particle,4> out;
        vector<Particle> pool(sample);
        for(int i=0;i<sample;++i){
            for(int& t:pool[i].v)t=pick(-64,64);
            pool[i].loss=test(pool[i].v);
            if(i==0)out[0]=best;
        }
        out[1]=best;
        double scale=0;
        vector<double> mass;
        // Systematic resampling, control each jump by effective sample size.
        for(int epoch=0;epoch<40 && scale<1./temp;++epoch){
            ++bill[5];
            double peak=min_element(pool.begin(),pool.end(),
                [](auto& u,auto& v){return u.loss<v.loss;})->loss;
            double next=1./temp;
            mass.resize(pool.size());
            auto effective=[&](double beta){
                ++bill[6];
                double z=0,q=0;
                for(size_t i=0;i<pool.size();i++){
                    double w=exp((peak-pool[i].loss)*(beta-scale));
                    z+=w;q+=w*w;mass[i]=z;
                }
                return z*z/q;
            };
            double minsize=pool.size()*.55;
            if(effective(next)<minsize && epoch!=39) {
                double lo=scale,hi=next;
                for(int i=0;i<20;i++){
                    double mid=(lo+hi)/2.;
                    if(effective(mid)<minsize)hi=mid;
                    else lo=mid;
                }
                next=hi;effective(next);
            }
            evidence+=log(mass.back()/pool.size())-peak*(next-scale);
            scale=next;
            vector<Particle> offspring;
            offspring.reserve(width);
            size_t last=pool.size(),i=0;
            double u=rand01();
            for(int j=0;j<width;++j){
                double t=(j+u)*mass.back()/width;
                while(i+1<mass.size() && mass[i]<=t)i++;
                if(i==last)++bill[7];
                last=i;
                offspring.push_back(pool[i]);
            }
            pool.swap(offspring);
            int moves=scale>2?20:12;
            for(auto& p:pool)for(int j=0;j<moves;++j)attempt(p,scale);
        }
        out[2]=best;
        Vector v{};
        for(auto& p:pool)for(int j=0;j<16;++j)v[j]+=p.v[j];
        for(auto& a:v)a=int32_t(round(double(a)/width));
        out[3]={v,test(v)};
        return out;
    }
};
}

extern "C" int inv_score(int n,const uint8_t *x,const double *y,int size,const int32_t* kinds,
                         const int32_t* params,double* loss,uint8_t* counts){
    using namespace inverse;
    if(n<1||n>32||size<1)return -1;
    for(int i=0;i<n;i++)if(x[14*i]>6||x[14*i+1]>6)return -2;
    Prefix data(n,x,y);
    for(int j=0;j<size;j++){
        Vector v;
        std::copy_n(params+j*16,16,v.begin());
        for(int t:v)if(t< -64||t>64)return -3;
        if(kinds[j]<0||kinds[j]>2)return -4;
        loss[j]=data.score(kinds[j],v,counts+j*n);
    }
    return 0;
}
extern "C" int inv_run(int n,const uint8_t *x,const double *y,int kind,int seed,int32_t* v,
                       double *loss,int64_t* counts){
    using namespace inverse;
    if((n!=16&&n!=32)||kind<1||kind>2)return -1;
    for(int i=0;i<n;i++)if(x[14*i]>6||x[14*i+1]>6)return -2;
    Prefix data(n,x,y);
    Population sampler(data,kind,seed,counts);
    auto result=sampler.run();
    for(int i=0;i<4;i++){
        loss[i]=result[i].loss;
        std::copy_n(result[i].v.data(),16,v+i*16);
    }
    loss[4]=sampler.evidence;
    return 0;
}
