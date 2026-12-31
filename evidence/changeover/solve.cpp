// Conditional regression over three columns, with joint job and whole-switch moves.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>
namespace {
using I = std::int32_t;
using B = std::int8_t;
using Count = std::int64_t;
using Triple = std::array<int,3>;
constexpr double R = .046875;
constexpr int m = 40950;
struct Data {
    const B *d;
    int n, size;
    double c, denom, mean;
    std::vector<double> s,h,a;
    Data(int n,int size,const B *d,const double *y):d(d),n(n),size(size),s(size),h(size),a(size){
        double t=0,u=0;
        for(int i=0;i<n;i++){
            t+=y[i]-10; u+=(y[i]-10)*(y[i]-10);
        }
        denom=1./(n+R);
        mean=t*denom;
        c=u-t*mean+3*R*3.5*3.5;
        for(int j=0;j<size;j++){
            const B *v=d+n*j;
            double cnt=0,z=0,xx=0;
            for(int i=0;i<n;i++){
                cnt+=v[i]; xx+=v[i]*v[i]; z+=v[i]*(y[i]-10);
            }
            s[j]=cnt;
            h[j]=z-mean*cnt+3.5*R;
            a[j]=xx-cnt*cnt*denom+R;
        }
    }
    inline double product(int i,int j)const{
        const B *x=d+i*n,*y=d+j*n;
        int z=0;
        for(int t=0;t<n;++t)z+=x[t]*y[t];
        return z-s[i]*s[j]*denom;
    }
    inline double distance(double x)const{
        double delta=std::max(0.,std::abs(x-3.5)-2.);
        return delta*delta;
    }
    inline double score(Triple z)const{
        int i=z[0],j=z[1],k=z[2];
        double A=a[i],D=a[j],F=a[k],B=product(i,j),C=product(i,k),E=product(j,k);
        double aa=D*F-E*E, bb=C*E-B*F, cc=B*E-C*D, dd=A*F-C*C, ee=B*C-A*E, ff=A*D-B*B;
        double det=A*aa+B*bb+C*cc;
        double X=h[i],Y=h[j],Z=h[k];
        double l=(X*aa+Y*bb+Z*cc)/det;
        double r=(X*bb+Y*dd+Z*ee)/det;
        double w=(X*cc+Y*ee+Z*ff)/det;
        double b=mean-(l*s[i]+r*s[j]+w*s[k])*denom;
        double excess=std::max(0.,std::abs(b)-2.);
        return c-(X*l+Y*r+Z*w)+9*(distance(l)+distance(r)+distance(w)+excess*excess);
    }
};

struct Answer{
    double score=1e100;
    Triple words{};
    void add(double s,Triple u){
        if(s<score){words=u;score=s;}
    }
};
bool distinct(Triple z){
    return z[0]!=z[1] && z[0]!=z[2] && z[1]!=z[2];
}
}
extern "C" int profiles(int n,int size,const B *table,const double *y,int batch,
                         const I *triples,double *out){
    if(n<2||n>32||size<3||size>200000||batch<1)return -1;
    Data d(n,size,table,y);
    for(int j=0;j<batch;j++){
        Triple t{triples[3*j],triples[3*j+1],triples[3*j+2]};
        for(auto index:t)if(index<0||index>=size)return -1;
        out[j]=d.score(t);
    }
    return 0;
}

extern "C" int solve(int n,const B *table,const double *y,const B *recipes,
                     int seed,I *answers,double *scores,Count *work){
    if(n!=16 && n!=32)return -1;
    Data d(n,m,table,y);
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> uni(0.,1.);
    std::vector<int> code(m),rank(59049,-1);
    int mul[10];
    mul[0]=1;
    for(int j=1;j<10;j++)mul[j]=mul[j-1]*3;
    for(int i=0;i<m;i++){
        for(int j=0;j<10;j++){
            const int v=recipes[10*i+j]+1;
            if(v<0||v>2)return -2;
            code[i]+=v*mul[j];
        }
        if(rank[code[i]]!=-1)return -2;
        rank[code[i]]=i;
    }
    Answer elite[4];
    auto evaluate=[&](const Triple &z,int stage){
        work[2*stage]++;
        if(!distinct(z)){work[2*stage+1]++;return 1e100;}
        double score=d.score(z);
        elite[stage].add(score,z);
        return score;
    };
    auto uniform=[&](){
        Triple z;
        do{for(auto &a:z)a=std::uniform_int_distribution<int>(0,m-1)(gen);
           if(!distinct(z))work[8]++;}while(!distinct(z));
        return z;
    };
    auto sweep=[&](Triple z,int loops){
        for(int h=0;h<loops;h++){
            Triple old=z;
            for(int l=0;l<3;l++){
                Answer best;
                for(int j=0;j<m;j++){
                    z[l]=j; best.add(evaluate(z,2),z);
                }
                z=best.words;
            }
            if(z==old)break;
        }
        return z;
    };
    Triple start=uniform();
    evaluate(start,0);
    elite[1]=elite[0];
    for(int j=0;j<32767;j++)evaluate(uniform(),1);
    elite[2]=elite[1];
    std::vector<Triple> warm;
    for(int i=0;i<10;i++)warm.push_back(sweep(i?uniform():elite[1].words,3));
    elite[3]=elite[2];
    // Gibbs draws over every legal joint replacement for one job.
    int jobs[10]={0,1,2,3,4,5,6,7,8,9};
    for(int trial=0;trial<80;trial++){
        Triple z=trial<10?warm[trial]:uniform();
        for(int h=0;h<50;h++){
            double temp=10.*std::pow(.001, h/49.);
            std::shuffle(jobs,jobs+10,gen);
            for(int j:jobs){
                int allowed[3][3];
                for(int a=0;a<3;a++){
                    int base=code[z[a]]-(recipes[10*z[a]+j]+1)*mul[j];
                    for(int c=0;c<3;c++)allowed[a][c]=rank[base+c*mul[j]];
                }
                Triple options[27];
                double loss[27],p[27],best=1e100;
                int k=0;
                for(int u:allowed[0])for(int v:allowed[1])for(int w:allowed[2]){
                    if(u<0||v<0||w<0){work[9]++;continue;}
                    Triple offer{u,v,w};
                    double value=evaluate(offer,3);
                    if(value>=1e100)continue;
                    options[k]=offer;
                    loss[k++]=value;
                    best=std::min(value,best);
                }
                if(!k)return -3;
                double total=0.;
                for(int t=0;t<k;t++){
                    total+=std::exp((best-loss[t])/temp);
                    p[t]=total;
                }
                double r=total*uni(gen);
                int t=0;
                while(t+1<k&&r>p[t])t++;
                z=options[t];
                work[10]++;
            }
        }
    }
    for(int j=0;j<4;j++){
        scores[j]=elite[j].score;
        std::copy_n(elite[j].words.data(),3,answers+3*j);
    }
    return 0;
}
