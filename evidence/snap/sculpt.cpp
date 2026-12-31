// Search for a single executable partition that agrees with a learned field.
#include "locate.cpp"
namespace {
struct Optimize {
    int n,m;
    const int *x,*y,*future;
    const double *weights;
    uint64_t *count;
    int *history;
    double *record;
    void log(int r,int sweep,int field,const Model&model,double value){
        int row=int(count[4]++);
        int *p=history+row*21;
        p[0]=r;p[1]=sweep;p[2]=field;
        model.write(p+3);record[row]=value;
    }
    double profile(Model&z){
        count[2]++;
        int err=0,delta[8]={};
        double net=0.,mass[8]={};
        int last=0;
        for(int i=0;i<n;i++){
            last=z.win(x[i],i%4?last:0);
            err+=y[i];
            delta[last]+=1-2*y[i];
        }
        for(int i=0;i<m;i++){
            last=z.win(future[i],i%12?last:0);
            net-=weights[i];
            mass[last]+=2*weights[i];
        }
        int errors[128],best=0;
        double gain[128];
        double top=-1.e100;
        for(int mask=0;mask<128;mask++){
            if(mask){
                int j=1+__builtin_ctz(mask),p=mask&(mask-1);
                errors[mask]=errors[p]+delta[j];
                gain[mask]=gain[p]+mass[j];
            }else{
                errors[0]=err;gain[0]=net;
            }
            double v=errors[mask]*2>n?-gain[mask]:gain[mask];
            if(v>top+1.e-10){best=mask;top=v;}
        }
        for(int i=1;i<8;i++)z.c[i]=(best>>(i-1))&1;
        return top;
    }
    double site(Model&base,int j,const int*extra,double best){
        int start=base.p[j],a=start%16,b=start/16;
        Model candidate=base;
        bool busy[256]={};
        for(int k:base.p)busy[k]=true;
        for(int k=0;k<41;k++){
            count[0]++;
            int q;
            if(k<25){
                int i=a+k%5-2,h=b+k/5-2;
                if(i<0||i>15||h<0||h>15){count[1]++;continue;}
                q=h*16+i;
            }else q=extra[k-25];
            if(busy[q]){count[1]++;continue;}
            busy[q]=true;
            Model trial=base;
            trial.p[j]=q;
            sort(trial.p.begin()+1,trial.p.end());
            double v=profile(trial);
            if(v>best+1.e-10){best=v;candidate=trial;}
        }
        base=candidate;
        return best;
    }
    double delay(Model&base,double best){
        Model candidate=base;
        for(int c=0;c<17;c++){
            count[3]++;
            if(c==base.credit)continue;
            Model trial=base;
            trial.credit=c;
            double v=profile(trial);
            if(v>best+1.e-10){best=v;candidate=trial;}
        }
        base=candidate;
        return best;
    }
    void solve(int r,const int*starts,const int*extra,bool free,int*out){
        double peak=-1.e100;
        for(int i=0;i<r;i++){
            Model a;
            a.load(starts+18*i);
            double value=profile(a);
            log(i,-1,0,a,value);
            for(int h=0;h<2;h++){
                double before=value;
                int keys[7];
                copy_n(a.p.begin()+1,7,keys);
                for(int k=0;k<7;k++){
                    int j=int(find(a.p.begin(),a.p.end(),keys[k])-a.p.begin());
                    double old=value;
                    value=site(a,j,extra+16*((i*2+h)*7+k),value);
                    if(value>old+1.e-10)log(i,h,keys[k],a,value);
                }
                if(free){
                    double old=value;
                    value=delay(a,value);
                    if(value>old+1.e-10)log(i,h,-1,a,value);
                }
                if(value<=before+1.e-10)break;
            }
            if(value>peak+1.e-10){peak=value;a.write(out);}
        }
    }
};
}
extern "C" void sculpt(int n,int m,int r,int free,int*x,int*y,int*u,double*weights,
                       int*starts,int*extra,int*out,uint64_t*count,int*history,double*record){
    Optimize s{n,m,x,y,u,weights,count,history,record};
    s.solve(r,starts,extra,free,out);
}
