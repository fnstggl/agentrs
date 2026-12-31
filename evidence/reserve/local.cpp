// Examiner only. Unordered component sets of at most ten benches.
#include <algorithm>
struct State {
    int set[10],busy=0;
    State(){for(int i=0;i<10;i++) set[i]=1<<i;}
    int take(const int* jobs,int role,bool fill){
        if(!role)return 0;
        int x=jobs[2*role-2],y=jobs[2*role-1];
        int a=set[x],b=set[y];
        if(fill ? ((a&busy)&&(b&busy)) : (a==b))return 0;
        int next=a|b;
        if((next&busy)||a==b)busy|=next;
        for(int i=next;i;i&=i-1)set[__builtin_ctz(i)]=next;
        return 1;
    }
};
extern "C" int conflicts(int n,int t,int count,int fill,const int* jobs,
                          const int* x,const int* y,int* out){
    if(n<1||n>128||(t!=14&&t!=24)||count<1||count>781)return 1;
    for(int i=0;i<n*t;i++)if(x[i]<0||x[i]>24||y[i]<0||y[i]>1)return 2;
    for(int i=0;i<48*count;i++)if(jobs[i]<0||jobs[i]>9)return 3;
    for(int k=0;k<count;k++,jobs+=48,out+=2){
        out[0]=n*t;out[1]=0;
        for(int i=0;i<n;i++){
            State state;
            for(int j=0;j<t;j++){
                int q=t*i+j;
                if(state.take(jobs,x[q],fill)!=y[q]){
                    out[0]=std::min(out[0],q);out[1]++;
                }
            }
        }
    }
    return 0;
}
