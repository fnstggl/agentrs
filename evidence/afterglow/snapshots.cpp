// Use the existing walk and recover the intermediate states from its event trace.
#include "walk.cpp"
extern "C" void snapshots(const int* initial,int paths,int length,const int* actions,
                          const int* trace,int* output){
    for(int t=0;t<paths;t++){
        Model a{};
        std::copy_n(initial,86,a.begin());
        for(int i=1;i<=length;i++){
            int code=*trace++;
            if(code&1){
                const int* e=actions+4*(code>>4);
                int p=e[0],j=e[1],k=e[2],d=e[3],kind=(code>>2)&3;
                auto r=a.data()+1+10*p;
                if(kind!=1) std::swap(r[j],r[k]);
                if(kind!=0){
                    if(d<2) r[5+j]=1+(r[5+j]+d)%3;
                    else{
                        int h=a[81+j];
                        a[81+j]=(j+1+((h+5-j)%5+d-2)%4)%5;
                    }
                }
            }
            if(i%(length/8)==0){
                std::copy(a.begin(),a.end(),output);
                output+=86;
            }
        }
    }
}
