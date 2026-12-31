// Use exactly the existing optimizer at the twelve-order recipient budget.
#include "refine.cpp"

extern "C" int short_fit(int n,const int* x,const double* y,int* result){
    if(n!=96) return 1;
    for(int i=0;i<n;++i){
        if(x[i]<0 || x[i]>4096 || !std::isfinite(y[i]))return 2;
        if((i<15 && x[i]!=0) || (i==15 && x[i]!=4096))return 3;
    }
    Search v;
    Audit bill{};
    Beam pool;
    explore(v,n,x,y);
    sharpen(v,pool,bill);
    project(v,pool,bill);
    export_program(result,v.map.p);
    export_program(result+28,v.choice.p);
    return 0;
}
