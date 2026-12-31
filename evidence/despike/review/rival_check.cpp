// Test-only bridge. No extra functionality is loaded in the solver.
#include "rival.cpp"
extern "C" int check_cdf(int groups,int done,double *out){
    if((groups!=3 && groups!=5) || done<0 || done>groups)return 0;
    int width=15/groups;
    Cdf raw(groups,width,done);
    for(int a=0;a<=done;a++)
        for(int j=0;j<=32-done*width;j++) *out++=raw.p[a][j];
    return 1;
}
