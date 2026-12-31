// Batch independent calls using the paid-prefix simulator.
#include "pool.cpp"
extern "C" void batch(int b,int trials,int n,const int* models,const int* x,int* out){
    for(int j=0;j<b;j++)
        simulate(trials,n,6,models+86*trials*j,x+n*6*j,out+n*6*trials*j);
}
