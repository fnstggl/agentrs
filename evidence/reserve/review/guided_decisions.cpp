// Independent rank oracle for candidate banks. No solver, search or data loading.
#include <cmath>
#include <cstdint>
#include <algorithm>
namespace {
struct Basis {
    int column[10]{};
    // Incidence columns of a forest are independent over GF(2).
    bool forest(int edge,bool insert) {
        while(edge) {
            int i=__builtin_ctz(unsigned(edge));
            if(!column[i]) {
                if(insert) column[i]=edge;
                return true;
            }
            edge ^= column[i];
        }
        return false;
    }
    // Each occupied bench points to the whole eligibility set of its occupant.
    // An augmenting path shifts earlier jobs only if it ends at a free bench.
    bool match(int choices,int& visited,bool insert) {
        for(int available; (available=choices&~visited); ) {
            int b=__builtin_ctz(unsigned(available));
            visited|=1<<b;
            if(!column[b] || match(column[b],visited,insert)) {
                if(insert) column[b]=choices;
                return true;
            }
        }
        return false;
    }
    bool add(int choices,int law,bool insert) {
        if(law==1) return forest(choices,insert);
        int visited=0;
        return match(choices,visited,insert);
    }
};
}
extern "C" int responses(int count,int words,int length,const int* programs,
                        const int* x,const int* y,uint8_t* stream,int* loss){
    if(count<1 || count>72 || words<1 || words>192 || length<1 || length>24) return 1;
    int size=words*length;
    for(int i=0;i<size;i++) if(x[i]<0||x[i]>24||(y&&(y[i]<0||y[i]>1))) return 2;
    for(int i=0;i<count;i++){
        auto jobs=programs+26*i;
        int law=jobs[25];
        if(law<0||law>2||jobs[0]) return 3;
        for(int j=1;j<=24;j++) if(jobs[j]<=0||jobs[j]>=1024) return 4;
        int mismatches=0,objective=0;
        for(int k=0;k<words;k++){
            Basis live,paid;
            int positives=0;
            for(int j=k*length;j<(k+1)*length;j++){
                int edge=jobs[x[j]];
                bool result=live.add(edge,law,true);
                stream[i*size+j]=result;
                if(!y)continue;
                mismatches+=(result!=bool(y[j]));
                if(!law||!edge)continue;
                if(y[j]) {
                    positives++;
                    if(!paid.add(edge,law,true)) objective+=2;
                } else if(positives<(law==1?9:10) && paid.add(edge,law,false)){
                    objective++;
                }
            }
        }
        loss[2*i]=law?objective:mismatches;
        loss[2*i+1]=mismatches;
    }
    return 0;
}
// Accumulate in the documented time order, with one common per-position mean.
extern "C" int risks(int count,int length,const uint8_t* stream,const double* weights,double* out){
    if(count<1||count>72||length<1||length>4608) return 1;
    double mean[4608]{};
    for(int i=0;i<count;i++)
        for(int j=0;j<length;j++)
            if(stream[i*length+j])mean[j]+=weights[i];
    for(int i=0;i<count;i++){
        double loss=0;
        for(int j=0;j<length;j++)
            loss+=stream[i*length+j]?1.-mean[j]:mean[j];
        out[i]=loss;
    }
    return 0;
}
