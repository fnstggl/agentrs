// Independent deterministic random library and error-profile replay.
#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
namespace {
int d(int a,int b) {
    int t=(a&15)-(b&15),u=(a>>4)-(b>>4);
    return t*t+u*u;
}
struct Lookup {
    int distance[256][256];
    Lookup(){for(int a=0;a<256;++a)for(int b=0;b<256;++b)distance[a][b]=d(a,b);}
};
const Lookup L;
}
extern "C" int stream(int seed,int count,unsigned char* slots) {
    std::mt19937_64 mt(seed);
    int tests=0;
    for(int i=0;i<count;++i){
        auto z=slots+i*8;
        z[0]=0;
        for(int j=1;j<8;){
            ++tests;
            int p=int(mt()&255);
            if(L.distance[p][0]<16)continue;
            bool clear=true;
            for(int k=1;k<j;k++)clear &= L.distance[p][z[k]]>=9;
            if(clear)z[j++]=static_cast<unsigned char>(p);
        }
        std::sort(z,z+8);
    }
    return tests;
}
extern "C" void assess(int count,const unsigned char* sites,int size,const int* x,
                       const int* y,int* selected,int* loss) {
    for(int run=0;run<64;run++){
        int credit=16*(run%2),best=size+1;
        for(int trial=0;trial<count;trial++){
            const auto z=sites+(run*count+trial)*8;
            int cost[8][2]{},state=0;
            for(int j=0;j<size;j++){
                int old=(j%4?state:0);
                const int* row=L.distance[x[j]];
                int champion=2048;
                for(int k=0;k<8;k++){
                    int ds=row[z[k]]-(old==k?credit:0);
                    if(ds<champion){champion=ds;state=k;}
                }
                cost[state][1-y[j]]++;
            }
            // Sort paid changes from color zero. For each polarity this
            // is exact among balanced seven-bit assignments.
            int delta[8]{};
            std::array<int,7> order{1,2,3,4,5,6,7};
            int positive=0;
            for(int j=0;j<8;++j){
                delta[j]=cost[j][1]-cost[j][0];
                positive+=cost[j][0];
            }
            std::sort(order.begin(),order.end(),[&](int a,int b){
                return delta[a]==delta[b]?a<b:delta[a]<delta[b];});
            int negative=size-positive;
            for(int j=0;j<4;++j){
                positive+=delta[order[j]];
                negative-=delta[order[6-j]];
            }
            int optimum=std::min(positive,negative);
            if(optimum>=best)continue;
            best=optimum;
            int* saved=selected+18*run;
            saved[0]=0;
            saved[1]=credit;
            std::copy(z,z+8,saved+2);
            std::fill_n(saved+10,8,0);
            for(int j=0;j<4;j++)saved[10+order[negative<positive?6-j:j]]=1;
        }
        loss[run]=best;
    }
}
