// Independent expression tree evaluation. Each model stores style and 21 codes.
// Each padded expression stores length followed by up to thirteen tokens.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <random>
using U = uint8_t;
namespace {
struct Arithmetic {
    U op[7][7][7];
    Arithmetic() {
        for (int x=0;x<7;++x) for (int y=0;y<7;++y) {
            op[0][x][y]=std::min(x,y); op[1][x][y]=std::max(x,y);
            op[2][x][y]=std::min(x+y,6); op[3][x][y]=std::max(x-y,0);
            op[4][x][y]=std::abs(x-y); op[5][x][y]=(x+y)/2;
            op[6][x][y]=6-std::abs(x-y);
        }
    }
};
const Arithmetic A;

int tree(const U* m,const U* t,int l,int r) {
    if (r==l) return t[l]%7;
    // The last operation evaluated is the rightmost weakest one,
    // except that an unfinished right-associated chain closes at its left.
    int edge=l+1, depth=3;
    for (int j=l+1;j<=r;++j) {
        int layer=m[t[j]/7]/7;
        if (layer<depth || (layer==depth && (layer>0 || m[0]!=2))) {
            edge=j; depth=layer;
        }
        if (!depth && m[0]==2) break;
    }
    int a=tree(m,t,l,edge-1), b=tree(m,t,edge,r);
    return A.op[m[t[edge]/7]%7][a][b];
}
int reply(const U* model,const U* x) {
    if (*model) return tree(model,x+1,0,*x-1);
    int z=x[1];
    for (int j=2;j<=*x;++j) z=A.op[model[x[j]/7]%7][z][x[j]%7];
    return z;
}
}
extern "C" void profiles(int n,int m,const U* models,const U* words,U* out) {
    for (int i=0;i<n;++i) for (int j=0;j<m;++j)
        out[i*m+j]=reply(models+22*i,words+14*j);
}
extern "C" int survivors(int n,int m,const U* models,const U* words,const U* y,
                         int32_t* attempted,int32_t* ids) {
    int k=0;
    for (int i=0;i<n;++i) {
        int j=0;
        for (;j<m;++j) {
            ++attempted[j];
            if (reply(models+22*i,words+14*j)!=y[j]) break;
        }
        if (j==m) ids[k++]=i;
    }
    return k;
}
extern "C" void stream(int seed,int n,uint64_t* out) {
    std::mt19937_64 engine(seed);
    for (int i=0;i<n;++i) out[i]=engine();
}
