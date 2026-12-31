// Bounded, one-thread completion of the twelve non-loop glyphs.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
using I = std::int32_t;
using U = std::uint64_t;
using B = std::uint8_t;
namespace {
constexpr int G=18, MAX=7484400;
constexpr int options[]={1,2,3,5,6,7};
struct Search {
    const I *known,*check;
    B *out;
    B x[G]{};
    I left[6]{2,2,2,2,2,2};
    I found=0;
    U *bill=nullptr;
    void visit(int i) {
        if(i==G) {
            std::memcpy(out+found*G,x,G);
            found++;
            return;
        }
        auto valid=[&](){
            ++bill[0];
            if(!(i%2) || check[i/2]<0) return true;
            ++bill[1];
            return (x[i-1]%3==x[i]/3)==check[i/2];
        };
        if(known[i]>=0) {
            x[i]=known[i];
            if(valid())visit(i+1);
            return;
        }
        for(int j=0;j<6;j++) if(left[j]) {
            x[i]=options[j];
            if(!valid())continue;
            left[j]--;
            visit(i+1);
            left[j]++;
        }
    }
};
template<bool fuse>
int joins(const B* head,const B* word,int len) {
    int n=0;
    for(int j=1;j<len;j++) {
        if(head[word[j-1]]%3==head[word[j]]/3) {
            n++;
            if(fuse)++j;
        }
    }
    return n;
}
bool ok(int n,int fuse,int len,const B* words,int m) {
    if(n<1 || n>MAX || (fuse!=0 && fuse!=1) || len<1 || len>48 || m<1 || m>16384)
        return false;
    for(int j=0;j<m*len;j++) if(words[j]>=G)return false;
    return true;
}
}

extern "C" I spacing_enumerate(const I* fixed,const I* constraints,B* output,U* bill) {
    int blanks=0,seen[9]{};
    for(int j=0;j<G;j++) {
        if(fixed[j]==-1)blanks++;
        else if(fixed[j]==0 || fixed[j]==4 || fixed[j]==8)seen[fixed[j]]++;
        else return -1;
        if(constraints[j/2]<-1 || constraints[j/2]>1)return -1;
    }
    if(blanks!=12 || seen[0]!=2 || seen[4]!=2 || seen[8]!=2)return -1;
    Search s{fixed,constraints,output};
    s.bill=bill;
    s.visit(0);
    return s.found;
}
extern "C" I spacing_filter(I n,B *rows,I fuse,const B* word,I len,I goal) {
    if(!ok(n,fuse,len,word,1) || goal<0 || goal>=len)return -1;
    int count=0;
    for(int j=0;j<n;j++) {
        B* r=rows+j*G;
        int z=fuse?joins<true>(r,word,len):joins<false>(r,word,len);
        if(z==goal) {
            if(j!=count)std::memcpy(rows+count*G,r,G);
            count++;
        }
    }
    return count;
}
extern "C" I spacing_predictions(I n,const B* rows,I fuse,const B* word,I len,I m,B* out) {
    if(!ok(n,fuse,len,word,m) || n>16384)return -1;
    for(int j=0;j<m;j++) for(int i=0;i<n;i++)
        out[j*n+i]=fuse?joins<true>(rows+i*G,word+j*len,len):joins<false>(rows+i*G,word+j*len,len);
    return 0;
}
