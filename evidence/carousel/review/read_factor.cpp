// Independent motion kernel. A row is [law, cmd 1 encoding, ..., cmd 7 encoding].
// Encodings index the 729 possible response vectors by low mover first.
#include <algorithm>
#include <cstdint>
#include <array>
using Byte=std::uint8_t;
using Row=std::uint16_t;
using Full=std::uint64_t;
namespace {
struct Motion {
    std::array<std::array<int,6>,729> column;
    Motion() {
        for(int i=0;i<729;i++) {
            int q=i;
            for(auto& v:column[i]) {v=q%3-1;q/=3;}
        }
    }
    // Simultaneous motion and all 13 overlapping windows.
    void cycle(int mode,const Row* board,const Byte* x,int ticks,int* occupancy)const {
        int now[]={0,2,4,6,8,10};
        bool resting[6]={};
        if (!mode) {
            for(int t=0;t<ticks;t++) if(x[t]){
                const auto& v=column[board[x[t]]];
                for(int i=0;i<6;i++) now[i]+=v[i];
            }
            for(int i:now)++occupancy[(i+13)%13];
            return;
        }
        for(int t=0;t<ticks;t++) {
            if(!x[t]&&mode==1) continue;
            const auto& v=column[x[t]?board[x[t]]:364];
            int next[6],counts[13]={};
            for(int i=0;i<6;i++) {
                int q=now[i]+(resting[i]?0:v[i]);
                next[i]=q<0?12:q==13?0:q;
                ++counts[next[i]];
            }
            for(int i=0;i<6;i++) {
                bool alone=counts[next[i]]==1;
                if(mode==2||alone)now[i]=next[i];
                if(mode==2)resting[i]=!resting[i]&&!alone;
            }
        }
        for(int i:now)++occupancy[i];
    }
    int at(const Row* board,const Byte* x,int n) const {
        int c[16]={};
        cycle(board[0],board,x,n,c);
        std::copy_n(c,3,c+13);
        int j=x[n];
        return c[j]+c[j+1]+c[j+2]+c[j+3];
    }
};
const Motion tank;
}
// One query family over one or two domains. Store all 13 site counts for reuse.
extern "C" void families(int mode,const Byte* x,int n,int m,Full* data) {
    Row board[8]={};
    for(int i=0;i<n;++i)for(int j=0;j<m;++j) {
        board[1]=i;
        board[2]=j;
        int c[16]={};
        tank.cycle(mode,board,x,5,c);
        std::copy_n(c,3,c+13);
        Full result=0;
        for(int p=12;p>=0;--p)result=8*result+c[p]+c[p+1]+c[p+2]+c[p+3];
        *data++=result;
    }
}
// Skip scoring incompatible pairs.
extern "C" void revise(int mode,const Byte* x,int n,int m,const Row* left,const Row* right,Byte value,Byte* live){
    Row board[8]={Row(mode)};
    for(int i=0;i<n;++i)for(int j=0;j<m;++j) {
        const int where=i*m+j;
        if(!live[where])continue;
        board[1]=left[i];
        board[2]=right[j];
        if(tank.at(board,x,5)!=value) live[where]=0;
    }
}
// Histograms for all sensors in the ordered menu.
extern "C" void menu(int n,int m,const Byte* words,const Row* board,int* out) {
    for(int j=0;j<n;++j)for(int i=0;i<m;++i) {
        int c[16]={};
        tank.cycle(board[i*8],board+i*8,words+j*5,5,c);
        std::copy_n(c,3,c+13);
        for(int p=0;p<13;++p) ++out[(13*j+p)*7+c[p]+c[p+1]+c[p+2]+c[p+3]];
    }
}
// Paid or synthetic prediction batches.
extern "C" void forecast(int n,int m,int ticks,const Byte* words,const Row* board,Byte* out){
    for(int i=0;i<m;++i)for(int j=0;j<n;++j)
        *out++=tank.at(board+i*8,words+j*(ticks+1),ticks);
}
