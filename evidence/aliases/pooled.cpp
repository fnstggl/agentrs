// Exhaustive conditional rule likelihoods, plus sampled query utilities.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
using U=std::uint32_t;
using W=std::uint64_t;
using B=std::uint8_t;
constexpr int N=1247400;
inline U bit(U x){return x&-x;}
inline U match(U q,U x){return (x&(q>>12))==(q&4095);}
inline U fire(const U* a,U x){return match(a[0],x)|match(a[1],x)|match(a[2],x)|match(a[3],x);}
void build(U pool,int k,U* row,int& n,U* out){
    if(k==4){
        std::copy_n(row,4,out+4*n++);
        return;
    }
    const U a=bit(pool);
    for(U next=pool^a;next;next-=bit(next)){
        U b=bit(next);
        for(U rest=next^b;rest;rest-=bit(rest)){
            U c=bit(rest);
            const U triple=a|b|c;
            for(U neg:{a,b,c}){
                row[k]=(triple<<12)|(triple^neg);
                build(pool^triple,k+1,row,n,out);
            }
        }
    }
}
inline U shape(const U* e,const U* q){
    U id=0;
    for(U j=0;j<q[2];j++)id|=fire(e,q[5+j])<<j;
    return id;
}
inline W truth(const W* x,int k,U table){
    if(!table)return 0;
    if(!k)return ~W(0);
    if(k==1)return table==1?~x[0]:(table==2?x[0]:~W(0));
    const U half=1u<<(k-1);
    W l=truth(x,k-1,table&((1u<<half)-1));
    W r=truth(x,k-1,table>>half);
    return l^((l^r)&x[k-1]);
}
// Names are represented by bit positions and a per-author fanout.
template<int kind> inline int display(const U* e,const U* w){
    U mark=0;
    U fan[4]={1,2,4,8};
    for(int j=0;j<13;j++){
        const U op=w[j];
        if(op<8){
            U i=op>>1;
            if(op&1)mark|=fan[i];else mark&=~fan[i];
            if constexpr(kind==2)for(int k=0;k<4;k++)if(k!=int(i))fan[k]&=~(1u<<i);
        }else if(op<12){
            return int(mark>>(op-8))&1;
        }else if constexpr(kind!=1){
            U z=op-16,i=(z>>2)&3,a=z&3;
            U b=1u<<i,c=1u<<a;
            mark=(mark&~b)|(((mark>>a)&1u)<<i);
            if constexpr(kind>=2){
                U yes=fire(e,z>>4);
                for(int k=0;k<4;k++)fan[k]&=~b;
                if constexpr(kind==2){
                    fan[i]|=b;
                    if(yes)fan[a]|=b;
                }else{
                    fan[i]=yes?(fan[a]|b):b;
                    if(yes)for(int k=0;k<4;k++)if(fan[k]&c)fan[k]|=b;
                }
            }
        }
    }
    return -1;
}
inline int evaluate(const U* e,const U* word){
    switch(e[0]){
        case 0:return display<0>(e+2,word);
        case 1:return display<1>(e+2,word);
        case 2:return display<2>(e+2,word);
        default:return display<3>(e+2,word);
    }
}
}

extern "C" int pooled_worlds(U* out){
    U row[4]={};
    int n=0;
    build(4095,0,row,n,out);
    return n;
}
extern "C" int pooled_condition(const U* rules,const U* q,U y,B* errors,U* tally,U* bank){
    if(y>1 || q[2]>4)return -1;
    for(int j=0;j<N;j++){
        const U id=shape(rules+4*j,q);
        errors[j]+=((q[3]>>id)&1)^y;
        errors[N+j]+=((q[4]>>id)&1)^y;
    }
    for(int k=0;k<2;k++){
        U sizes[33]={},pos[33]={};
        auto* e=errors+k*N;
        for(int i=0;i<N;i++){
            if(e[i]>32)return -1;
            ++sizes[e[i]];
        }
        for(int i=0;i<33;i++){
            tally[33*k+i]=sizes[i];
            if(i)pos[i]=pos[i-1]+sizes[i-1];
        }
        for(int i=0;i<N;i++)bank[N*k+pos[e[i]]++]=i;
    }
    return 0;
}
extern "C" int pooled_display(int n,const U* atoms,int m,const U* words,B* out){
    if(n<0||m<0||n>65536||m>4096)return -1;
    for(int j=0;j<n;j++){
        const U* e=atoms+6*j;
        for(int i=0;i<m;i++)out[j*m+i]=e[1]^evaluate(e,words+13*i);
    }
    return 0;
}
extern "C" int pooled_values(int n,const U* atoms,int m,const U* qs,int r,const B* labels,double* out){
    if(n<=0 || (n%64) || n>4096||m<1||m>65536||r<1||r>4096)return -1;
    const int width=n/64;
    std::vector<W> bits(4096*width),sign(width),types(4*width),target(r*width);
    std::vector<int> tally(r);
    for(int j=0;j<n;j++){
        const U* atom=atoms+6*j;
        if(atom[0]>=4||atom[1]>=2)return -1;
        int pos=j/64;
        W set=W(1)<<(j%64);
        if(atom[1])sign[pos]|=set;
        types[4*pos+atom[0]]|=set;
        if(atom[0]>=2)for(int x=0;x<4096;x++)bits[width*x+pos]|=W(fire(atom+2,x))<<(j%64);
        for(int l=0;l<r;l++){
            int bit0=labels[j*r+l];
            target[l*width+pos]|=W(bit0)<<(j%64);
            tally[l]+=bit0;
        }
    }
    W reply[64];
    for(int k=0;k<m;k++){
        const U* q=qs+k*9;
        if(q[2]>4)return -2;
        int count=0;
        for(int pos=0;pos<width;pos++){
            W x[4]{};
            for(U d=0;d<q[2];d++){
                if(q[5+d]>=4096)return -3;
                x[d]=bits[q[5+d]*width+pos];
            }
            W a=truth(x,q[2],q[3]);
            W b=q[3]==q[4] ? a : truth(x,q[2],q[4]);
            const W* t=types.data()+4*pos;
            reply[pos]=((q[0]?t[0]:0)|(q[1]?t[1]:0)|(a&t[2])|(b&t[3]))^sign[pos];
            count+=__builtin_popcountll(reply[pos]);
        }
        double covariance=0.;
        for(int h=0;h<r;h++){
            int joint=0;
            const W* z=target.data()+h*width;
            for(int j=0;j<width;j++)joint+=__builtin_popcountll(reply[j]&z[j]);
            const double c=double(joint)*n-double(count)*tally[h];
            covariance+=c*c;
        }
        out[2*k]=double(count)/n;
        out[2*k+1]=covariance/(double(n)*n*n*n*r);
    }
    return 0;
}
