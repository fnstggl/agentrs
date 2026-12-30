// Evaluate 64 Boolean feedback refinements at once. No synthesis-side entry point.
#include <algorithm>
#include <array>
#include <cstdint>

namespace {
using U=std::uint64_t;
constexpr int A=3,S=4,N=96,L=16;
constexpr U ALL=~U(0);
using Plane=std::array<U,8>;
struct Word {int bit,len,cell[L],end;};
struct Label {U low,high;};
U mux(U x,U low,U high) {return low^(x&(low^high));}
void add(Plane &p,U m) {
    for(int j=0;m;++j) {
        U carry=p[j]&m;
        p[j]^=m;
        m=carry;
    }
}
U more(const Plane &p,int k) {
    U result=0;
    for(int j=0;j<8;++j)
        result=(k>>j)&1?result&p[j]:result|p[j];
    return result;
}

// The accumulator counts words on which the state bit equals the label.
// For T training labels with R ones and count C, strict majorities
// occur at C > T-R in b=1 and C < R in b=0. Empty bins use fallback.
struct Read {
    Plane count{};
    int size=0,ones=0;
    U any=0,all=ALL;
    void observe(U x,int label) {
        ++size;
        ones+=label;
        any|=x;
        all&=x;
        add(count,label?x:~x);
    }
    Label head(bool fallback) const {
        U low=ones?~more(count,ones-1):0;
        U high=more(count,size-ones);
        return {low|(fallback?all:0),high|(fallback?~any:0)};
    }
};
void improve(int *out,int i,const Plane &p,U eligible,int start) {
    if(!eligible) return;
    int v=0;
    for(int j=7;j>=0;--j) {
        U better=eligible&p[j];
        if(better) {
            v|=1<<j;
            eligible=better;
        }
    }
    if(v>out[2*i]){
        out[2*i]=v;
        out[2*i+1]=start+__builtin_ctzll(eligible);
    }
}
} // namespace

extern "C" int delay_limit(int s,const int *table,const int *data,int *out) {
    if(s<1 || s>S || !table || !data || !out) return -1;
    for(int j=0;j<s*A;++j) if(table[j]<0 || table[j]>=s) return -2;
    std::array<Word,N> words{};
    int first=0,total=0;
    for(int i=0;i<N;++i) {
        auto &w=words[i];
        w.bit=data[0];
        w.len=data[1];
        if(w.bit<0||w.bit>1||w.len<1||w.len>L) return -3;
        for(int k=0;k<w.len;++k) {
            int e=data[k+2];
            if(e<0||e>=A) return -4;
            w.cell[k]=A*w.end+e;
            w.end=table[w.cell[k]];
        }
        if(i<16) first+=w.bit;
        if(i<32) total+=w.bit;
        data+=L+2;
    }
    std::array<U,S> parent{};
    for(int z=0;z<s;++z) {
        int m=0,y=0;
        for(int i=0;i<16;++i) if(words[i].end==z) {++m;y+=words[i].bit;}
        parent[z]=(m?2*y>m:first>8)?ALL:0;
    }
    std::fill_n(out,10,-1);
    std::array<U,2*S*A> f{};
    for(int i=0;i<6;++i)
        for(int j=0;j<64;++j) f[i]|=U((j>>i)&1)<<j;
    int howmany=1<<(2*s*A);
    for(int start=0;start<howmany;start+=64) {
        for(int i=6;i<2*s*A;++i) f[i]=((start>>i)&1)?ALL:0;
        std::array<U,N> bits;
        std::array<Read,S> read{},judge{};
        std::array<Label,S> early,late,oracle;
        for(int i=0;i<N;++i) {
            const auto &w=words[i];
            U b=0;
            for(int k=0;k<w.len;++k) {
                int j=2*w.cell[k];
                b=mux(b,f[j],f[j+1]);
            }
            bits[i]=b;
            if(i<32) read[w.end].observe(b,w.bit);
            else judge[w.end].observe(b,w.bit);
            if(i==15)
                for(int d=0;d<s;++d) early[d]=read[d].head(first>8);
        }
        for(int d=0;d<s;++d) {
            late[d]=read[d].head(total>16);
            oracle[d]=judge[d].head(false);
        }
        // Check every reachable destination of a nonempty word. The largest
        // shortest positive path, including return to reset, has length 2*s.
        U valid=ALL;
        std::array<U,2*S> reach{};
        reach[0]=ALL;
        for(int round=0;round<2*s;++round) {
            bool change=false;
            for(int d=0;d<s;++d) {
                if(!(reach[2*d]|reach[2*d+1])) continue;
                for(int a=0;a<A;++a) {
                    int k=d*A+a,z=table[k];
                    for(int x=0;x<2;++x) {
                        U mask=reach[2*d+x];
                        if(!mask) continue;
                        U low=mask&~f[2*k+x],high=mask&f[2*k+x];
                        U expected=parent[z];
                        valid&=~((low&(early[z].low^expected))|(high&(early[z].high^expected)));
                        if((low&~reach[2*z])|(high&~reach[2*z+1])) change=true;
                        reach[2*z]|=low;
                        reach[2*z+1]|=high;
                    }
                }
            }
            if(!change) break;
        }
        Plane a{},b{},joint{},free{};
        for(int i=32;i<N;++i) {
            int d=words[i].end;
            auto correct=[&](const Label &l) {
                U answer=mux(bits[i],l.low,l.high);
                return words[i].bit?answer:~answer;
            };
            U p=correct(early[d]),q=correct(late[d]);
            add(a,p);
            add(b,q);
            add(joint,p);
            add(joint,q);
            add(free,correct(oracle[d]));
        }
        improve(out,0,a,ALL,start);
        improve(out,1,b,ALL,start);
        improve(out,2,joint,ALL,start);
        improve(out,3,b,valid,start);
        improve(out,4,free,ALL,start);
    }
    return howmany;
}
