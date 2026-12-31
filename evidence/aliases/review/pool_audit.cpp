// Independent bit-parallel alias truth interpreter. No search, assay or process API.
#include <algorithm>
#include <array>
#include <cstdint>
using U=std::uint32_t;
using B=std::uint8_t;
using W=std::uint64_t;
using Table=std::array<W,64>;

// Build a row of 4,096 truth values as the Cartesian product of the low
// six and high six context constraints.
struct Low {
    W table[64][64]{};
    Low() {
        for(int m=0;m<64;++m)
            for(int x=0;x<64;++x)
                table[m][m&x]|=W(1)<<x;
    }
};
static const Low cache;
void bits(const U *a,Table &truth) {
    truth.fill(0);
    for(int q=0;q<4;q++){
        U m=a[q]>>12, v=a[q]&4095;
        if(!m) continue; // deleted
        W low=cache.table[m&63][v&63];
        for(U j=0;j<64;j++)if((j&(m>>6))==(v>>6))truth[j]|=low;
    }
}
void transpose(Table& m) {
    for(int k=1;k<64;k*=2) {
        W mask=~W(0)/((W(1)<<k)+1);
        for(int i=0;i<64;i+=2*k)for(int v=i;v<i+k;++v){
            W r=((m[v]>>k)^m[v+k])&mask;
            m[v]^=r<<k;
            m[v+k]^=r;
        }
    }
}

// Tests of one short physical form over every registered rule.
extern "C" void inspect(int n,const U *rules,const U *flags,int copies,U sub,U share,B *result) {
    for(int q=0;q<n;q++){
        const U *r=rules+4*q;
        U id=0;
        for(int i=0;i<copies;i++){
            U flag=flags[i];
            U hit=0;
            for(int a=0;a<4;a++)hit|=((r[a]>>12)&flag)==(r[a]&4095);
            id|=hit<<i;
        }
        result[q]=(sub>>id)&1;
        result[n+q]=(share>>id)&1;
    }
}

// Stable bucket order for posterior representative addresses.
extern "C" void reorder(int size,const B *miss,U *index){
    U place[34]{};
    for(int i=0;i<size;++i)++place[miss[i]+1];
    for(int i=1;i<34;++i)place[i]+=place[i-1];
    for(int i=0;i<size;++i)index[place[miss[i]]++]=i;
}

// Execute each word with a lane per model. Wires[client][author] records
// receipt on a write. The diagonal is omitted.
extern "C" int evaluate(int n,const U *model,int m,const U *words,B *output) {
    if(n<1 || m<1 || n>65536 || m>30000)return 1;
    for(int base=0;base<n;base+=64){
        Table selection[64],response[64];
        W sign=0,sub=0,share=0,clear=0;
        const int k=std::min(n-base,64);
        for(int a=0;a<k;a++){
            const U *row=model+(base+a)*6;
            const W lane=W(1)<<a;
            if(row[0]>3 || row[1]>1)return 2;
            if(row[0]==1)clear|=lane;
            if(row[0]==2)sub|=lane;
            if(row[0]==3)share|=lane;
            if(row[1])sign|=lane;
            bits(row+2,selection[a]);
        }
        for(int a=0;a<64;++a){
            for(int q=0;q<k;q++)response[a][q]=selection[q][a];
            for(int q=k;q<64;q++)response[a][q]=0;
            transpose(response[a]);
        }
        for(int h=0;h<m;h++) {
            W value[4]{},wires[4][4]{};
            for(int step=0;step<13;++step){
                const U *row=words+(h*13+step)*3;
                U i=row[0],j=row[1],x=row[2];
                if(i>3)return 3;
                if(j==4){
                    if(x>1)return 4;
                    value[i]=x?~W(0):W(0);
                    for(int name=0;name<4;++name)if(name!=int(i)){
                        W targets=wires[name][i];
                        if(x)value[name]|=targets;
                        else value[name]&=~targets;
                        wires[i][name]&=~sub;
                    }
                } else if(j==5){
                    W answer=value[i]^sign;
                    for(int q=0;q<k;q++)output[h*n+base+q]=(answer>>q)&1;
                    break;
                } else {
                    if(j>3 || x>4095 || i==j)return 5;
                    W trigger=response[x/64][x%64];
                    value[i]=(value[i]&clear)|(value[j]&~clear);
                    for(U v=0;v<4;++v)if(v!=i){
                        W affected=trigger&(v==j?(sub|share):(wires[j][v]&share));
                        wires[i][v]=affected;
                        wires[v][i]=(wires[v][i]&~share)|(affected&share);
                    }
                }
                if(step==12)return 6;
            }
        }
    }
    return 0;
}
