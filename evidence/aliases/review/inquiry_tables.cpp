// Packed prior over the ordered public rule enumeration.
#include "pool_audit.cpp"
namespace {
constexpr int Count=1247400;
constexpr int Width=(Count+63)/64;
constexpr int Rows=33;
W compose(const W *bits,int n,U f){
    if(n==0)return (f&1)?~W(0):0;
    if(!f)return 0;
    U half=1u<<(n-1);
    W zero=compose(bits,n-1,f&((1u<<half)-1));
    W one=compose(bits,n-1,f>>half);
    return (bits[n-1]&one)|(~bits[n-1]&zero);
}
}

extern "C" void activation(const U *rules,W *columns){
    Table lane[64];
    for(int j=0;j<Width;++j) {
        int n=std::min(64,Count-64*j);
        for(int i=0;i<n;++i)bits(rules+4*(64*j+i),lane[i]);
        for(int h=0;h<64;++h){
            Table word{};
            for(int i=0;i<n;++i)word[i]=lane[i][h];
            transpose(word);
            for(int i=0;i<64;++i)columns[(64*h+i)*Width+j]=word[i];
        }
    }
}

// Each array row is a set of assignments at a given ordinary-sign mistake count.
extern "C" int advance(W *sets,const W *columns,int n,int y,const U *code,U *freq){
    if(n<0 || n>=32 || code[0]>4)return 1;
    for(U a=0;a<code[0];++a)if(code[3+a]>=4096)return 2;
    std::array<W,Width> err;
    for(int law=0;law<2;law++){
        for(int j=0;j<Width;++j){
            W gates[4]{};
            for(U h=0;h<code[0];++h)gates[h]=columns[code[3+h]*Width+j];
            W ordinary=compose(gates,code[0],code[law+1]);
            err[j]=y?~ordinary:ordinary;
        }
        W *bank=sets+law*Rows*Width;
        for(int e=n+1;e>=0;--e){
            W *dst=bank+e*Width;
            int size=0;
            for(int j=0;j<Width;++j){
                W extra=e>0?dst[j-Width]:W(0);
                W row=(dst[j]&~err[j])|(extra&err[j]);
                dst[j]=row;
                size+=__builtin_popcountll(row);
            }
            freq[law*Rows+e]=size;
        }
    }
    return 0;
}

extern "C" int overlap(const W* sets,const W *columns,int depth,const U *masks,U *out) {
    if(depth<6 || depth>=16)return 1;
    for(int idx=0;idx<256;++idx){
        if(masks[idx]>=4096)return 2;
        const W *target=columns+masks[idx]*Width;
        for(int law=0;law<2;++law)for(int e=0;e<=depth;++e){
            const W *bucket=sets+(law*Rows+e)*Width;
            int count=0;
            for(int j=0;j<Width;++j) count+=__builtin_popcountll(target[j]&bucket[j]);
            out[(idx*2+law)*(depth+1)+e]=count;
        }
    }
    return 0;
}

// Convert random within-bucket offsets into assignment indices without sorting.
extern "C" int ranks(const W *sets,int n,const U *spec,U *result){
    std::array<U,Width> ends;
    if(n<0 || n>1024)return 1;
    int last=-1;
    for(int j=0;j<n;++j){
        U row=spec[j*2],offset=spec[j*2+1];
        if(row>=2*Rows)return 2;
        const W *bucket=sets+row*Width;
        if(int(row)!=last){
            U total=0;
            for(int k=0;k<Width;++k)ends[k]=(total+=__builtin_popcountll(bucket[k]));
            last=int(row);
        }
        auto it=std::upper_bound(ends.begin(),ends.end(),offset);
        if(it==ends.end())return 3;
        auto k=it-ends.begin();
        if(k)offset-=ends[k-1];
        W bits=bucket[k];
        for(U i=0;i<offset;++i)bits&=bits-1;
        result[j]=64*k+__builtin_ctzll(bits);
    }
    return 0;
}
