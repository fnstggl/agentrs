// Check the one-register grammar. A bit is one of 16 independent orders.
#include <array>
#include <algorithm>
#include <cstdint>

namespace {
using Bits = std::array<uint16_t,8>;
using Flags = std::array<Bits,12>;
constexpr int spans = 12*11*10*9;
constexpr int arms = 24+2*12*11;

Bits operator&(Bits x,const Bits& y) {
    for (int i=0;i<8;++i) x[i] &= y[i];
    return x;
}
Bits operator|(Bits x,const Bits& y) {
    for (int i=0;i<8;++i) x[i] |= y[i];
    return x;
}
Bits operator^(Bits x,const Bits& y) {
    for (int i=0;i<8;++i) x[i] ^= y[i];
    return x;
}
Bits operator~(Bits x) {
    for (auto& a:x) a=~a;
    return x;
}
int total(const Bits& bits) {
    int v=0;
    for (uint16_t b:bits) v+=__builtin_popcount(b);
    return v;
}
Bits cell(const Bits& set,const Bits& clear) {
    Bits bits{};
    for (int i=1;i<8;++i) {
        bits[i] = (bits[i-1]&~clear[i-1])|set[i-1];
    }
    return bits;
}
Bits lag(const Bits& x,int delta) {
    Bits z{};
    for (int t=0;t<8;++t) if (t+delta>=0 && t+delta<8) z[t]=x[t+delta];
    return z;
}
struct Data {
    Flags flag{};
    Bits target{};
    Data(const uint16_t* x,const uint8_t* y,int flip) {
        for (int t=0;t<8;++t) for (int j=0;j<16;++j) {
            target[t]|=int(y[8*j+t]^flip)<<j;
            for (int f=0;f<12;++f) flag[f][t]|=((x[8*j+t]>>f)&1)<<j;
        }
    }
};
struct Span {
    int a,b,c,d;
    Bits open(const Flags& x) const {return x[a]&~x[b];}
    Bits close(const Flags& x) const {return x[c]&~x[d];}
};
std::array<Span,spans> roles() {
    std::array<Span,spans> z{};
    int n=0;
    for(int i=0;i<12;++i) for(int j=0;j<12;++j) if(j!=i)
    for(int k=0;k<12;++k) if(k!=i&&k!=j)
    for(int l=0;l<12;++l) if(l!=i&&l!=j&&l!=k) z[n++]={i,j,k,l};
    return z;
}
const std::array<Span,spans> role = roles();
using Candidates = std::array<Bits,arms>;
Candidates bank(const Flags& x) {
    Candidates z;
    int n=0;
    for(int f=0;f<12;++f) z[n++]=x[f];
    for(int f=0;f<12;++f) z[n++]=~x[f];
    for(int i=0;i<12;++i) for(int j=0;j<12;++j) if(i!=j) z[n++]=x[i]&~x[j];
    for(int i=0;i<132;++i) z[n++]=~z[24+i];
    return z;
}
struct Parent {
    Bits read,open,close,active,marks;
    Parent(const Data& d,int g,int i):read(d.flag[g]),open(role[i].open(d.flag)),
        close(role[i].close(d.flag)),active(cell(open,close)),marks(read&active) {}
    Bits edit(int loc,const Bits& factor) const {
        if(loc==0) return marks&factor;
        if(loc==1) return read&cell(open&factor,close);
        return read&cell(open,close|factor);
    }
    int descriptors(const Bits& truth,float *v) const {
        Bits e = marks^truth;
        Bits hidden = active&~read;
        Bits rise = open&~active;
        Bits fall = close&active&~open;
        auto p=v;
        auto emit = [&p](const Bits& b){ *p++=float(total(b))/128; };
        for (Bits x : {read,open,close,active,marks,e,hidden,rise,fall,
                       active&open,active&~close,open&close}) emit(x);
        for (Bits x : {open,close,active,read,rise,fall}) {
            for (int delta : {0,1,-1,2}) {
                emit(x & lag(truth,delta));
                emit(x & lag(e,delta));
            }
            emit(x & lag(hidden,-1));
        }
        for (Bits label : {truth,e}) {
            emit(label & cell(open|close,read));
            emit(label & cell(active,open|close));
            emit(label & cell(open,read|close));
            emit(label & cell(open&read,close));
            emit(label & lag(fall,-1));
            emit(label & lag(read,-1));
            emit(label & lag(open&~read,-1));
        }
        return p-v;
    }
};
}

// Emit all compatible parents in stable ascending order of count error.
extern "C" int value_parents(const uint16_t* x,const uint8_t* y,int32_t *indices) {
    Data d(x,y,y[0]);
    Bits live[spans];
    int ids[spans], m=0;
    for (int i=0;i<spans;++i) {
        live[i]=cell(role[i].open(d.flag),role[i].close(d.flag));
        if ((live[i]&d.target)==d.target) ids[m++]=i;
    }
    int offsets[129]{};
    uint8_t loss[spans*12];
    int n=0;
    for (int gate=0;gate<12;++gate) {
        if ((d.flag[gate]&d.target)!=d.target) continue;
        for (int j=0;j<m;++j) {
            int error=total((d.flag[gate]&live[ids[j]])^d.target);
            ++offsets[error];
            loss[n++]=error;
        }
    }
    int k=0;
    for (int& value:offsets) {
        int v=value;
        value=k;
        k+=v;
    }
    int q=0;
    for (int gate=0;gate<12;++gate) {
        if ((d.flag[gate]&d.target)!=d.target) continue;
        for (int j=0;j<m;++j) indices[offsets[loss[q++]]++]=gate*spans+ids[j];
    }
    return n;
}

// Only the first 16 orders enter the winner selection and feature functions.
// row major outputs: feature values, (id,error,old error) per edit, ties.
extern "C" int value_fit(const uint16_t* x,const uint8_t* y,const int32_t* rows,int n,
                         float* features,int64_t* selected,int32_t* ties,int64_t* last) {
    Data d(x,y,y[0]);
    Candidates options=bank(d.flag);
    for(int i=0;i<n;++i) {
        int gate=rows[i]/spans,entry=rows[i]%spans;
        if(rows[i]<0 || gate>=12) return 1;
        Parent p(d,gate,entry);
        if ((p.marks&d.target)!=d.target || p.descriptors(d.target,features+80*i)!=80) return 2;
        int base=total(p.marks^d.target);
        for(int loc=0;loc<3;++loc) {
            int choice=-1,best=base,count=1,tail=-1;
            for (int j=0;j<arms;++j) {
                int e=total(d.target^p.edit(loc,options[j]));
                if(e<=best) tail=j;
                if(e<best) { best=e; choice=j; count=1; }
                else if(e==best) ++count;
            }
            *selected++=choice;
            *selected++=best;
            *selected++=base;
            *ties++=count;
            *last++=tail;
        }
    }
    return 0;
}

// Independent suffix scoring entry point with frozen choices.
extern "C" int value_score(const uint16_t* x,const uint8_t* y,int flip,
                           const int32_t* rows,int n,const int64_t* selected,
                           int32_t* labels,int32_t* unedited) {
    Data d(x,y,flip);
    Candidates options=bank(d.flag);
    for(int i=0;i<n;++i) {
        if(rows[i]<0 || rows[i]>=spans*12) return 1;
        Parent p(d,rows[i]/spans,rows[i]%spans);
        unedited[i]=total(d.target^p.marks);
        for(int loc=0;loc<3;++loc) {
            auto j=selected[(i*3+loc)*3];
            if(j < -1 || j>=arms) return 2;
            Bits out=j<0?p.marks:p.edit(loc,options[j]);
            if ((out&p.marks)!=out) return 3;
            *labels++=total(d.target^out);
        }
    }
    return 0;
}
