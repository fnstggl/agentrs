// Exhaustive joint-mask audit. Only local calculations on validated arrays.
#include <vector>
#include <array>
#include <cstdint>
#include <algorithm>
#include <cmath>
#include <utility>
using namespace std;
using word=const uint8_t*;
using u32=uint32_t;
constexpr int D=1<<20;
struct Piece {int value; int bits;};
struct Row {int index,count;};
static vector<Piece> tiles;
static vector<Row> spans;
static vector<int> tally;
static int route(int t,int variant){
    int x=t>>1;
    return (variant && x && (t%2)) ? 1+x%3:x;
}
// Each assignment has one possible minimum local mask. Remove strict
// supersets and duplicates by sorting on number of enabled entries.
static vector<int> minterms(word w,int variant){
    int clamp=0,constrained=0;
    int columns[10],amount=0;
    for(int p=1;p<=w[0];p++){
        int t=w[p];
        if(t<8){
            int b=1<<route(t,variant);
            if(t&1) clamp|=b;
            else constrained|=b;
        } else columns[amount++]=t-8;
    }
    if(clamp&constrained) return {};
    vector<int> masks;
    for(int assignment=0;assignment<16;assignment++){
        if((assignment&clamp)!=clamp || (assignment&constrained)) continue;
        int mask=0;
        for(int j=0;j<amount;j++){
            int t=columns[j], a=(t>>2)&3, b=t&3;
            int code=2*((assignment>>a)&1)+((assignment>>b)&1);
            mask|=1<<(4*(t>>4)+code);
        }
        masks.push_back(mask);
    }
    sort(masks.begin(),masks.end(),[](int x,int y){
        return __builtin_popcount(x)<__builtin_popcount(y);});
    vector<int> keep;
    for(int m:masks) {
        bool valid=true;
        for(int k:keep) if((m|k)==m){valid=false;break;}
        if(valid)keep.push_back(m);
    }
    return keep;
}
// Explore every nonempty subset of assignment witnesses directly. A
// positive multiplicity is added for odd cardinality and a negative for even.
extern "C" int setup_global(int n,word w,int64_t* counts){
    vector<int> marks(D,-1),charge(D);
    vector<int> touched;
    vector<int> label(1<<16);
    tiles.clear();tiles.reserve(12000000);spans.clear();
    tally.assign(2*D,0);
    for(int j=0;j<2*n;j++){
        bool shifted=j>=n;
        word x=w+11*(j%n);
        if(shifted && none_of(x+1,x+1+x[0],[](int a){return a<8 && a>=3 && a%2;})) {
            spans.push_back(spans[j-n]);continue;
        }
        auto req=minterms(x,shifted);
        counts[0]+=16;counts[1]+=req.size();
        touched.clear();
        for(int s=1;s<(1<<req.size());s++){
            int m=label[s&(s-1)]|req[__builtin_ctz(s)];
            label[s]=m;
            if(marks[m]!=j){
                marks[m]=j;charge[m]=0;touched.push_back(m);
            }
            charge[m]+=__builtin_parity(s)?1:-1;
        }
        int first=tiles.size();
        for(int m:touched) if(charge[m]) tiles.push_back({charge[m],m});
        spans.push_back({first,int(tiles.size())-first});
    }
    counts[2]=tiles.size();
    int role=0;
    for(auto t:spans){
        int shift=(role++>=n)?D:0;
        counts[3]+=t.count;
        counts[4]=max(counts[4],int64_t(t.count));
        for(int m=t.index;m<t.index+t.count;m++) tally[shift+tiles[m].bits]+=tiles[m].value;
    }
    for(int b=D/2;b;b/=2)for(int start=0;start<2*D;start+=2*b)
        for(int k=start;k<start+b;k++) tally[k+b]+=tally[k];
    for(auto t:tally) if(t<0||t>n) return 1;
    return 0;
}
// Evaluate a list of programs directly from the viable position vectors,
// without conjunction polynomials or subset summation.
extern "C" void render_global(int n,word w,int m,const int* ids,uint8_t* out){
    vector<uint16_t> masks(88*m),live(m);
    for(int t=0;t<88;t++)for(int i=0;i<m;i++){
        int id=ids[i];
        int endpoint=t>=8?(t-8)%16:0;
        int a=t>=8?endpoint/4:route(t,id>=D);
        int b=endpoint%4;
        int table=t>=8?((id>>(4*((t-8)/16)))&15):(t&1?12:3);
        for(int q=0;q<16;q++){
            int pair=((q>>(3-a)&1)<<1)+(q>>(3-b)&1);
            if(table>>pair&1) masks[t*m+i]|=1<<q;
        }
    }
    for(int i=0;i<n;i++,w+=11,out+=m){
        fill(live.begin(),live.end(),65535);
        for(int t=1;t<=w[0];t++) {
            auto row=&masks[w[t]*m];
            for(int j=0;j<m;j++)live[j]&=row[j];
        }
        for(int j=0;j<m;j++) out[j]=bool(live[j]);
    }
}
extern "C" int score_global(int n,word w,u32 labels,int g,const double* goal,const double* head,
                            double square,double* risk){
    if(g*2!=int(spans.size())||n<2||n>32) return -1;
    int best=0;
    double all=0;
    for(int i=0;i<g;i++)all+=goal[i];
    vector<double> per(D);
    vector<u32> hit(D);
    for(int shift:{0,1}){
        fill(per.begin(),per.end(),0.);
        fill(hit.begin(),hit.end(),0);
        for(int t=0;t<n;t++){
            auto rule=minterms(w+11*t,shift);
            for(int mask:rule)hit[mask]|=u32(1)<<t;
        }
        for(int i=0;i<g;i++){
            Row seg=spans[g*shift+i];
            double y=goal[i];
            for(int j=seg.index;j<seg.index+seg.count;j++){
                Piece v=tiles[j];per[v.bits]+=y*v.value;
            }
        }
        for(int step=D/2;step;step/=2)for(int j=0;j<D;j+=step*2)for(int a=j;a<j+step;a++){
            per[a+step]+=per[a];hit[a+step]|=hit[a];
        }
        for(int j=0;j<D;j++){
            int id=shift*D+j;
            int key=(n+1)*__builtin_popcount(hit[j])+__builtin_popcount(labels&hit[j]);
            double neg=head[2*key],pos=head[2*key+1];
            double e0=neg*(neg*(g-tally[id])-2*(all-per[j]));
            double e1=pos*(pos*tally[id]-2*per[j]);
            risk[id]=square+(e0+e1)/g;
            if(risk[id]+1e-12<risk[best]) best=id;
        }
    }
    return best;
}

extern "C" void hamming_global(int n,int d,const uint64_t* x,int* out){
    for(int i=0;i<n;i++)for(int j=0;j<=i;j++){
        int differing=0;
        for(int b=0;b<d;b++)
            differing+=__builtin_popcountll(x[i*d+b]^x[j*d+b]);
        out[n*i+j]=out[n*j+i]=differing;
    }
}
