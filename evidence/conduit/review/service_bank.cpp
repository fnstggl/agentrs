// Reconstruct the service bank from a separate list of permitted paths.
// No dependency on producer or solver source. Input matches are sorted involutions.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
using Mask=std::uint32_t;
using Wide=std::uint64_t;
using Bits=Wide __attribute__((vector_size(32)));
struct State {
    int slot[30]={};
    int link[4]={};
};

struct Read {
    Wide state;
    Mask word(){
        state^=state<<13;
        state^=state>>7;
        state^=state<<17;
        return state>>32;
    }
    int draw(int n){return (Wide(word())*n)>>32;}
    double unit(){return (double(word())+0.5)*0x1p-32;}
    void shuffle(int *base,Mask pool){
        for(int n=0;pool;n++){
            base[n]=__builtin_ctz(pool);
            pool&=pool-1;
            std::swap(base[n],base[draw(n+1)]);
        }
    }
    void permute(int *base,Wide witness){
        shuffle(base,witness>>30);
        shuffle(base+__builtin_popcount(witness>>30),witness&((1u<<30)-1));
    }
};

extern "C" int service_bank(int n,int timing,const int *words,const int* y,
    const int *match,int found, const Wide *proof, int length, const Wide *options,
    int* bank,int* counts){
    Mask other=(1u<<30)-1;
    for(int i=0;i<found;i++)other&=~(proof[i]|(proof[i]>>30));
    Read r{0x109d3740401f3575ULL^(0x166133ULL*Wide(n))};
    int begin=5*found,lock=begin+5*(length!=0);
    int choices[16][16][15]{},num[16][16]{};
    auto allowed=[&](int a,int b){
        if(b==15)return true;
        for(int t=0;t<6;t++)if(match[6*a+t]==match[6*b+t])return false;
        return true;
    };
    for(int a=0;a<=15;a++)for(int b=0;b<=15;b++)for(int q=0;q<15;q++)
        if(allowed(q,a)&&allowed(q,b))choices[a][b][num[a][b]++]=q;

    Bits col[60]{},out{};
    for(int i=0;i<8*n;i++){
        Wide bit=Wide(1)<<(i%64);
        if(y[i]!=y[0])out[i/64]|=bit;
        for(int j=0;j<30;j++){
            if((words[i]>>j)&1)col[j][i/64]|=bit;
            if((timing==1||i%8)&&((words[i-(timing==2)]>>j)&1))
                col[j+30][i/64]|=bit;
        }
    }
    auto evaluate=[&](const State &q){
        Bits current[6],next[6],success{};
        for(int j=0;j<6;j++)current[j]=col[30+q.slot[5*j]];
        for(int d=0;d<4;d++){
            auto peer=match+6*q.link[d];
            for(int j=0;j<6;j++){
                int site=q.slot[j*5+d+1];
                next[j]=(current[j]|current[peer[j]])&col[site+(d?0:30)];
            }
            std::copy(next,next+6,current);
        }
        for(auto z:current)success|=z;
        auto e=out^success;
        int wrong=0;
        for(int j=0;j<4;j++)wrong+=__builtin_popcountll(e[j]);
        return wrong;
    };
    auto assign=[&](State &q){
        int row[5]{};
        r.permute(row,options[r.draw(length)]);
        for(int i=0;i<5;i++){
            int *start=q.slot+begin+i;
            auto ptr=std::find(start,q.slot+30,row[i]);
            if(ptr==q.slot+30)return false;
            std::iter_swap(start,ptr);
        }
        return true;
    };
    auto propose=[&](State &q){
        int mv=r.draw(100);
        if(mv<6&&length)return assign(q);
        if(mv<30){
            int j=r.draw(4);
            int low=j?q.link[j-1]:15,high=j<3?q.link[j+1]:15;
            auto z=choices[low][high];
            int count=num[low][high];
            if(!count)return false;
            int index=r.draw(count);
            index=(index+(z[index]==q.link[j]))%count;
            q.link[j]=z[index];
        }else{
            int start,width,source;
            if(!lock||mv<90-2*lock){
                start=lock;
                width=30-start;
                source=start+r.draw(width);
            }else{
                source=r.draw(30);
                start=source-source%5;
                width=5;
                if(timing==2&&source<lock){
                    width=source%5<2?2:3;
                    if(width==3)start+=2;
                }
            }
            int other=start+r.draw(width-1);
            std::swap(q.slot[source],q.slot[other+(other>=source)]);
        }
        return true;
    };
    State winners[64];
    for(int j=0;j<64;j++){
        State position;
        for(int i=0;i<found;i++)r.permute(position.slot+i*5,proof[i]);
        r.shuffle(position.slot+begin,other);
        if(length&&!assign(position))return 1;
        int last=15;
        for(int a=0;a<4;a++){
            position.link[a]=choices[last][15][r.draw(num[last][15])];
            last=position.link[a];
        }
        if(j>=2&&!r.draw(4)){
            position=winners[r.draw(j)];
            for(int a=0;a<4;a++)if(!propose(position))return 2;
        }
        int best=evaluate(position),current=best;
        winners[j]=position;
        double temp=(.6+1.2*r.unit())*std::sqrt(n/16.);
        double factor=std::pow(.06/temp,1./8192.);
        for(int i=0;i<8192&&best;i++){
            counts[0]++;
            State trial=position;
            if(!propose(trial))return 3;
            int v=evaluate(trial);
            if(v<=current || r.unit()<std::exp((current-v)/temp)){
                counts[1]++;
                position=trial;
                current=v;
                if(v<best){counts[2]++;best=v;winners[j]=position;}
            }
            temp*=factor;
        }
        // Name the first junctions in merge order. Later labels are fixed
        // by the one track missing from the predecessor pair.
        int previous[6]{};
        State &q=winners[j];
        for(int h=0;h<4;h++){
            auto peer=match+6*q.link[h];
            int labels[6]{},label=0;
            for(int lane=0;lane<6;lane++)if(lane<peer[lane]){
                int other=peer[lane];
                if(other>=6)return 4;
                int t=h?(5-previous[lane]-previous[other])%3:label++;
                labels[lane]=labels[other]=t;
            }
            for(int lane=0;lane<6;lane++){
                int second=int(lane>peer[lane]);
                int slot=labels[lane];
                int from=previous[lane];
                int k=h?6*h+2*from+((slot-from+3)%3):
                        2*((slot-second+3)%3)+second;
                bank[k]=q.slot[lane*5+h];
                if(h==3)bank[24+2*slot+second]=q.slot[lane*5+4];
            }
            std::copy(labels,labels+6,previous);
        }
        bank[30]=best;
        bank+=31;
    }
    return 0;
}
