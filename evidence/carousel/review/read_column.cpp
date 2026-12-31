// Counterfactual population for a single unknown response column. No inference or search.
#include <cstdint>
#include <algorithm>
using U=std::uint8_t;
using I=std::int8_t;
extern "C" void columns(int law,int unknown,const I* base,const I* variants,
                        int count,int ticks,const U* words,U* dst) {
    int steps[8][6]{};
    for(int slot=0;slot<6;++slot)
        for(int cmd=1;cmd<8;++cmd) steps[cmd][slot]=base[slot*7+cmd-1];
    for(int i=0;i<729;++i){
        std::copy_n(variants+i*6,6,steps[unknown]);
        for(int row=0;row<count;++row){
            auto w=words+row*(ticks+1);
            int pos[6]={0,2,4,6,8,10};
            bool held[6]={};
            for(int t=0;t<ticks;++t){
                const int* change=steps[w[t]];
                int next[6];
                int arrivals[13]={};
                for(int z=0;z<6;++z) {
                    next[z]=(pos[z]+(held[z]?0:change[z])+13)%13;
                    ++arrivals[next[z]];
                }
                for(int z=0;z<6;++z){
                    bool alone=arrivals[next[z]]==1;
                    if(law!=1 || alone) pos[z]=next[z];
                    held[z]=(law==2 && !alone && !held[z]);
                }
            }
            int total=0;
            for(int z:pos) total+=((z+13-w[ticks])%13 < 4);
            dst[i*count+row]=U(total);
        }
    }
}
