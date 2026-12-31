// Independent motion with adjacency masks. Caller checks every shape and code.
#include <cstdint>
using I=std::int8_t;
extern "C" void stage(int n,int words,const I *table,const I *masks,const I *q,I *z){
    int shift[8][6]={};
    for(int i=0;i<6;++i) for(int j=1;j<8;++j)shift[j][i]=table[7*i+j-1];
    for(int k=0;k<n;++k){
        int adj[3][6]={};
        for(int i=0;i<6;++i)for(int j=i+1;j<6;++j){
            int code=*masks++;
            adj[code][i]|=1<<j;
            adj[code][j]|=1<<i;
        }
        for(int s=0;s<words;++s){
            int site[6]={0,2,4,6,8,10};
            bool locked[6]={};
            const I *word=q+6*s;
            for(int tick=0;tick<5;++tick){
                int next[6];
                unsigned occupied[13]={};
                for(int i=0;i<6;++i){
                    next[i]=(site[i]+13+(locked[i]?0:shift[word[tick]][i]))%13;
                    occupied[next[i]]|=1u<<i;
                }
                for(int i=0;i<6;++i){
                    unsigned seen=occupied[next[i]];
                    if(!(seen&adj[1][i]))site[i]=next[i];
                    locked[i]=(!locked[i] && (seen&adj[2][i]));
                }
            }
            int result=0;
            for(int p:site)result+=(p+13-word[5])%13<4;
            *z++=I(result);
        }
    }
}
