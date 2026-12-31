// Verification by a separate parent-pointer or object-label representation.
#include <cstdint>
using U=std::uint32_t;
using B=std::uint8_t;

template<bool rule> inline int read(int mode,const U *word,const U *terms,const B *gate){
    int ink[4]{};
    int anchor[4]={0,1,2,3};
    for(int n=0;n<13;++n){
        U code=word[n];
        if(code<8){
            int i=code/2;
            for(int q=0;q<4;++q){
                bool receives=mode==3?anchor[q]==anchor[i]:(mode==2 && anchor[q]==i);
                if(q==i || receives)ink[q]=code&1;
            }
            if(mode==2)anchor[i]=i;
        }else if(code<12){
            return ink[code-8];
        }else if(code<16 || code>65551){
            return -1;
        }else if(mode!=1){
            int i=(code/4)&3,j=code&3;
            ink[i]=ink[j];
            if(mode==0) continue;
            U x=(code-16)>>4;
            bool join=false;
            if constexpr(rule){
                for(int h=0;h<4;h++){
                    U pos=terms[h]&4095;
                    U absent=(terms[h]>>12)^pos;
                    join|=((pos&~x)==0 && (absent&x)==0);
                }
            }else join=bool(gate[x]);
            if(mode==2)anchor[i]=join?j:i;
            else if(join)anchor[i]=anchor[j];
            else {
                // The destination alone discards its previous object label.
                U used=0;
                for(int q=0;q<4;q++)if(i!=q)used|=1u<<anchor[q];
                anchor[i]=__builtin_ctz(15u^used);
            }
        }
    }
    return -1;
}

extern "C" int replay(int kind,int rows,int width,const U *bank,const U *draws,
                       const U *words,U *ones){
    if(kind!=2 && kind!=3)return 1;
    for(int j=0;j<rows;j++){
        int hits=0;
        for(int k=0;k<width;k++){
            U id=draws[j*width+k];
            if(id>=1247400)return 2;
            int v=read<true>(kind,words+j*13,bank+id*4,nullptr);
            if(v<0)return 3;
            hits+=v;
        }
        ones[j]=hits;
    }
    return 0;
}

extern "C" int action(int kind,int n,const U *words,const B *gate,B *out){
    if(kind<0 || kind>3)return 1;
    for(int j=0;j<n;j++){
        int v=read<false>(kind,words+13*j,nullptr,gate);
        if(v<0)return 2;
        out[j]=v;
    }
    return 0;
}
