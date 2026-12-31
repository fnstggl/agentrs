// Offline public script design with no device observations.
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <iostream>
#include <random>

namespace {
using Key=std::uint32_t;
using Word=std::array<int,32>;
Key seen[16384],tag[16384],trial;
int dest[49][49];

template<bool toggle>
int score(const Word &word){
    ++trial;
    int duplicate=0;
    for(int a=2;a<=48;a++)if(a!=7){
        for(int b=2;b<=48;b++)if(a!=b&&b!=7){
            int jumps[4]={7,1,a,b};
            int p=0;
            std::uint64_t occupied=1;
            Key key=0;
            for(int i:word){
                p=dest[p][jumps[i]];
                key=key*2+Key((occupied>>p)&1);
                auto mask=std::uint64_t{1}<<p;
                if(toggle)occupied^=mask;
                else occupied|=mask;
            }
            int j=(key*0x9e3779b1U)>>18;
            while(tag[j]==trial&&seen[j]!=key)j=(j+1)&16383;
            if(tag[j]==trial)duplicate++;
            seen[j]=key;
            tag[j]=trial;
        }
    }
    return duplicate;
}

template<bool toggle> void search(){
    unsigned seed=91584+toggle;
    std::mt19937 rng(seed);
    int record=2071;
    Key start=trial;
    auto then=std::clock();
    for(int r=0;r<24&&record;r++){
        Word x;
        for(int &i:x)i=rng()%4;
        int loss=2071;
        for(int s=0;s<2500&&record;s++){
            Word y=x;
            int t=rng()%10;
            int i=rng()%32,j=rng()%32;
            if(t<2)std::swap(y[i],y[j]);
            else if(t<3)std::reverse(y.begin()+std::min(i,j),y.begin()+std::max(i,j)+1);
            else {
                y[i]=(y[i]+1+rng()%3)%4;
                if(t==3)y[j]=rng()%4;
            }
            int v=score<toggle>(y);
            if(v<record){
                record=v;
                std::cout<<2+toggle<<' '<<seed<<' '<<trial-start<<' '<<record<<' ';
                for(int move:y)std::cout<<"XYAB"[move];
                std::cout<<' '<<double(std::clock()-then)/CLOCKS_PER_SEC<<std::endl;
            }
            double temp=std::exp(2.3-5.*s/2500);
            if(v<=loss||std::exp((loss-v)/temp)>(rng()+.5)/4294967296.){
                x=y;
                loss=v;
            }
        }
    }
    std::cout<<"end "<<2+toggle<<' '<<trial-start<<' '<<double(std::clock()-then)/CLOCKS_PER_SEC<<std::endl;
}
}

int main(){
    for(int i=0;i<49;i++)for(int j=0;j<49;j++)
        dest[i][j]=7*((i/7+j/7)%7)+(i%7+j%7)%7;
    search<false>();
    search<true>();
}
