// For each proposed geometry evaluate every binary palette directly.
// The Python reader supplies paid words, synthetic words and their prices.
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
namespace {
struct Dist {
    int key[256][256];
    Dist(){
        for(int q=0;q<256;q++) for(int p=0;p<256;p++){
            const int i=q%16-p%16,j=q/16-p/16;
            key[q][p]=256*(i*i+j*j)+p;
        }
    }
};
const Dist distance{};
struct Render {
    int nearest[256];
    const int *points;
    int credit;
    Render(const int *proposal):points(proposal+1),credit(proposal[0]*256){
        for(int x=0;x<256;x++){
            auto d=distance.key[x];
            int i=0;
            for(int j=1;j<8;j++) if(d[points[j]]<d[points[i]]) i=j;
            nearest[x]=i;
        }
    }
    template<int K,typename Visit>
    void observe(int n,const int *commands,Visit add)const{
        for(int r=0;r<n;r+=K){
            int state=0;
            for(int j=r;j<r+K;j++){
                int q=commands[j];
                int g=nearest[q];
                const auto d=distance.key[q];
                if(d[points[g]]<=d[points[state]]-credit) state=g;
                add(j,state);
            }
        }
    }
};
struct Palette {
    int signs[128][8];
    Palette(){
        for(int mask=0;mask<128;mask++)for(int i=0;i<8;i++)
            signs[mask][i]=((mask*2)&(1<<i))?1:-1;
    }
};
const Palette tests{};
}
extern "C" void examine(int n,int m,int b,const int*x,const int*y,
                        const int*paths,const double*s,const int*proposals,
                        double*points,int*report){
    for(int r=0;r<b;r++){
        const Render model(proposals+9*r);
        int evidence[8]{};
        long double utility[8]{};
        model.observe<4>(n,x,[&](int tick,int handle){
            evidence[handle]+=y[tick]?1:-1;
        });
        model.observe<12>(m,paths,[&](int tick,int handle){
            utility[handle]+=s[tick];
        });
        double mass[8];
        for(int j=0;j<8;j++)mass[j]=double(utility[j]);
        int margins[128];
        double values[128];
        // Absolute agreement and sign are separate, including the zero case.
        for(int palette=0;palette<128;palette++){
            double alignment=0;
            int margin=0;
            for(int j=0;j<8;j++){
                const int sign=tests.signs[palette][j];
                margin+=evidence[j]*sign;
                alignment+=mass[j]*sign;
            }
            margins[palette]=margin;
            values[palette]=margin<0?-alignment:alignment;
        }
        int best=0;
        for(int p=1;p<128;p++)if(values[p]>values[best]+1.e-10)best=p;
        int ties=0;
        for(double v:values)ties+=std::abs(v-values[best])<=1.e-10;
        points[r]=values[best];
        report[3*r]=best;
        report[3*r+1]=margins[best];
        report[3*r+2]=ties;
    }
}
