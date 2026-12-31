// Population inner products of generic register programs. No observed examples.
#include <array>
namespace {
struct Joint {
    double p=0,a=0,b=0,ab=0,same=0;
    void add(const Joint& x,bool u,bool v) {
        p+=.1*x.p;
        a+=.1*(u?x.p:x.a);
        b+=.1*(v?x.p:x.b);
        ab+=.1*(u?(v?x.p:x.b):(v?x.a:x.ab));
        same+=.1*(u&&v?x.p:(u||v?0:x.same));
    }
};
int gate(int r,int m,int a,int j){
    if(!(m>>j&1)) return 0;
    int h=a==10?0:a==j?1:2;
    return (r>>h&1)+2*(r>>(h+3)&1);
}
}
extern "C" double interaction(int r,int s,int u,int v,int low,int high) {
    if(r<0||s<0||r>=64||s>=64||u<0||v<0||u>=1024||v>=1024||low<1||low>high||high>18) return -1;
    std::array<Joint,121> current{};
    current[120].p=1;
    double ans=0;
    for(int step=1;step<=high;step++) {
        std::array<Joint,121> next{};
        for(int i=0;i<121;i++) if(current[i].p>0) {
            int a=i/11,b=i%11;
            for(int j=0;j<10;j++) {
                int x=gate(r,u,a,j),y=gate(s,v,b,j);
                next[(x&1?j:a)*11+(y&1?j:b)].add(current[i],x&2,y&2);
            }
        }
        if(step>=low) for(auto t:next) ans+=t.ab+t.same;
        current=next;
    }
    return ans/(4*(high-low+1));
}
