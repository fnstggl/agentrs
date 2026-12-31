// Independent exact enumeration. Explicit arrays hold the nine symbols and the test.
// The two starts index a finite transition on previous and current records.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>
using U=uint8_t;
using L=uint64_t;
using Spec=std::array<U,10>;
using RNG=std::mt19937;
using Script=std::array<U,50>;
constexpr int P=10077696,F=1953125;
namespace {
struct Blocks {
    U map[2][2][30][16];
    int start;
    explicit Blocks(const U* data):start(data[0]){
        for(int page=0;page<2;page++){
            auto a=data+25*page+1;
            int f=0;
            for(int col=0;col<6;col++)for(int backup=0;backup<6;backup++){
                if(col==backup)continue;
                for(int curr=0;curr<4;curr++)for(int prev=0;prev<4;prev++){
                    int next=a[4*col+curr],second=a[4*backup+curr];
                    const int at=4*prev+curr;
                    map[page][0][f][at]=4*curr+(next==curr?second:next);
                    map[page][1][f][at]=4*curr+(next==prev?second:next);
                }
                f++;
            }
        }
    }
    inline int outcome(const Spec &w)const{
        int a=start,b=(a+1)%4;
        for(auto &page:map){
            a*=5;b*=5;
            for(int j=1;j<10;j++){
                auto column=page[w[0]][w[j]];
                a=column[a];b=column[b];
            }
            a%=4;b%=4;
        }
        return 4*a+b;
    }
};

void unit(U* a){for(int j=1;j<25;j++)a[j]=((j-1)%4);}

void directed(U*dest,RNG&r){
    int s[]={0,1,2,3};
    std::shuffle(s,s+4,r);
    *dest++=r()%4;
    auto bias=r()%5;
    for(int j=0;j<6;j++,dest+=4){
        int edge=r()%8<bias?0:r()%4;
        dest[s[0]]=s[1+edge%2];dest[s[1]]=s[2+edge/2];
        dest[s[2]]=s[3];dest[s[3]]=s[0];
    }
}

void joint(U* page,RNG&r,const Spec &basis){
    const int kind=r()%8;
    page[0]=r()%4;
    int pos=1+r()%9;
    int a=basis[pos]/5,b=basis[std::max(1,pos-1)]/5;
    U* fields=page+1;
    for(int col=0;col<6;col++){
        U* val=fields+4*col;
        for(int i=0;i<4;i++)val[i]=i;
        bool shuffle=(kind==1||kind==7);
        if(shuffle||kind==2||(kind==3&&a!=col)){
            while(true){
                std::shuffle(val,val+4,r);
                if(shuffle || (val[0] && val[1]!=1 && val[2]!=2 && val[3]!=3))break;
            }
        }else if(kind==4 || kind==5){
            int step=r()%(kind==4?2:4);
            for(int i=0;i<4;i++)val[i]=(i+step)%4;
        }else if(kind==0)for(int i=0;i<4;i++)val[i]=r()%4;
        else if(kind==6)std::fill_n(val,4,U(r()%4));
    }
    if(kind==7){
        if(a==b)for(int i=0;i<4;i++)fields[4*a+i]=i^1;
        else for(int i=0;i<4;i++)fields[4*a+fields[4*b+i]]=i;
    }
}

bool screen(const U* page){
    unsigned arcs=0;
    bool id=true;
    for(int j=0;j<24;j++){
        int i=j%4,k=page[1+j];
        id&=(i==k);arcs|=1u<<(4*i+k);
    }
    if(id)return true;
    for(int i=0;i<4;i++)for(int k=0;k<4;k++)
        if((arcs&(1u<<(4*i+k))) && (arcs&(1u<<(4*k+i))))return false;
    return true;
}

bool selected(int n,const std::vector<Spec>&items,bool primary,const U*asked,L*trace){
    RNG r(153716111u+n-2);
    std::vector<Spec> sample;
    if(items.size()>640){
        for(int i=0;i<640;i++)sample.push_back(items[r()%items.size()]);
    }else sample=items;
    int menu=(items.size()==1)?1:1024;
    Script winner{};
    double peak=-1.;
    for(int i=0;i<menu;i++){
        Script x{};
        if(primary){
            directed(x.data(),r);
            if(r()%2)directed(x.data()+25,r);
            else unit(x.data()+25);
        }else{
            auto& w=sample[r()%sample.size()];
            joint(x.data(),r,w);
            if(r()%4)joint(x.data()+25,r,w);
            else unit(x.data()+25);
        }
        int counts[16]={};
        Blocks q(x.data());
        for(const auto &w:sample)counts[q.outcome(w)]++;
        double bits=0.;
        for(int c:counts)if(c){
            double a=double(c)/double(sample.size());
            bits-=a*std::log2(a);
        }
        if(bits>peak+1e-12){
            peak=bits;
            trace[16]=i;winner=x;
            std::copy_n(counts,16,trace);
        }
        if(i==1023 && peak==0.)menu=4096;
    }
    trace[17]=menu;trace[18]=sample.size();trace[19]=primary;trace[20]=items.size();
    return std::equal(winner.begin(),winner.end(),asked);
}

void save(int n,const std::vector<Spec>&items,bool primary,U*dest){
    RNG r(2170058u+n-2);
    bool limited=primary || items.size()>256;
    for(size_t i=0;i<(limited?256:items.size());i++){
        Spec w=items[limited?r()%items.size():i];
        if(primary){
            w[0]=r()%2;
            for(int k=1;k<=9;k++)w[k]+=r()%5;
        }
        std::copy_n(w.data(),10,dest+10*i);
    }
}
}
extern "C" int verify(const U*pages,const U*normalized,L*logs,U*bank){
    for(int i=0;i<1600;i++)if(pages[i]>=4)return -1;
    std::vector<Spec> full;
    full.resize(P);
    for(int i=0;i<P;i++){
        int k=i;
        for(int j=1;j<=9;j++,k/=6)full[i][j]=5*(k%6);
    }
    bool primary=true;
    L expanded=0,directional=0,compared=0,offered=0,projections=0;
    for(int i=2;i<32;i++){
        auto a=pages+50*i;
        auto z=logs+28*i;
        if(primary && (!screen(a)||!screen(a+25)))return 100+i;
        if(i>2){
            if(!selected(i,full,primary,a,z))return 200+i;
            offered+=z[17];projections+=z[17]*z[18];
        }
        Blocks q(a);
        compared+=full.size();
        int target=4*normalized[2*i]+normalized[2*i+1];
        auto stop=std::remove_if(full.begin(),full.end(),[&](const Spec&w){
            return q.outcome(w)!=target;
        });
        full.erase(stop,full.end());
        if(full.empty())return 300+i;
        if(primary){
            directional++;
            if(full.size()==1 || (directional>=13 && full.size()<=4)){
                std::array<Spec,4> prev;
                std::copy(full.begin(),full.end(),prev.begin());
                size_t width=full.size();
                expanded=2*width*F;
                full.resize(expanded);
                for(size_t k=0;k<width;k++)for(int v=0;v<F;v++){
                    auto w=prev[k];
                    int digit=v;
                    for(int j=9;j>0;j--,digit/=5)w[j]+=digit%5;
                    size_t index=2*(k*F+v);
                    full[index]=w;
                    w[0]=1;full[index+1]=w;
                }
                primary=false;
            }
        }
        z[21]=full.size();z[22]=primary;z[23]=expanded;
        z[24]=compared;z[25]=directional;z[26]=offered;z[27]=projections;
        save(i+1,full,primary,bank+2560*i);
    }
    return 0;
}
