// Reuse the reviewer's independent window pricing. Maintain sets by bit masks.
#include "read_exchange.cpp"
namespace {
struct Members {
    unsigned group[4]{};
    const int* values;
    int link(int point,unsigned bits)const{
        int gain=0;
        while(bits){
            gain+=values[24*point+__builtin_ctz(bits)];
            bits&=bits-1;
        }
        return gain;
    }
    int price(const Model& z){
        int total=0;
        for(int i=0;i<24;++i){
            auto& mask=group[z[i]];
            total+=link(i,mask);
            mask|=1u<<i;
        }
        return total;
    }
    int delta(int a,int b,const Model&m)const{
        unsigned left=group[m[a]]^(1u<<a),right=group[m[b]]^(1u<<b);
        return link(a,right)+link(b,left)-link(a,left)-link(b,right);
    }
    void move(int a,int b,Model&m){
        unsigned bits=(1u<<a)|(1u<<b);
        group[m[a]]^=bits;
        group[m[b]]^=bits;
        std::swap(m[a],m[b]);
    }
};
}

extern "C" void verify_guided(int n,int count,int end,int seed,int alone,
              const U*x,const U*y,const int*values,U*out,int*high,std::uint64_t*stats){
    Reconstruct context{std::mt19937(seed),stats,n,{},{}};
    for(int t=0;t<8*n;t++)context.names[t]=x[t]/4;
    for(int j=0;j<2*count;j++){
        if(!alone && j%count==0){
            for(int u=0;u<n;u++){
                context.question[u]={&context.names[8*u],prices(window_code(x+8*u),j>=count),y[u]};
            }
        }
        context.g.seed(seed+2909*j);
        auto current=context.reset(),best=current;
        Members v{{},values};
        auto evaluate=[&](const Model&m,int score){
            if(alone)return score;
            for(int t=0;t<n;t++){
                const auto& row=context.question[t];
                score+=8192*int(row.observed==row.bill(m));
            }
            return score;
        };
        int weight=v.price(current);
        int last=evaluate(current,weight);
        int top=last;
        stats[0]+=end;
        for(int t=1;t<end;t++){
            int a=context.at(24),b=context.at(23);
            if(b>=a)++b;
            double u=context.real();
            if(current[a]==current[b]){
                stats[1]++;
                continue;
            }
            int changed=weight+v.delta(a,b,current);
            auto next=current;
            std::swap(next[a],next[b]);
            int score=evaluate(next,changed);
            if(score>top){
                top=score;
                best=next;
                ++stats[2];
            }
            if(score<last){
                double temp=8192.*(j%2==0?1.05:1.6)*std::exp(-3.6*t/end);
                if(u>=std::exp((score-last)/temp))continue;
            }
            v.move(a,b,current);
            last=score;
            weight=changed;
            ++stats[3];
        }
        high[j]=top;
        std::copy(best.begin(),best.end(),out+24*j);
    }
}
