// Synthetic arithmetic checks for the native conditional sampler.
#include "challenge.cpp"
#include <iostream>
using namespace challenge;

static void check(bool ok) { if(!ok) throw std::runtime_error("arithmetic mismatch"); }

static int raw(const Vec& w,int req,int slot) {
    int a=0,b=0;
    for(int i=0;i<8;i++) {
        a+=(req&(1<<i))?w[i]:-w[i];
        b+=(slot&(1<<i))?w[8+i]:-w[8+i];
    }
    return b-a;
}

static int direct(const Vec& w,int law,const std::vector<int>& a,const std::vector<int>& b) {
    if(law<2) {
        int count=0;
        for(size_t i=0;i<std::min(a.size(),b.size());++i)count+=raw(w,a[i],b[i])>=0;
        return count;
    }
    int best[9][13]{};
    for(int i=1;i<=int(a.size());i++)for(int j=1;j<=int(b.size());j++) {
        bool valid=raw(w,a[i-1],b[j-1])>=0;
        if(law==2)best[i][j]=(best[i][j-1]||(valid&&(i==1||best[i-1][j-1])));
        else best[i][j]=std::max({best[i-1][j],best[i][j-1],best[i-1][j-1]+int(valid)});
    }
    if(law==2) {
        int i=int(a.size());
        while(i&&!best[i][b.size()])--i;
        return i;
    }
    return best[a.size()][b.size()];
}

int main() {
    State state(true);
    std::mt19937 rng(252237);
    for(int i=0;i<3000;i++) {
        Vec w{};
        if(i)for(int& c:w)c=int(rng()%129)-64;
        State::Goal z{};
        z.nr=7+(i%2);z.ns=7+(i%6);
        for(int& t:z.r)t=rng()%256;
        for(int& t:z.s)t=rng()%256;
        for(int law=0;law<4;law++) {
            State::Lookup lookup(law,w);
            auto a=std::vector<int>(z.r,z.r+z.nr);
            auto b=std::vector<int>(z.s,z.s+z.ns);
            check(z.eval(lookup)==direct(w,law,a,b));
        }
    }
    state.n=32;
    for(int i=0;i<32;i++) {
        auto& q=state.queries[i];
        q.size=3;q.column=i%2;q.mult={1,2,3};
        std::shuffle(q.mult.begin(),q.mult.end(),rng);
        int a=rng()%256,b=rng()%256;
        for(int j=0;j<3;j++) {
            q.pair[j]=q.column?code(rng()%256,b):code(a,rng()%256);
            for(int t=0;t<16;t++)state.direction[t][3*i+j]=signbit(q.pair[j],t);
        }
        for(int law=2;law<=3;++law)for(int h=0;h<7;++h)
            state.rule[law-2][i][h].init(law,q,i,h);
    }
    int ambiguity=0;
    for(int law=2;law<4;law++)for(int repeat=0;repeat<400;repeat++) {
        Atom x;
        for(int& c:x.w)c=int(rng()%129)-64;
        for(int i=0;i<32;i++) {
            auto& q=state.queries[i];
            std::vector<int> a,b;
            for(int j=0;j<3;j++) {
                int u=255^(q.pair[j]&255),v=q.pair[j]>>8;
                x.margin[i*3+j]=raw(x.w,u,v);
                for(int k=0;k<q.mult[j];k++){a.push_back(u);b.push_back(v);}
            }
            x.counts[i]=direct(x.w,law,a,b);
            ambiguity+=state.rule[law-2][i][x.counts[i]].either;
        }
        for(int pass=0;pass<4;pass++) {
            state.move(x,law);
            for(int i=0;i<32;i++) {
                auto& q=state.queries[i];
                check(x.counts[i]==q.eval(law,x.w));
                for(int j=0;j<3;j++)check(x.margin[i*3+j]==dot(q.pair[j],x.w));
            }
            for(int c:x.w)check(c>=-64&&c<=64);
        }
    }
    check(ambiguity>0&&state.work.rejected>0&&state.work.moves>0);
    std::cout<<"12,000 synthetic goal tallies, 102,400 conditional counts, "<<state.work.lines
             <<" line proposals, "<<ambiguity<<" ambiguous constraints\n";
}
