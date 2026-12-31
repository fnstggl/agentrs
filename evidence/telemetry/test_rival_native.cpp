// Synthetic reference, compiled separately and never linked to the buyer.
#include "rival.cpp"
#include <iostream>
namespace {
int record(const vector<int>& edges,bool held,int n,const int* x,const int* y,int stride){
    int ones=0,zeros=0;
    for(int i=0;i<n;i++){
        int reference=0;
        for(int j=0;j<8;j++){
            int now=x[i*8+j],diff=now^reference;
            bool hit=false;
            for(int pair:edges)if((pair&diff)==pair)hit=true;
            if(hit){
                if(y[i*8+j])ones++;
                else zeros++;
            }
            if(hit||!held)reference=now;
        }
    }
    return ones*stride+zeros;
}
void check(bool ok){if(!ok)throw runtime_error("native discrepancy");}
}
int main(){
    const auto& t=tables();
    int active[6],cnt=0;
    for(int i=0;i<N;i++) {
        if(t.edge[i]<16)active[cnt++]=i;
        for(int j=0;j<65536;j++)check(t.cat[j].has(i)==((j&t.edge[i])==t.edge[i]));
    }
    check(cnt==6);
    // Every nonempty four-channel graph and every possible ordered pair
    // of four-bit frames occurs, with both clean reference policies.
    int x[256]{},y[256]{};
    for(int i=0;i<256;i++){
        x[i]=((i*i+2*i+13)^(i/7))&15;
        y[i]=((i*59+i/11)%17)<8;
    }
    int verified=0;
    for(int n:{2,8,16,32}){
        Work work;
        Tape tape(n,x,y,work);
        for(int c=1;c<64;c++)for(bool posted:{false,true}){
            Graph model{posted,{}};
            vector<int> edges;
            for(int j=0;j<6;j++)if((c>>j)&1){
                edges.push_back(t.edge[active[j]]);
                model.active.set(active[j]);
            }
            int p=record(edges,posted,n,x,y,tape.stride);
            check(tape.assess(model)==p);
            auto got=tape.at(model);
            long double total=0,a=0,b=0;
            int tp=p/tape.stride,fp=p%tape.stride;
            for(int f:{2,5,10})for(int m:{2,5,10})for(bool flip:{false,true}){
                long double q0=(flip?100-f:f)/100.L;
                long double q1=(flip?m:100-m)/100.L;
                long double likelihood=powl(q1,tp)*powl(1-q1,fp)*powl(q0,tape.ones-tp)
                                      *powl(1-q0,n*8-tape.ones-fp);
                total+=likelihood;a+=likelihood*q0;b+=likelihood*q1;
            }
            check(abs(got.score-logl(total/18.L))<1.e-11L);
            check(abs(got.low-a/total)<1.e-12L&&abs(got.high-b/total)<1.e-12L);
            verified++;
        }
    }
    int pairs=0;
    for(int u=0;u<16;u++)for(int v=0;v<16;v++){
        Work stats;
        int xx[16]{},yy[16]{};
        xx[0]=u;
        for(int j=1;j<8;j++)xx[j]=v;
        yy[0]=1;
        Tape tape(2,xx,yy,stats);
        for(int c=1;c<64;c++)for(bool posted:{false,true}){
            vector<int> e;
            Graph g{posted,{}};
            for(int j=0;j<6;j++)if((c>>j)&1){
                e.push_back(t.edge[active[j]]);
                g.active.set(active[j]);
            }
            int h=0;
            for(int p:e)if((u&p)==p)h=1;
            int delta=(!posted||h)?(u^v):v;
            int second=0;
            for(int p:e)if((delta&p)==p)second=1;
            // All repeats beyond this pair must be quiet under either rule.
            check(tape.assess(g)==h*tape.stride+second);
            pairs++;
        }
    }
    cout<<verified<<" reduced graph/history likelihoods, "<<N*65536<<" edge indicators, "
        <<pairs<<" two-frame cases\n";
}
