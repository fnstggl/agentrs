// Reuse the exact cold likelihood. A fixed proposal prior steers repeated edits.
#include "pool.cpp"
namespace {
template<int m>
void walk(const Tape& t,Rand& u,const Model& start,int length,int num,const int* actions,
          const double* preference,int* result,int* trace,double* log){
    Model a=start;
    Stats total;
    array<Stats,32> old{},next{};
    int accepted=0,work=t.n;
    for(int j=0;j<t.n;j++) total+=(old[j]=t.order<m>(a,j));
    double score=t.loss(total);
    Winner best;
    best.observe(a,score,0);
    for(int i=1;i<=length;i++){
        int id=u(num);
        bool focus=u(2);
        for(int l=1;l<16;l++){
            int q=u(num);
            if(focus && preference[q]>preference[id]) id=q;
        }
        int kind=u(4);
        Model b=a;
        auto edit=actions+4*id;
        int p=edit[0],j=edit[1],k=edit[2],d=edit[3];
        auto row=b.data()+1+10*p;
        if(kind!=1) std::swap(row[j],row[k]);
        if(kind!=0){
            if(d<2) row[j+5]=1+(row[j+5]+d)%3;
            else{
                int& h=b[81+j];
                int q=((h-j+5)%5+d-2)%4;
                h=(j+1+q)%5;
                p=8;
            }
        }
        unsigned mask=t.touched[p];
        work+=__builtin_popcount(mask);
        Stats proposal=total;
        for(unsigned left=mask;left;left&=left-1){
            int j=__builtin_ctz(left);
            next[j]=t.order<m>(b,j);
            proposal+=next[j]-old[j];
        }
        double loss=t.loss(proposal);
        double temp=(t.n/16.)*4.5*std::exp(-3.5*i/length)+.1;
        double chance=u.unit();
        bool accept=loss<=score || chance<std::exp((score-loss)/temp);
        if(accept){
            score=loss; total=proposal; a=b;
            for(unsigned left=mask;left;left&=left-1){
                int j=__builtin_ctz(left);
                old[j]=next[j];
            }
            accepted++;
            best.observe(a,score,i);
        }
        // Encode the proposed index, move type, preference use and acceptance.
        trace[i-1]=id*16+kind*4+focus*2+accept;
    }
    best.save(result,log,length+1,accepted,work);
}
}
extern "C" void trajectories(int n,const int* x,const double* y,const int* initial,
                             int paths,int length,int num,const int* actions,
                             const double* preference,int* result,int* trace,double* log){
    Tape t(n,x,y);
    Model a{};
    std::copy_n(initial,86,a.begin());
    for(int i=0;i<paths;i++){
        Rand u{0x59a91f02eb7d3142ull+unsigned(1748*i+91*n)};
        if(a[0]==2) walk<2>(t,u,a,length,num,actions,preference,result,trace,log);
        else walk<3>(t,u,a,length,num,actions,preference,result,trace,log);
        result+=86;
        trace+=length;
        log+=5;
    }
}
