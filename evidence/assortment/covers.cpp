// Use the independently developed solver up to but excluding the decision rule.
#include "review/rival.cpp"
extern "C" int collect(int mode,int n,const B* x,const B* y,U* log,std::uint16_t* out) {
    try {
        auto table=std::make_unique<Table>();
        Search s(*table,mode,n,x,y,40);
        s.stats(log);
        if(!s.exhausted) {
            Match extra(s);
            extra.log(log);
        }
        auto bank=s.sample(1024);
        if(bank.size()!=1024) return -1;
        for(const auto &row:bank) for(int id:row) *out++=id;
        return 0;
    } catch(...) {return -2;}
}
