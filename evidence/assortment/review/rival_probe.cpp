// Optional synthetic audit of the initial cover limit, without conditional repair.
#include "rival.cpp"
extern "C" int old_cover_limit(int mode,int n,const B *x,const B *y,U *out) {
    try {
        auto t=std::make_unique<Table>();
        Search search(*t,mode,n,x,y,8);
        search.stats(out);
        return 0;
    } catch (...) {return 1;}
}
