// Independent deserialized truth traces. One machine word represents sixteen orders.
#include "value_path.cpp"
#include <vector>
namespace {
constexpr int terms=arms+spans;
struct Block {
    Data d;
    std::vector<Bits> factors;
    Block(const uint16_t *x,const uint8_t *y,int flip):d(x,y,flip) {
        auto elementary=bank(d.flag);
        factors.assign(elementary.begin(),elementary.end());
        for (const Span& z:role)
            factors.push_back(cell(z.open(d.flag),z.close(d.flag)));
    }
};
}

extern "C" int whole_path(const uint16_t* x,const uint8_t* y,int n,int capacity,
            int64_t* rows,int32_t* base,float* descriptors,int32_t* per_site,
            const int32_t* slot,int32_t slots,int32_t* losses,
            int32_t max_hits,int32_t* matches,int32_t* pairs) {
    if ((n!=16 && n!=32)||capacity<=0||max_hits<=0) return -1;
    Block front(x,y,y[0]),back(x+8*(n-16),y+8*(n-16),y[0]);
    *matches=0;
    int count=0;
    for (int gate=0;gate<12;++gate) {
        if ((front.d.flag[gate]&front.d.target)!=front.d.target ||
            (back.d.flag[gate]&back.d.target)!=back.d.target) continue;
        for (int rid=0;rid<spans;++rid) {
            Parent a(front.d,gate,rid);
            if ((a.marks&front.d.target)!=front.d.target) continue;
            Parent b(back.d,gate,rid);
            if ((b.marks&back.d.target)!=back.d.target) continue;
            if (count>=capacity) return -2;
            rows[2*count]=gate;
            rows[2*count+1]=rid;
            const int parent=total(a.marks^front.d.target)+(n==32 ? total(b.marks^back.d.target):0);
            base[count]=parent;
            float* f=descriptors+80*count;
            if (a.descriptors(front.d.target,f)!=80) return -3;
            if (n==32) {
                float q[80];
                if (b.descriptors(back.d.target,q)!=80) return -4;
                for (int i=0;i<80;++i) f[i]=(f[i]+q[i])*0.5f;
            }
            for (int use=0;use<3;++use) {
                int loc=3*count+use;
                int winner=parent?terms:-1;
                int fits=0;
                int store=slot[loc];
                if(store>=slots) return -5;
                for (int j=0;j<terms;++j) {
                    auto u=a.edit(use,front.factors[j]);
                    if (store<0 && u!=front.d.target) continue;
                    int error=total(u^front.d.target);
                    if(n==32) error+=total(b.edit(use,back.factors[j])^back.d.target);
                    if (store>=0) losses[store*terms+j]=error;
                    if (error==0) {
                        if (*matches>=max_hits) return -6;
                        pairs[2*(*matches)]=loc;
                        pairs[2*(*matches)+1]=j;
                        ++*matches;
                        ++fits;
                        if (winner==terms) winner=j;
                    }
                }
                per_site[2*loc]=winner;
                per_site[2*loc+1]=fits;
            }
            ++count;
        }
    }
    return count;
}
