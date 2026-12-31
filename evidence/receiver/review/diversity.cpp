// Reuse identical raw support reconstruction. No assessment histories.
#include "solver.cpp"

namespace {
using Bits = std::array<uint32_t,8>;
struct Alias {
    std::array<uint32_t,16> probe;
    int extra;
    bool operator<(const Alias& other) const {
        return probe!=other.probe ? probe<other.probe : extra<other.extra;
    }
};
struct Subset {
    const Box *box;
    std::vector<int> ids;
};
enum { COUNT, DIRECT, PROBES, FULL, SPLIT, SPLIT_MASS, LARGEST, SCANNED, NUM };
}
extern "C" int receiver_diversity(int n,const int* rows,U limit,U* out) {
    try {
        if(n<0 || n>30) return 1;
        std::fill(out,out+NUM,0);
        U bill[FIELDS]{};
        Posterior p(bill);
        for(int i=0;i<n;i++) {
            if(rows[2*i]<0 || rows[2*i]>=P || rows[2*i+1]<0 || rows[2*i+1]>1) return 2;
            p.questions.emplace_back(rows[2*i],rows[2*i+1]);
        }
        p.condition();
        out[COUNT]=bill[N];
        out[DIRECT]=bill[ACTIVE_A];
        if(!bill[N] || bill[N]>limit) return 0;
        std::vector<Bits> bits(G);
        for(int j=0;j<G;j++) for(int x=0;x<X;x++)
            bits[j][x>>5] |= uint32_t(grammar().rows[j][x])<<(x&31);
        std::vector<Subset> groups;
        std::vector<std::array<int,2>> index(G,{-1,-1});
        for(auto& b:p.boxes) {
            for(int a:Estimate::list(b.a)) index[a][b.mode]=groups.size();
            groups.push_back({&b,Estimate::list(b.d)});
        }
        std::vector<Alias> table;
        for(int a=0;a<G;a++) if(index[a][0]>=0 || index[a][1]>=0) {
            table.clear();
            for(int k:index[a]) if(k>=0) {
                int mode=groups[k].box->mode;
                for(int d:groups[k].ids) {
                    Alias key{};
                    for(int q=0;q<8;q++) {
                        uint32_t v=bits[a][q], h=bits[d][q];
                        uint32_t e=~v&h, r=mode ? v&h : v;
                        if(e && r) {
                            key.probe[2*q]=e;
                            key.probe[2*q+1]=r;
                            // For fixed short signature there are at most
                            // two long behaviors. They differ iff a pending
                            // retry can reject at an unapproved context.
                            if(mode && (e!=~v)) key.extra=1;
                        }
                    }
                    table.push_back(key);
                }
            }
            out[SCANNED]+=table.size();
            std::sort(table.begin(),table.end());
            for(size_t i=0;i<table.size();) {
                size_t j=i+1;
                while(j<table.size() && table[j].probe==table[i].probe) j++;
                ++out[PROBES]; ++out[FULL];
                out[LARGEST]=std::max(out[LARGEST],U(j-i));
                if(table[i].extra!=table[j-1].extra) {
                    ++out[FULL]; ++out[SPLIT];
                    out[SPLIT_MASS]+=j-i;
                }
                i=j;
            }
        }
        return out[SCANNED]==out[COUNT]?0:3;
    } catch(...) {return 4;}
}
