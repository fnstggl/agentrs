// Read the search objective along a complete, specified label assignment.
#include "rival.cpp"
extern "C" void prefix_costs(int n,int*x,int*y,int sign,int law,int*palette,int*out){
    U stats[9]{};
    double costs[S][S]{};
    vector<Factor> rows;
    for(int i=0;i<n;i++)rows.emplace_back(x+i*T,y+i*T,law,sign,costs,stats);
    mt19937_64 rng(33321);
    Index index(rows,costs,rng,0,stats);
    U bits=0;
    int loss=index.initial,bound=index.hard;
    for(int depth=0;depth<=S;depth++){
        if(depth){
            int k=palette[index.variable[depth-1]];
            for(auto&factor:index.changes[depth-1]){
                const auto&row=factor.table[take(bits,factor.mask)];
                loss+=row.add[k];
                bound+=row.lower[k];
            }
            bits|=U(k)<<(2*(depth-1));
        }
        *out++=depth?index.variable[depth-1]:-1;
        *out++=loss;
        *out++=bound;
    }
}
