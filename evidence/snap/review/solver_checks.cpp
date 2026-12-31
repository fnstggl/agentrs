// Test-only exposure of kernels, separate from the deployed library.
#include "solver.cpp"

extern "C" void inspect_geometry(int n,int*x,int*y,int*sites,int credit,
                                  int*future,int*votes,double*terms,int*out){
    U bill[20]{};
    Projection f(0,bill,0);
    Layout a;
    a.credit=credit;
    copy_n(sites,8,a.g.h.begin());
    for(int j=0;j<n;j++)f.t.append(x+4*j,y+4*j);
    terms[140]=f.likelihood(a.g,terms);
    terms[141]=f.tab.prior(a.g);
    f.inputs.assign(future,future+Projection::ticks);
    copy_n(votes,Projection::ticks,f.votes.begin());
    out[0]=f.evaluate(a,true);
    out[1]=a.mask;
    out[2]=a.flip;
    out[3]=int(bill[13]);
}

extern "C" void inspect_channel(int*quoted,int*future,double*out){
    U bill[20]{};
    Policy p(0,bill,0);
    // Four stimuli encode the supplied four answer columns
    // directly as the colors of the corresponding four sites.
    Word w{0,1,2,3};
    for(int h=0;h<Policy::H;h++){
        auto&v=p.bank[h];
        v.label.g.h={0,1,2,3,4,5,6,7};
        v.label.flip=quoted[h*4];
        for(int k=0;k<4;k++)v.label.mask|=(quoted[h*4+k]^v.label.flip)<<k;
        v.map.prepare(p.tab,v.label);
        copy_n(future+Policy::L*h,Policy::L,v.signed_prediction.begin());
    }
    long long initial=0;
    for(int i=0;i<Policy::L;i++){
        int votes=0;
        for(auto&v:p.bank)votes+=v.signed_prediction[i];
        initial+=abs(votes);
    }
    p.initial=.5*initial/(Policy::H*Policy::L);
    out[7]=p.score(w,out);
}
