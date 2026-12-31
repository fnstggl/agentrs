// A separate pre-freeze buyer using the same exact single-policy posterior.
#include "solver.cpp"

extern "C" int receiver_toggle(int n, const int* rows, U* bill, U* votes, U* changes) {
    try {
        if(n<0 || n>=14) return 1;
        std::fill(bill,bill+FIELDS,0);
        std::fill(votes,votes+P,0);
        std::fill(changes,changes+P,0);
        Posterior p(bill);
        for(int i=0;i<n;i++) {
            if(rows[2*i]<0 || rows[2*i]>=P || rows[2*i+1]<0 || rows[2*i+1]>1) return 2;
            p.questions.emplace_back(rows[2*i],rows[2*i+1]);
        }
        p.condition();
        for(const auto& b:p.boxes) {
            Posterior::Columns a(b.a), d(b.d);
            for(int x=0;x<X;x++) {
                const int pos=a.sizes[x];
                votes[x]+=U(pos)*b.nd;
                for(int j=0;j<K;j++) {
                    int z=(x&~31)|j, y=transpose(z), t=X+K*x+j;
                    // A(x) is true. Reversing the retry mode has no effect.
                    if(pos && a.sizes[y]<b.na) {
                        votes[t]+=U(pos-a.joint(x,y))*b.nd;
                        bill[VOTE_WORDS]+=a.w;
                    }
                    // A(x) is false and A(z) is true. A mode toggle changes
                    // the result exactly on D(x)=1, D(z)=0 in either mode.
                    if(pos==b.na || !a.sizes[z] || !d.sizes[x]) continue;
                    int eligible=a.sizes[z]-a.joint(x,z);
                    bill[VOTE_WORDS]+=a.w;
                    if(!eligible) continue;
                    int both=d.joint(x,z);
                    bill[VOTE_WORDS]+=d.w;
                    votes[t]+=U(eligible)*(b.mode ? both : d.sizes[x]);
                    changes[t]+=U(eligible)*(d.sizes[x]-both);
                }
            }
            bill[VOTE_TERMS]+=P;
        }
        return 0;
    } catch(...) {return 3;}
}
