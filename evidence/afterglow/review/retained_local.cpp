// Use the separate walk reviewer's arithmetic and local edit decoder.
// This reader makes simultaneous snapshots directly while the walk runs.
#include "walk_proof.cpp"

extern "C" void retained_local(int batches, const int* inputs, const double* reply,
                               const int* anchors,int* trace,int* models,
                               double* minimum){
    for(int b=0;b<batches;b++){
        Evidence assay(4,inputs+24*b,reply+24*b);
        Graph origin;
        copy_n(anchors+b*D,D,origin.begin());
        int* first=models+b*37*D;
        copy(origin.begin(),origin.end(),first+36*D);
        for(int path=0;path<4;path++){
            Draw draw{0x59a91f02eb7d3142ULL+364+1748*path};
            Graph graph=origin, champion=origin;
            Counts present{},cache[4]{};
            for(int j=0;j<4;j++){
                cache[j]=assay.get(graph,j);
                present.delta(cache[j],Counts{});
            }
            double score=assay.objective(present);
            double best=score;
            for(int tick=1;tick<=200;tick++){
                // Equal advice leaves the first draw in place.
                int op=draw.number(origin[0]==3?100:40);
                int priority=draw.bit()>>31;
                for(int i=0;i<15;i++)draw.bit();
                int kind=draw.bit()>>30;
                const double toss=ldexp(draw.bit()+.5,-32);
                Graph next=graph;
                amend(next,op,kind);
                Counts newer[4],total=present;
                for(int j=0;j<4;j++){
                    newer[j]=assay.get(next,j);
                    total.delta(newer[j],cache[j]);
                }
                double cost=assay.objective(total);
                double temp=1.125*exp((-3.5*tick)/200.)+.1;
                bool take=cost<=score || exp((score-cost)/temp)>toss;
                if(take){
                    copy_n(newer,4,cache);
                    present=total;
                    score=cost;
                    graph=next;
                    if(best>score){
                        best=score;
                        champion=next;
                    }
                }
                *trace++=16*op+4*kind+priority*2+int(take);
                if(tick%25==0)
                    copy(graph.begin(),graph.end(),first+(3+8*path+tick/25)*D);
            }
            minimum[4*b+path]=best;
            copy(champion.begin(),champion.end(),first+path*D);
        }
    }
}
