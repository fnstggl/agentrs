"""Learn a joint proposal from single causal changes, never from the joint's answers."""
from itertools import product,combinations
from dataclasses import dataclass
import numpy as np
from lab.graph import check
from lab.pair_credit import Changes,credit
from .sim import Trial,FEED,DEST,BASE,WIDTH,proposals,forecast
from .local import pair_paths

K=4
EDGES=np.array([(i*K+a,j*K+b) for i,j in combinations(range(8),2)
                for a,b in product(range(K),repeat=2)],dtype=np.int32)


def topology(g,w,ids):
    # Public structure, invariant under renaming. No recipient index feature.
    g=np.asarray(g)
    w=np.asarray(w)
    site=DEST[ids]
    a,b,d=FEED[ids].T
    p,q,h=g[site].T
    load=np.bincount(g[:,:2].ravel(),minlength=8)
    fields=np.column_stack([w[site]/4,w[a]/4,w[b]/4,d,h,a==p,b==q,a==q,b==p,
                            load[site]/8,load[a]/8,load[b]/8,p==site])
    l,r=EDGES.T
    def feeds(x):
        return (site[l]==x[r]).astype(int)+(site[r]==x[l])
    shared=(a[l]==b[r]).astype(int)+(b[l]==a[r])
    links=np.column_stack([feeds(a),feeds(b),feeds(p),feeds(q),a[l]==a[r],b[l]==b[r],shared,
                           d[l]*d[r],w[site[l]]==w[site[r]]])
    return fields,links


@dataclass
class Slate:
    graph:np.ndarray
    tokens:np.ndarray
    context:tuple
    spent:dict

    def emit(self,rank):
        return pair_paths(self.graph,self.tokens[EDGES[np.atleast_1d(rank)]])

    def snapshots(self):
        singles=proposals(self.graph)[self.tokens]
        return np.concatenate([[self.graph],singles,self.emit(np.arange(len(EDGES)))])


def propose(rows,weights,noisy,graph):
    trial=Trial(rows,weights,noisy)
    g=np.array(graph,dtype=np.int8)
    # Compute exactly 672 single edits and their common origin. Score each
    # replacement conditional on its destination, excluding no-ops.
    trial_graphs=np.concatenate([[g],proposals(g)])
    cost,measure,cells=trial.score(trial_graphs,True)
    costs=cost[1:].astype(float)
    costs[(FEED==g[DEST]).all(1)]=np.inf
    rank=np.argsort(costs.reshape(8,WIDTH),1,kind='stable')[:,:K]
    tokens=(rank+np.arange(8)[:,None]*WIDTH).ravel()
    fields,links=topology(g,trial.w,tokens)
    # Local activation changes are simulated by the single edits alone.
    effect=cells[1+tokens]-cells[0]
    fields=np.column_stack([fields,(effect!=0).mean((1,2,3)),(abs(effect)).mean((1,2,3))])
    item=Changes(trial.y-measure[0],measure[tokens+1]-measure[0],fields,EDGES,links)
    return Slate(g,tokens,item.context(),dict(trial.meter))


def resolve(slate,more,weights,noisy):
    # Use only a newly paid reset set shared by the four arms of each comparison.
    trial=Trial(more,weights,noisy)
    proposed=slate.snapshots()
    answers=forecast(proposed,weights,trial.u)
    squared=((answers-trial.y)**2).mean((1,2))
    # Normalize relative to the original prediction. Every branch is
    # subject to the same positive scale for a given recipient.
    utility=-squared/max(1.,squared[0])
    k=len(slate.tokens)+1
    return credit(utility[0],utility[1:k],utility[k:],EDGES),dict(
        frames=answers.size,branches=len(answers),purchases=len(more))
