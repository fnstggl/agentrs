"""Nonlearned controls for same- and previous-shift incentives."""
from itertools import combinations
from functools import lru_cache
import numpy as np
from lab.graph import check
from work.route import digest
from .features import GROUP,LINKS,matrix,signals,program

G=np.repeat(GROUP,2)
S=np.tile([-1,1],len(LINKS)).astype(np.int16)
C=np.arange(len(G))
LATE=(C>=56)


def graph(tokens):
    return [[*LINKS[k//2],int(S[k])] for k in tokens]


def design(rows):
    _,y=signals(rows)
    offset,delta=matrix([[a,b] for a,b,c in rows])
    sigma=2*y-1
    return (offset+.5)*sigma,(np.repeat(delta.T,2,axis=0)*S[:,None])*sigma


def rank(margins):
    # One fewer mistake dominates the bounded secondary margin criterion.
    return (margins<0).sum(-1)+np.logaddexp(0,-margins/2).mean(-1)*.01


@lru_cache(None)
def pairs():
    return np.array([(a,b) for a,b in combinations(C,2) if G[a]!=G[b]],dtype=int)


def small(m,x):
    idx=pairs()
    margins=np.vstack([m,x+m,x[idx[:,0]]+x[idx[:,1]]+m])
    costs=rank(margins)
    pick=int(costs.argmin())
    choice=[] if not pick else [pick-1] if pick<=168 else idx[pick-169].tolist()
    return graph(choice),dict(count=len(costs),pick=pick,loss=float(costs[pick]))


def logistic(m,x):
    # Ridge-constrained pairwise choice model, projected to sparse integer terms
    # by descending coefficient magnitude, selecting support length by paid loss.
    X=x[1::2].T.astype(float)
    a=np.zeros(X.shape[1])
    for _ in range(15):
        y=1/(1+np.exp(np.clip(m+X@a,-40,40)))
        h=(X.T*(y*(1-y)))@X+np.eye(X.shape[1])*4
        step=np.linalg.solve(h,X.T@y-4*a)
        a+=step
        if np.abs(step).max()<1.e-8:
            break
    order=np.argsort(-abs(a),kind='stable')
    seen=set()
    path=[]
    for j in order:
        if GROUP[j] not in seen:
            path.append(2*int(j)+int(a[j]>0))
            seen.add(GROUP[j])
        if len(path)==6:
            break
    costs=rank(np.vstack([m,m+np.cumsum(x[path],axis=0)]))
    pick=int(costs.argmin())
    return graph(path[:pick]),dict(steps=_+1,ranking=path,loss=costs.tolist(),selected=pick,
                                   coeff=digest(a.astype('<f8').tobytes()))


def beam(m,x,width=32,random=False):
    # Admissibility leaves room to finish with either zero or three handoffs.
    # Collapse permutations of the very same graph. Keep distinct edit paths
    # with equal responses if their syntax could disagree on later requests.
    rng=np.random.default_rng(174315)
    entries=np.empty((1,0),int)
    stats=[]
    var=np.maximum(1.,(x.astype(float)**2).mean(0))
    for d in range(6):
        used=np.zeros((len(entries),28),bool)
        used[np.arange(len(entries))[:,None],G[entries]]=True
        depth=LATE[entries].sum(1)[:,None]+LATE[None,:]
        allowed=(depth==0)|((depth<=3)&(depth+5-d>=3))
        i,j=np.nonzero(~used[:,G]&allowed)
        paths=np.sort(np.column_stack([entries[i],j]),axis=1)
        paths=np.unique(paths,axis=0)
        margins=m+sum(x[col] for col in paths.T)
        if d<5:
            cost=np.logaddexp(0,-1.7*margins/np.sqrt((5-d)*var)).sum(1)
        else:
            cost=rank(margins)
        priority=rng.random(len(paths)) if random else cost
        idx=np.argsort(priority,kind='stable')[:width]
        entries=paths[idx]
        stats.append(dict(raw=len(i),unique=len(paths),paths=entries.tolist(),cost=cost[idx].tolist()))
    k=int(cost[idx].argmin())
    return graph(entries[k]),dict(levels=stats,k=k)


def controls(rows):
    m,x=design(rows)
    graphs=dict(start=[])
    logs={}
    for name,fn in [('library',small),('logit',logistic),('beam',beam),
                    ('random',lambda m,x:beam(m,x,random=True))]:
        graphs[name],logs[name]=fn(m,x)
    if (m>0).all():
        # Also report unrestricted algorithm variants before the safeguard.
        for k in ('library','logit','beam','random'):
            logs[k]['unprotected']=graphs[k]
            graphs[k]=[]
    return graphs,logs
