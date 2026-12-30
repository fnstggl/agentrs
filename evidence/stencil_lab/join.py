"""Conditional signatures for internal nodes. No access to device or test."""
from functools import lru_cache
from itertools import combinations
from time import process_time_ns
import numpy as np
from .search import vote,number
from .fit import Fit,fit,canonical,moments
from .practice import sparse,priority

@lru_cache(None)
def candidates(cap=400000):
    # Bound product of 1-based site ranks. Generate even low-ranked tails.
    prefixes=[]
    for a in range(1,166):
        if a**5>cap:break
        for b in range(a+1,167):
            if a*b**4>cap:break
            for c in range(b+1,168):
                if a*b*c**3>cap:break
                for d in range(c+1,169):
                    end=min(169,cap//(a*b*c*d))
                    if end<=d:break
                    prefixes.append((a,b,c,d,end-d))
    p=np.array(prefixes,dtype=int)
    ends=np.cumsum(p[:,4])
    groups=np.empty((ends[-1],5),dtype=np.uint8)
    groups[:,:4]=np.repeat(p[:,:4]-1,p[:,4],axis=0)
    groups[:,4]=np.arange(len(groups))+np.repeat(p[:,3]-ends+p[:,4],p[:,4])
    groups.flags.writeable=False
    return groups

def complete(H,pair,bill):
    # Two-group exact solution, or infer a third's required behavior on
    # rows where the first two agree. Other rows impose no constraint.
    same=H.output(pair)
    if H.y & ~same:return
    if same==H.y:return pair
    target=(vote([H.x[j] for j in pair[0]],3)^~H.y)&same
    used=set(sum(pair,()))
    rank=sorted((j for j in range(len(H.x)) if j not in used),
                key=lambda j:((H.x[j]^target)&same).bit_count())
    for g in combinations(rank[:24],5):
        bill['completions']+=1
        if ((vote([H.x[i] for i in g],3)^target)&same)==0:
            return canonical(pair+(g,))

def join(X,y,rank):
    # Hash a prefix of the positive rows, then check full rows exactly.
    bill=dict(votes=0,ties=0,disjoint=0,completions=0,overflow=False)
    if y.sum()<42:return None,bill
    G=candidates()
    bits=np.array([number(c) for c in X[y==1][:64].T],np.uint64)
    z=vote(bits[rank][G].T,3)
    bill['votes']=len(z)
    order=z.argsort(kind='stable')
    values=z[order]
    equal=values[1:]==values[:-1]
    starts=np.flatnonzero(equal & ~np.r_[False,equal[:-1]])
    ends=np.flatnonzero(equal & ~np.r_[equal[1:],False])+2
    bill['ties']=int(((ends-starts)*(ends-starts-1)//2).sum())
    H=Fit(X,y)
    seen=0
    for a,b in zip(starts,ends):
        for i,j in combinations(order[a:b],2):
            seen+=1
            if seen>100000 or bill['disjoint']>=64:
                bill['overflow']=True
                return None,bill
            if not set(G[i]).isdisjoint(G[j]):continue
            bill['disjoint']+=1
            pair=canonical((rank[G[i]],rank[G[j]]))
            solution=complete(H,pair,bill)
            if solution:
                assert H.loss(solution)==0
                return solution,bill
    return None,bill

def solve(X,y,net,mode='learn',front=(),starts=4,seed=19,dojoin=True):
    t=process_time_ns()
    rng=np.random.default_rng(seed+111)
    if mode=='plain':z=sparse(moments(X,y))
    elif mode=='random':z=rng.normal(size=169)
    else:
        z=priority(X,y,net)
        if mode=='shuffled':z=rng.permutation(z)
    score=(z-z.mean())/max(1e-8,z.std())
    for i,g in enumerate(front):
        for group in g:score[list(group)]+=.25/(1+i)
    rank=np.argsort(-score,kind='stable')
    warm=tuple(g for g in front if g)[:2]
    best,bill=fit(X,y,starts,None if mode=='plain' else score,warm,seed,
                  random=mode=='random')
    solution=None
    if dojoin and bill['loss']:
        solution,bill['join']=join(X,y,rank)
    if solution:
        best=solution
        bill['front']=[solution]+bill['front'][:4]
    bill['final']=Fit(X,y).loss(best)
    bill['rank']=rank.tolist()
    bill['total_ns']=process_time_ns()-t
    return best,bill
