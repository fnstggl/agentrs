"""Value a query using both possible subsequent single-program refits."""
import numpy as np
from . import coordinates as C
from .graph import check
from .coordinate_panel import pick


def family(bases):
    rows=[]
    for i,X in enumerate(bases):
        sets,codes=C.hypotheses(X)
        for use,code in zip(sets,codes):
            rows.append((len(use),i,use,code))
    rows.sort(key=lambda x:x[:3])
    return [(i,u) for n,i,u,c in rows],np.stack([c for n,i,u,c in rows])


def plan(code,rows):
    h,n=code.shape
    tally=np.zeros((2,h,8),int)
    for i,y in rows:
        tally[y,np.arange(h),code[:,i]]+=1
    a,b=tally
    bad=np.minimum(a,b).sum(1)
    seen=(a+b>0).sum(1)
    mass=np.exp2(-seen)*(bad==0)
    if not mass.any():
        # No consistent model. Keep the empirical least-error fallback.
        mass=(bad==bad.min()).astype(float)
    mass/=mass.sum()
    counts=b-a
    delta=counts[np.arange(h)[:,None],code]
    signs=np.sign(delta)
    mean=mass@signs
    joint=signs.T@(signs*mass[:,None])
    # Two unobserved answers in the SAME leaf share a single unknown bit.
    # The posterior signed product for that pair is one, not zero.
    same=code[:,:,None]==code[:,None,:]
    free=same & (delta[:,:,None]==0)
    shared=np.einsum('i,ijk->jk',mass,free)
    return mean,joint,shared,delta,bad,seen,same


def values(code,rows,mode):
    mean,joint,shared,delta,bad,seen,same=plan(code,rows)
    if mode!='cut':
        joint+=shared
    if mode=='mixture':
        return mean,.5+.5*np.maximum(abs(mean)[None,:],abs(joint)).mean(1),None
    value=np.full(len(mean),.5)
    ranks=[]
    for reply in (-1,1):
        # Precompute the actual discrete refit for each candidate action.
        # For a conflicting leaf, adding a minority vote increases error by one.
        misses=bad[:,None]+(delta*reply<0)
        cost=misses*16+np.where(misses==0,seen[:,None]+(delta==0),0)
        ix=cost.argmin(0)
        ranks.append(ix)
        new=delta[ix]+reply*same[ix,np.arange(len(mean))]
        prediction=np.where(new>0,1,-1)
        value+=.25*(prediction*(mean[None,:]+reply*joint)).mean(1)
    # Impossible replies have zero weight in the joint.
    return mean,value,np.stack(ranks)


def buy(bases,opening,ask,mode):
    ids,code=family(bases)
    rows=list(opening)
    trace=[]
    for i in range(8):
        m,q,ranks=values(code,rows,mode)
        q[[x for x,y in rows]]=-1
        x=int(q.argmax())
        plans=None if ranks is None else [ids[j] for j in ranks[:,x]]
        trace.append(dict(x=x,prob=float((1+m[x])/2),worth=float(q[x]),plans=plans))
        y=ask(x)
        rows.append((x,y))
        if plans is not None:
            check(pick(bases,rows)==plans[y])
    return pick(bases,rows),rows,trace
