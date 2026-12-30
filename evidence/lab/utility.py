"""Linear utility fit on paired full-job outcomes and a consistent local edit operator."""
from itertools import combinations
import numpy as np
from .bench import FEED,evaluate
from .graph import check

WIDTHS=(2,4)
M=np.array([sum(1<<i for i in c) for width in WIDTHS for c in combinations(range(8),width)])
BITS=np.array([i.bit_count() for i in range(256)])
BLOCK=np.array([((M>>i)&1)*(BITS[M]==width) for width in WIDTHS for i in range(8)],bool)


def compatible(rows,mask,spend):
    ok=np.ones((5,len(mask)),bool)
    flip=rows[0][1][0]
    for (i,stock,r),y in rows:
        v=(stock&mask)==mask
        ok[i]&=(v==(y[0]^flip))
        ok[i]&=((np.ones_like(v) if r else (v & (spend==0)))==(y[1]^flip))
    return ok


def sample(rows,rng):
    # Condition on paid evidence only, summing over the possible arities.
    ok=np.array([compatible(rows,M,s) for s in range(2)])
    valid=(ok[:,None,:,:]&BLOCK[None,:,None,:]).reshape(-1,5,len(M))
    sizes=valid.sum(2)
    denom=np.tile(BLOCK.sum(1),2)
    mass=(sizes/denom[:,None]).prod(1)
    check(mass.sum()>0)
    ids=rng.choice(len(valid),128,p=mass/mass.sum())
    # Sample uniformly within each station's surviving masks.
    u=rng.random((len(ids),5))*sizes[ids]
    pick=(valid[ids].cumsum(2)<=u[:,:,None]).sum(2)
    return np.column_stack((M[pick],ids//len(BLOCK)))


def edit(rows,pool):
    # One random one-edge proposal per sampled graph. Reject contradictions.
    rng=np.random.default_rng(77736)
    a=pool.copy()
    i=rng.integers(5,size=len(a))
    j=rng.integers(8,size=len(a))
    a[np.arange(len(a)),i]^=1<<j
    ok=np.ones(len(a),bool)
    flip=rows[0][1][0]
    for (station,m,refill),y in rows:
        need=a[:,station]
        v=(m&need)==need
        again=np.ones_like(v) if refill else v&(a[:,5]==0)
        ok&=(v==(y[0]^flip)) & (again==(y[1]^flip))
    return np.concatenate([pool,a[ok]])


def features(pool,design,voters=128):
    y=evaluate(pool,design)
    prob=y[:voters].mean(0)
    gap=np.square(y-prob)
    width=BITS[pool[:,:5]]
    overlap=np.array([BITS[pool[:,i]&pool[:,j]] for i,j in combinations(range(5),2)]).T
    votes=pool[:voters,:5,None]>>np.arange(8)&1
    present=pool[:,:5,None]>>np.arange(8)&1
    term=np.square(present-votes.mean(0)).mean(2)
    common=BITS[np.bitwise_and.reduce(pool[:,:5],axis=1)]
    x=np.column_stack([gap.mean(1),gap.max(1),gap.std(1),y.mean(1),
        ((prob<.5)&y).mean(1),((prob>=.5)&~y).mean(1),term.mean(1),term.max(1),
        term.std(1),overlap.mean(1),overlap.std(1),overlap.max(1),common,
        width.mean(1),width.std(1),width.max(1)])
    return np.column_stack([x,x*pool[:,5,None],x*x,pool[:,5]])


def choose(pool,x,w,keep):
    if keep:
        return [*map(int,FEED),0]
    return pool[(x@w).argmax()].tolist()
