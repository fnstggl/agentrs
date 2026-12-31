"""Independent pool, local violations and search for a joint explanation."""
import sys
import numpy as np
from .records import archive,read,require,measure,canonical,digest
from .constraints import options,controls
from .compile import emit

METHODS=('old','both','six','library','random','separate','joint','center')


def factorized(s,bank):
    # Wrong independence assumption as a diagnostic. Identical constraint
    # counts, capacities redrawn at each informative return.
    w=np.zeros((21,len(bank)),np.int8)
    w[:20]=bank.T
    j,r,a,b,c,d=s.checks.T
    total=w[a]+w[b]+w[c]+w[d]
    mass=np.where(r[:,None]==1,19-total,total-16)
    s.calls+=len(bank)
    return (100*np.maximum(0,1-mass).sum(0)+
            np.log(3)*(mass==1).sum(0)+np.log(1.5)*(mass==2).sum(0))


def random_search(s,r,count):
    b=r.integers(4,9,size=(count,20),dtype=np.int8)
    v=np.concatenate([s.cost(b[i:i+2048]) for i in range(0,count,2048)])
    best=int(v.argmin())
    return b[best],v[best],dict(proposals=count,viable=int((v<100).sum()))


def coordinate(s,r,method,starts=96,passes=6,initial=None):
    separate=method=='separate'
    def cost(w):
        return factorized(s,w) if separate else s.cost(w)
    b=r.integers(4,9,size=(starts,20),dtype=np.int8) if initial is None else initial.copy()
    size=len(b)
    initial_hash=digest(b.tobytes())
    visits=[]
    best=cost(b)
    # Random ties within each restart help cross plateaus. Track the best
    # complete base cost on each chain even if the later tie moves away.
    winner=b.copy()
    for _ in range(passes):
        for j in r.permutation(20):
            more=np.repeat(b,5,axis=0)
            more[:,j]=np.tile(np.arange(4,9),size)
            score=cost(more).reshape(size,5)
            pick=np.argmin(score+r.random(score.shape)*1.e-9,axis=1)
            b[:,j]=pick+4
            val=score[np.arange(size),pick]
            changed=val<best
            best[changed]=val[changed]
            winner[changed]=b[changed]
        visits.append([float(best.min()),int((best<100).sum())])
    i=int(best.argmin())
    near=best<100 if np.any(best<100) else best<=best.min()+5
    chosen=winner[i]
    if method=='center':
        # Medoid of distinct successful proposals, without host labels.
        candidates=np.unique(winner[near],axis=0)
        weights=cost(candidates)
        weights=np.exp(weights.min()-weights)
        err=np.abs(candidates[:,None,:]-candidates[None,:,:]).sum(2)
        chosen=candidates[(err@weights).argmin()]
    work=dict(initial=initial_hash,passes=visits,accepted=int(near.sum()),
              offers=digest(winner.tobytes()),best=float(best[i]))
    return chosen,cost(chosen[None])[0],work


def infer(x,y,method):
    require(method in METHODS or method=='rival','method')
    if method=='rival':
        from .review.rival import solve
        return solve(x,y)
    if method=='old':
        return [0,[]],dict(proposals=1)
    loss=controls(x,y)
    c=int(np.argmin(loss))
    if not loss[c] or method=='both':
        return [c,[]],dict(proposals=2,errors=loss)
    detail={}
    winner=None
    for s in options(x,y):
        if method=='six':
            w=np.full(20,6,np.int8)
            v=s.cost(w[None])[0]
            work=dict(proposals=1)
        elif method=='library':
            w,v,work=random_search(s,np.random.default_rng(884112),4096)
        elif method=='random':
            w,v,work=random_search(s,np.random.default_rng(514218+len(x)),57696)
        else:
            w,v,work=coordinate(s,np.random.default_rng(270472+len(x)),method)
        spec=[s.mode,w.tolist()]
        info=s.verify(spec[1])
        detail[str(s.mode)]=dict(work,loss=float(v),checks=len(s.checks),**info,calls=s.calls)
        if winner is None or v<winner[0]:
            winner=v,spec
    return winner[1],dict(solvers=detail,errors=loss)


def release(x,y,method):
    spec,work=infer(x,y,method)
    return dict(emit(spec),work=work,prefix=digest(canonical([x,y])))


def unit(t,methods):
    require(t['sha']==digest(canonical([t['x'],t['y']])),'purchase')
    arms={}
    for m in methods:
        for n,key in ((16,m),(32,m+'-cold')):
            z,c=measure(release,t['x'][:n],t['y'][:n],m)
            arms[key]=dict(z,cost=c)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms)


def run(name,methods=METHODS,stage='fit'):
    t=read('buy-'+name)
    archive(stage+'-'+name,lambda g,k:unit(t[g,k],methods))


if __name__=='__main__':
    for name in sys.argv[1:]:
        run(name)
