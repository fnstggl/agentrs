"""Induction on paid orders, without any host or seed input."""
import sys
import numpy as np
from . import local,balance
from .records import read,archive,require,digest,canonical,measure
from .compile import emit

METHODS=('old','single','library','first','random','local','hall','balanced')
LOOKUP=np.full((8,8,8,2,2),-1)
LOOKUP[tuple(local.RULE.T)]=local.CODES


def library(inp,old,miss):
    n=4096
    r=np.random.default_rng(287417)
    flags=r.random((n,8)).argsort(1)
    ix=r.random((n,24)).argsort(1)%8
    seq=np.arange(n)[:,None]
    # Distinct cyclic rotations of the same balanced column.
    delta=r.random((n,7)).argsort(1)[:,:2]+1
    ids=LOOKUP[flags[seq,ix],flags[seq,(ix+delta[:,0:1])%8],
               flags[seq,(ix+delta[:,1:2])%8],*r.integers(2,size=(2,n,24))]
    k,x,v,t=inp
    non=k!=24
    init=int(((v[~non]&1)!=t[~non]).sum())
    best=old
    for m,b in enumerate((x,v),1):
        code=ids[:,k[non]]
        err=init+(local.TABLE[code,b[non]]!=t[non]).sum(1)
        i=int(err.argmin())
        if err[i]<miss:
            best=[m,local.RULE[ids[i]].tolist()]
            miss=int(err[i])
    return best,dict(count=2*n+8,miss=miss)


def infer(x,y,method):
    if method=='old':
        return [0,[0]],dict(count=1)
    if method=='challenger':
        from .review.active import solve
        return solve(x,y)
    if method=='quota':
        from .review.quota import solve
        return solve(x,y)
    require(method in METHODS,'unknown solver')
    inp=local.unpack(x,y)
    old,miss=local.single(inp)
    if not miss or method=='single':
        return old,dict(count=8,miss=miss)
    if method=='library':
        return library(inp,old,miss)
    feasible=local.supports(inp)
    raw={str(m):list(map(len,sets)) for m,sets in feasible.items()}
    work=dict(local=raw,count=8)
    if method in ['hall','balanced']:
        reduced={}
        rounds={}
        for m,sets in feasible.items():
            z,n=balance.filter_roles(sets)
            rounds[str(m)]=n
            if z is not None:
                reduced[m]=z
        feasible=reduced
        work['rounds']=rounds
    mode=local.timing(feasible)
    sets=feasible[mode]
    work['kept']=list(map(len,sets))
    if method=='first':
        picks=[int(v[0]) for v in sets]
    elif method=='random':
        r=np.random.default_rng(68147)
        picks=[int(r.choice(q)) for q in sets]
    else:
        weights=None
        if method=='balanced':
            weights,work['residual']=balance.entropy_fit(sets)
        picks=balance.medoid(sets,weights)
    return [mode,local.RULE[picks].tolist()],dict(work,ids=picks)


def release(x,y,method):
    spec,work=infer(x,y,method)
    return dict(emit(spec),work=work,prefix=digest(canonical([x,y])))


def unit(t,methods):
    require(t['sha']==digest(canonical([t['x'],t['y']])),'purchase')
    arms={}
    for m in methods:
        for n,k in ((16,m),(32,m+'-cold')):
            z,c=measure(release,t['x'][:n],t['y'][:n],m)
            arms[k]=dict(z,cost=c)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms)


if __name__=='__main__':
    for name in sys.argv[1:]:
        t=read('buy-'+name)
        archive('fit-'+name,lambda g,k:unit(t[g,k],METHODS))
