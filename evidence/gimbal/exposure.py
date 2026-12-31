"""History collisions, informative interventions and unrestricted scalar limits."""
from math import log,sqrt,ceil
import numpy as np
from . import host,port,grade
from .records import archive,measure,require
from .compile import emit


def envelope(z,y):
    # Maximum triangular reward occurs at a target, where slope falls.
    total=0.
    for v in np.unique(z):
        a,c=np.unique(y[z==v],return_counts=True)
        total+=float(np.max(grade.quality(a[:,None]-a)@c))
    return total/len(z)


def distinguish(a,b):
    # Check at lengths 1,2,3 with arbitrary sensor on the last move.
    from itertools import product
    for depth in (1,2,3):
        for keys in product(range(1,13),repeat=depth):
            w=[9*k for k in keys]
            p,q=(list(host.evolve(s,w))[-1][1] for s in (a,b))
            if p!=q:
                j=next(j for j in range(3) if p[j]!=q[j])
                w[-1]+=3*(abs(p[j])-1)+j
                u=w+[0]*(8-depth)
                old,new=(grade.counts(emit(s)['raw'],[u])[0].tolist() for s in (a,b))
                require(old[depth-1]!=new[depth-1],'deployment')
                return dict(length=depth,word=u,a=old,b=new)
    return None


def trial(g,k):
    s,a,b=host.device(g,k)
    goals=host.goals(g,k)
    y=np.concatenate([np.ravel(v) for x,v in goals])
    names={'old':[0,[],[],[]],'oracle':s}
    if k in ('Frame','Clutch'):
        names['bind']=[1,s[1],[],[]]
    if k=='Clutch':
        names['fixed']=[2,s[1],s[2],[]]
    out={}
    for m,spec in names.items():
        v=emit(spec)
        z=np.concatenate([grade.counts(v['raw'],x).ravel() for x,_ in goals])
        upper=envelope(z,y)
        if m=='oracle':
            require(np.array_equal(a*z+b,y) and upper==1.,'representable')
        out[m]=dict(ceiling=upper,artifact=v['sha'],nodes=v['nodes'],charge=v['charge'],
                    cells=v['cells'],bytes=v['bytes'])
    f,c=(host.device(g,m)for m in ('Frame','Clutch'))
    require(all(host.answer(f,w)==host.answer(c,w)for w in port.OPEN),'twins')
    probe=distinguish(f[0],c[0])
    # A nonidentity rotation applied twice disagrees with applying it once.
    collision=None
    if s[0]>=2 and any(s[1]):
        i=next(j+1 for j,k in enumerate(s[1]) if k)
        for u in range(9):
            pair=[[9*i,9*i+u],[0,9*i+u]]
            old=grade.counts(emit(names['old'])['raw'],pair)
            new=grade.counts(emit(s)['raw'],pair)
            if new[0,1]!=new[1,1]:
                require(old[0,1]==old[1,1],'old split')
                collision=dict(pair=pair,old=old.tolist(),new=new.tolist())
                break
        require(collision,'found')
    c=2*log(2*50000/.05)
    return dict(g=g,k=k,graphs=out,probe=probe,collision=collision,
                sentinel=float(grade.quality(y+3-y).mean()),radius=sqrt(c/8),
                n=[ceil(c/t**2) for t in (.03125,.02,.01)])


def unit(g,k):
    r,c=measure(trial,g,k)
    return dict(r,cost=c)


if __name__=='__main__':
    archive('exposure',unit)
