"""Public-only reconstruction and charged diagnostic release."""
import numpy as np
from . import credit as c,search,port,walk,terminal,survivors as s,grade
from .compile import emit
from .records import canonical,measure,digest,total,eligible,require


def bank(h,x,y):
    _,work=search.solve(x,y,20,6600,1)
    base=work['minimum']
    inputs=walk.prepare(h,base,x,y)
    point,event=terminal.choose(h,base,x,y,inputs,'joint')['learning']
    return point,dict(anchor=base,pool=work,terminal=event)


def loss(a,x,y):
    z=search.simulate(np.stack([search.pack(r) for r in a]),x).reshape(1,len(a),-1)
    return s.energies(z,np.array([y]))[0]


def choose(h,x,y,old=None):
    point,work=bank(h,x,y)
    if old:
        paid=loss([old,point],x,y)
        keep=bool(paid[0]<=paid[1]+1.e-7)
        work.update(kept=keep,paid=paid.tolist(),candidate=point)
        if keep:
            point=old
    return emit(point),work


def tape(x,y,events,moves):
    port.check(x,y)
    require(moves in (16,24,32) and moves<=len(x),'orders')
    return dict(x=x,y=y,events=events,moves=14*moves,resets=moves,drives=6*moves,masks=6*moves,
                presets=6*moves,binary=60*moves,replies=6*moves,reads=moves,
                recycled=len(x)-moves,sha=digest(canonical([x,y])))


def bill(t,v,c,w,goals,n=None,previous=()):
    n=len(t['x']) if n is None else n
    r=grade.one(t,dict(v,cost=c),n,goals)
    charge=total(*previous,c,r['fee'])
    if not eligible(charge,20):
        r.update(ok=False,q=0.)
    return dict(body=v,work=w,charge=c,cumulative=charge,score=r)
