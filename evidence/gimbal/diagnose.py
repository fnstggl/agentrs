"""Purchases and metering for the supplemental camera comparisons."""
from . import port,grade
from .records import canonical,digest,total,eligible,require
from .review import hub as h


def tape(x,y,events,paid):
    port.check(x,y)
    require(0<paid<=len(x) and len(events)==len(x),'purchases')
    return dict(x=x,y=y,events=events,sha=digest(canonical([x,y])),
                moves=18*paid,resets=paid,keys=8*paid,sensors=8*paid,reads=paid,
                replies=8*paid,recycled=len(x)-paid)


def bill(t,v,c,w,goals,n=None,previous=()):
    n=len(t['x']) if n is None else n
    r=grade.one(t,dict(v,cost=c),n,goals)
    charge=total(*previous,c,r['fee'])
    if not eligible(charge,20):
        r.update(ok=False,q=0.)
    return dict(body=v,work=w,charge=c,cumulative=charge,score=r)


def star(x,y):
    port.check(x,y)
    require(15<=len(x) and x[:13]==h.OPEN,'scan')
    a,b,p,conf=h.commission(y)
    roots=h.root_pair(p,conf)
    for i,q in enumerate((roots,roots[::-1])):
        require(h.reciprocal(p,*q)[0]==x[13+i],'pair')
    return h.Posterior(p,roots,a,b)


def partial(ask):
    """Stop the same Probe policy after reply 16, before designing order 17."""
    import numpy as np
    x,y,events=[],[],[]
    def push(w,note):
        port.order(len(x),w)
        events.append(note)
        x.append(w.copy())
        y.append(ask(w,len(x)-1))
    for w in h.OPEN:
        push(w.copy(),dict(forecast=[0.]*8))
    a,b,p,conf=h.commission(y)
    roots=h.root_pair(p,conf)
    post=h.Posterior(p,roots,a,b)
    post.consume(x,y)
    for j,i in (roots,roots[::-1]):
        w,e=h.reciprocal(p,j,i)
        r=np.asarray(w)[None]
        z=h.runs(post.model,post.inv[r//9],sensors=r%9)
        z=z.reshape(len(h.ROOTS),len(h.SIDE),8)
        f=a*(post.infer()[0]@z[:,0])+b
        push(w,dict(forecast=f.tolist(),relative_overlap=e))
        post.consume([w],y[-1:])
    push(*post.design())
    return tape(x,y,events,16)
