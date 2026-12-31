"""Examiner only. A clean context that makes an earlier age indispensable."""
from itertools import combinations,product
import numpy as np
from lab.graph import Program
from lab.integer_batch import run
from . import host,grade,port
from .compile import emit
from .records import require,measure,archive,canonical,digest


def minimal(s):
    for groups in combinations(s,len(s)//2+1):
        for parts in product(*(combinations(g,len(g)//2+1)for g in groups)):
            yield tuple(sorted(sum(parts,())))


def word(ages):
    return [7*int(31-i in ages)for i in range(35)]


def witness(left,right):
    # Both natural laws have the same minimum winning size.
    a,b=map(lambda spec:set(minimal(spec)),(left,right))
    marks=min(a-b,key=lambda p:(max(p),p))
    j=max(marks)
    x=[word(set(marks)-{j}),word(marks)]
    require(j>0 and x[0][31:]==x[1][31:],'old collision')
    p,q=[grade.bits(emit(s)['raw'],x)[:,0].tolist()for s in (left,right)]
    require(p==[0,7] and q==[0,0],'separator')
    return dict(marks=marks,age=j,x=x,first=p,other=q,mass=[len(a),len(b)])


def counts(z,y):
    return np.bincount((8*z+y).ravel(),minlength=64).reshape(8,8)


def trial(g,k):
    d=host.device(g,k)
    goals=host.goals(g,k)
    a,b=host.device(g,'Wide'),host.device(g,'Deep')
    require(all(host.answer(a,w)==host.answer(b,w)for w in port.OPEN),'opening')
    x=np.vstack([u for u,_ in goals])
    y=np.vstack([z for _,z in goals])
    v,c=measure(emit,d[0])
    vm=Program.load(v['raw'])
    features=grade.bits(v['raw'],x)
    require(np.array_equal(features,run(vm,x)[:,31:]),'compiled execution')
    z=7-features if d[1] else features
    require(np.array_equal(z,y) and np.count_nonzero(7-z==y)==0,'sentinels')
    m=counts(x[:,31:],y)
    current=max(m.trace(),m[:,::-1].trace())
    best_age=max(int(counts(t.reshape(y.shape),y).max(1).sum())for t in port.windows(x).T.astype(int))
    pair=None
    if k in ('Wide','Deep'):
        pair=witness(d[0],b[0] if k=='Wide' else a[0])
    return dict(g=g,k=k,body=v,compile=c,flip=d[1],goals=digest(canonical(goals)),
                pair=pair,old=m.tolist(),old_polarity=int(current),
                old_free=int(m.max(1).sum()),age_free=best_age,truth=int((z==y).sum()),wrong=0)


def unit(g,k):
    r,c=measure(trial,g,k)
    return dict(r,cost=c)


if __name__=='__main__':
    archive('exposure',unit)
