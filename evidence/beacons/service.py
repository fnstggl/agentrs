"""Cost of the layout index versus saved measurement counts."""
import sys
import numpy as np
from . import belief as b,fit,grade,host
from .port import history
from .compile import emit
from .records import (read,measure,require,archive,total,eligible,canonical,digest)

TIMES=(4,8,16,32)
METHODS=('fresh','cache','increment','final','early')


def decide(x,y,data,m):
    history(x,y)
    if m=='early':
        return emit([10,[]]),b'',{}
    if data:
        t=np.frombuffer(data,dtype=np.uint8,count=b.N*10).reshape(b.N,10)
    else:
        b.rings.cache_clear()
        t=b.rings()
        b.rings.cache_clear()
    offset=t.size
    seen=0
    stats=None
    if len(data)>offset:
        vals=np.frombuffer(data,dtype='<i2',offset=offset)
        seen=int(vals[-1])
        require(0<seen<len(x) and len(vals)==1812,'state')
        stats=vals[:1800].reshape(2,10,45,2),vals[1800:1811],seen*12
    counts,raw,n=b.statistics(x[seen:],y[seen:])
    if stats:
        counts+=stats[0]
        raw+=stats[1]
        n+=stats[2]
    packed=np.r_[counts.ravel(),raw,len(x)].astype('<i2').tobytes()
    new=t.tobytes() if m in ('cache','increment') else b''
    if m=='increment':
        new+=packed
    p=b.posterior(t,(counts,raw,n))
    return emit(b.top(t,p,'pool')),new,dict(b.evidence(t,p),start=seen,
                  used=len(x)-seen,totals=digest(packed))


def unit(t,base):
    methods={}
    for m in METHODS:
        b.rings.cache_clear()
        state=b''
        calls={}
        fees=[]
        for n in ((0,1,2) if m=='early' else (32,) if m=='final' else TIMES):
            x,y=t['x'][:n],t['y'][:n]
            (z,new,log),c=measure(decide,x,y,state,m)
            fees.append(c)
            calls[n]=dict(z,work=log,pre=digest(state),post=digest(new),storage=len(new),
                          prefix=digest(canonical([x,y])),cost=total(*fees),build=c)
            state=new
            if n in (16,32):
                require(z['raw']==base['arms']['pool'+('-cold' if n==32 else '')]['raw'],
                        'original pool')
        methods[m]=calls
    for n in TIMES:
        require(len({(v[n]['raw'],v[n]['work'].get('totals')) for v in methods.values()
                     if n in v})==1,'service parity')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],methods=methods)


def grade_unit(t,z):
    g,k=t['g'],t['k']
    require(z['sha']==t['sha'],'link')
    goal=host.goals(g,k)
    arms={}
    for m,items in z['methods'].items():
        fees=[]
        caps={}
        for n in sorted(map(int,items)):
            v=items[str(n)]
            q=grade.one(t,v,n,goal)
            fees.append(q['fee'])
            c=total(v['cost'],*fees)
            if not eligible(c):
                q.update(ok=False,q=0.)
            caps[n]=dict(q,moves=14*n,cumulative=c)
        arms[m]=caps
    return dict(g=g,k=k,sha=t['sha'],arms=arms)


if __name__=='__main__':
    t=read('buy-sweep')
    if sys.argv[1]=='fit':
        rows=read('base-sweep')
        archive('service',lambda g,k:unit(t[g,k],rows[g,k]))
    elif sys.argv[1]=='grade':
        rows=read('service')
        archive('grade-service',lambda g,k:grade_unit(t[g,k],rows[g,k]))
    else:
        raise ValueError('stage')
