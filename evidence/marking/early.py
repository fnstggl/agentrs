"""Fit the paid common early prefix once. The released head is separate from the graph."""
from .records import FIRST,read,archive,measure,total,canonical,digest,require
from .search import prior,prepare,propose,MODELS
from .bind import materialize
from .logic import choose,release


def unit(t,q):
    x,y=t['x'][:8],t['y'][:8]
    require(x==q['x'][:8] and y==q['y'][:8],'shared purchases')
    nets=prior(t['g']-FIRST)
    d,c=measure(release,0)
    rows={'0':dict(start=dict(d,head=dict(flip=0),cost=c))}
    logs={}
    for n in (1,2,4,8):
        a,b=x[:n],y[:n]
        prefix=digest(canonical([a,b]))
        if n<=2:
            z,fee=measure(choose,0,a,b)
            rows[str(n)]=dict(start=dict(z,cost=fee))
            logs[str(n)]=dict(prefix=prefix)
            continue
        state,common=measure(prepare,a,b)
        notes,arms={},{}
        for m in MODELS:
            network,charge=nets[m]
            (code,log),bill=measure(propose,state,m,network)
            value,r=measure(materialize,code,a,b)
            arms[m]=dict(value,code=code,load=charge,selection=bill,release=r,
                         cost=total(charge,common,bill,r))
            notes[m]=dict(loss=log['loss'],sha=digest(canonical(log)))
        rows[str(n)]=arms
        logs[str(n)]=dict(prefix=prefix,prepare=common,notes=notes)
    return dict(g=t['g'],k=t['k'],rows=rows,logs=logs)


if __name__=='__main__':
    a,b=read('tapes-uniform'),read('tapes-ent')
    archive('early',lambda g,k:unit(a[g,k],b[g,k]))
