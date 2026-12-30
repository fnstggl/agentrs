"""Send only unsigned operator slots. Separate recipient-only fit."""
import json
import numpy as np
from lab.graph import check
from work.route import canonical
from .features import INDEX,LINKS,matrix,signals
from .project import quantize
from .structure import path
from .propose import old


def transmit(graph):
    if graph==[]:
        return b'[]'
    return canonical(sorted(t for t,c in zip(LINKS,graph['edges'],strict=True) if c))


def bind(raw,names):
    check(sorted(names)==list(range(8)))
    out=[]
    for i,j,d in json.loads(raw):
        i,j=names[i],names[j]
        if not d and i>j:
            i,j=j,i
        out.append(INDEX[i,j,d])
    check(len(out)==len(set(out))<=6)
    return sorted(out)


def fit(rows,ids):
    _,labels=signals(rows)
    base,x=matrix([r[:2] for r in rows])
    n=len(ids)
    x=x[:,ids].astype(float)
    w=np.zeros(n)
    for step in range(20):
        p=1/(1+np.exp(np.clip(-base-.5-x@w,-40,40)))
        h=(x.T*(p*(1-p)))@x+np.eye(n)
        delta=np.linalg.solve(h,x.T@(labels-p)-w)
        w+=delta
        if max(abs(delta))<1.e-9:
            break
    z=np.zeros(len(LINKS))
    z[ids]=w
    return z,step+1


def recipient(rows,names,wire=None):
    _,keep=old(rows)
    full,iterations=fit(rows,list(range(len(LINKS))))
    fallback=path([full]*3)[-1]
    supplied=[] if wire is None else bind(wire,names)
    use=supplied or fallback['terms']
    weights,local=fit(rows,use)
    return ([] if keep else quantize(weights)),dict(keep=keep,supplied=supplied,
           used=use,default=fallback['terms'],global_steps=iterations,local_steps=local,
           payload_bytes=len(wire) if wire is not None else 0)


def unrestricted(rows):
    _,keep=old(rows)
    w,i=fit(rows,list(range(len(LINKS))))
    return ([] if keep else quantize(w)),i
