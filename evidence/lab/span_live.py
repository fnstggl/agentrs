"""Online counterpart of exhaustive cell traversal. One opaque terminal per call."""
import numpy as np
from .span_policy import W,split,complete
from .span_vm import freeze,fit,emit
from .certainty import generate,responses
from .graph import check

class Unsupported(ValueError):
    pass

def acquire(ask,trace,compiler=freeze):
    g,y,_=generate(4)
    d,_=responses(g,y,6)
    r=np.arange(len(g))
    prefix=[]
    x=[]
    for t in range(16):
        if t<3:
            j=t
        elif len(r)==1:
            j=next(i for i,w in enumerate(W) if w not in x)
        else:
            a,b,c=[v for w,v in prefix[:3]]
            setting=(1.,.08) if b!=c else (1.2,.01 if a==b else .06)
            j=split(d[r]^a,t,setting)
        check(W[j] not in x)
        count=int(d[r,j].sum())
        trace.append((W[j],len(r)-count,count))
        reply=ask(W[j])
        check(type(reply) is int and reply in (0,1))
        prefix.append((W[j],reply))
        x.append(W[j])
        r=r[d[r,j]==reply]
        if len(r)==0:raise Unsupported('prior contradicted at acquisition')
    raw,basis=compiler(g[r].tolist(),y[r].tolist(),prefix)
    path=complete(prefix,basis)
    before=emit(raw,fit(raw,prefix)).dump()
    rows=prefix.copy()
    for w in path[16:]:
        trace.append((w,None,None))
        reply=ask(w)
        check(type(reply) is int and reply in (0,1))
        rows.append((w,reply))
    try:
        h=fit(raw,rows)
    except ValueError as exc:
        raise Unsupported('inconsistent readout equations') from exc
    return raw,rows,before,emit(raw,h).dump()
