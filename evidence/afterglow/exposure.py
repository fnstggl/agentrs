"""An evaluator-side impossibility calculation for arbitrary scalar decoders."""
from math import log,sqrt,ceil
import numpy as np
from . import grade,host,port
from .records import archive,measure,require
from .compile import emit


def envelope(z,y):
    # Triangular kernels only change slope downwards at targets.
    total=0.
    for v in np.unique(z):
        t,c=np.unique(y[z==v],return_counts=True)
        total+=float(np.max(grade.quality(t[:,None]-t)@c))
    return total/len(y)


def trial(g,k):
    d=host.device(g,k)
    s,a,b=d
    goals=host.goals(g,k)
    targets=np.concatenate([np.ravel(v) for w,v in goals])
    names={'old':[0,[],[]],'oracle':s}
    if k=='Trail':
        names['short']=[2,s[1],[]]
    out={}
    for key,r in names.items():
        v=emit(r)
        z=np.concatenate([grade.counts(v['raw'],w).ravel() for w,_ in goals])
        bound=envelope(z,targets)
        if key=='oracle':
            require(np.array_equal(a*z+b,targets) and bound==1.,'reference')
        out[key]=dict(ceiling=bound,artifact=v['sha'],nodes=v['nodes'],cells=v['cells'],
                      charge=v['charge'],bytes=v['bytes'])
    pair=[[1023]+[31]*5,port.OPEN[0]]
    old=grade.counts(emit(names['old'])['raw'],pair)
    ref=grade.counts(emit(s)['raw'],pair)
    require(old[0,1]==old[1,1] and ref[0,1]=={'Fade':10,'Trail':5}.get(k,0),'collision')
    fade,trail=(host.device(g,v) for v in ('Fade','Trail'))
    require(all(host.answer(fade,v)==host.answer(trail,v) for v in port.OPEN),'twins')
    c=2*log(2*50000/.05)
    return dict(g=g,k=k,graphs=out,witness=pair,old=old.tolist(),truth=ref.tolist(),
                sentinel=float(grade.quality(targets+10-targets).mean()),
                radius=sqrt(c/8),minimum_n=[ceil(c/t**2) for t in (.03125,.02,.01)])


def unit(g,k):
    r,c=measure(trial,g,k)
    return dict(r,cost=c)


if __name__=='__main__':
    archive('exposure',unit)
