"""Shared small-budget deployment used in the diagnostic comparisons."""
import numpy as np
from .records import canonical,digest,require,measure,total
from . import guide,partial,fit,gates,search,gatetrain


def priors(h):
    theta,fee=guide.priors(h)['true',10000]
    w,load=measure(gatetrain.prior,h)
    return (theta,w),total(fee,load)


def infer(x,y,theta,saved=None,control=None):
    i,loss,lag=fit.lag_control(x,y) if control is None else control
    if lag:
        return [i,[]],dict(errors=loss)
    starts,log=guide.offer(x,y,theta,'true')
    if saved:
        for mode in (2,3):
            for j,p in enumerate(saved[str(mode)]):
                starts[mode-2,j]=p
    end=search.solve(x,y,64483,1,6,2048,starts)
    idx=int(end[:,31].argmin())
    row=end[idx].tolist()
    return [row[0],row[1:31]],dict(log,starts=starts.tolist(),terminal=end.tolist(),
           rank=idx,loss=row[31],evaluations=24576,initial_model=guide.train.signature(*theta))


def retain(log,count):
    if 'terminal' not in log:
        return {}
    best=sorted(log['terminal'],key=lambda r:r[31])
    return {str(m):[v[1:31] for v in best if v[0]==m][:count] for m in (2,3)}


def run(x,y,params,saved=None,control=None):
    theta,w=params
    a,log=infer(x,y,theta,saved,control)
    menu=gates.menu(a,x,y,w)
    z=gates.issue(a,menu,'gate')
    return dict(z,layout=a,work=log,menu=menu,weights=gatetrain.signature(w),
                prefix=digest(canonical([x,y])))


def purchase(x,spec,h,noise):
    from . import port,host
    require(x[:2]==port.OPEN and len(x)<=32,'orders')
    y=[]
    before=[]
    for j,v in enumerate(x):
        port.validate(v)
        before.append(digest(canonical([x[:j],y,v])))
        y.append((np.array(host.labels(spec,h,v))^noise[j]).tolist())
    return dict(x=x,y=y,before=before,orders=len(x),moves=len(x)*26,
                replies=len(x)*24,sha=digest(canonical([x,y])))
