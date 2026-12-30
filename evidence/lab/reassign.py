"""Compare discrete circuits after exact cold readout optimization.

The choice uses a prediction vector on unlabelled proxy inputs. Every
candidate replaces one part of the deployed program, not its prediction.
"""
import numpy as np
from .indicator import check,ridge
from .mixture import SPEC,design,proxy,normalize,feature_ids
from .indicator import raw_flags


def marginal(x,y,f,g,target,paid):
    """Enumerate one addition to the shared columns x, g.

    f is the full design on purchased words. paid is the corresponding
    full design on unlabelled words. g holds the current proxy columns.
    """
    k=x.shape[1]
    w=ridge(x,y)
    a=x.T@x+np.eye(k)
    response=np.linalg.inv(a)
    offset=response.sum(axis=1)
    d=response@(x.T@f)
    d+=np.outer(offset/offset.sum(),1-d.sum(axis=0))
    delta=f-x@d
    alpha=((y-x@w)@delta+w@d)/(np.sum(delta*delta,axis=0)+np.sum(d*d,axis=0)+1)
    innovation=paid-g@d
    error=target-g@w
    # Improvement on the proxy after a cold refit. No proxy replies used.
    return (2*error@innovation-alpha*np.sum(innovation*innovation,axis=0))*alpha


def select(rows,target,initial=None,sweeps=1):
    x=design([w for w,_ in rows])
    y,_=normalize(rows)
    g=proxy()[1]
    fixed=feature_ids(raw_flags()) if initial is None else list(initial)
    check(len(set(fixed))==len(fixed) and 2<=len(fixed)<=16)
    log=[]
    def choose(incumbents,replace):
        gain=marginal(x[:,incumbents],y,x,g[:,incumbents],target,g)
        gain[incumbents]=-np.inf
        j=int(np.argmax(gain))
        old=0 if replace is None else gain[replace]
        if replace is not None and gain[j]-old<=1e-9:
            j=replace
        log.append([replace,j,float(gain[j]-old)])
        return j
    while len(fixed)<16:
        fixed.append(choose(fixed,None))
    for _ in range(sweeps):
        for i in range(16):
            fixed[i]=choose(fixed[:i]+fixed[i+1:],fixed[i])
    return tuple(SPEC[j] for j in fixed),log
