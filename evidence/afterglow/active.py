"""Buy mixed-preset experiments to distinguish still plausible models."""
import numpy as np
from . import port,search
from .records import digest


def decisions(r,x,y,w):
    a,cost,log=search.pool(x,y,6,1450,seed=173424+len(x))
    ids,c=search.shortlist(a,cost)
    ids=ids[:10]
    a=a[ids]
    gain,b,_=search.calibrate(a,x,y)
    pred=search.simulate(a,w)*gain[:,None,None]+b[:,None,None]
    weight=np.exp((c[ids[0]]-c[ids])/max(10.,np.ptp(c[ids])/4))
    weight/=weight.sum()
    mean=np.einsum('ijk,i->jk',pred,weight)
    value=np.einsum('ijk,i->jk',(pred-mean)**2,weight)
    # Downweight redundant evidence within an order. Balance preset exposures.
    criterion=np.log1p(value/.64).sum(1)
    seen=np.bincount(np.ravel(x[2:]).astype(int)>>10,minlength=8)
    counts=np.eye(8)[w>>10].sum(1)
    criterion+=2.5*(np.log(3+seen+counts)-np.log(3+seen)).sum(1)
    j=int(criterion.argmax())
    return j,dict(forecast=mean[j].tolist(),selection=j,candidates=digest(w.tobytes()),
                  criterion=digest(criterion.tobytes()),models=[search.unpack(s) for s in a],
                  logits=weight.tolist(),work=log,expected=float(criterion[j]))


def buyer(ask):
    seed=917535
    r=np.random.default_rng(seed)
    x,y,events=[],[],[]
    for j in range(32):
        if j<2:
            cmd=port.OPEN[j].copy()
            log=dict(forecast=[0.]*5+[0. if not j else 40.])
        elif j==2:
            cmd=[1023,31]+r.integers(8192,size=4).tolist()
            b=sum(y[0])/6
            log=dict(forecast=[y[1][-1]]+[b]*5)
        else:
            w=r.integers(8192,size=(256,6))
            idx,log=decisions(r,x,y,w)
            cmd=w[idx].tolist()
        events.append(log)
        x.append(cmd)
        y.append(ask(cmd))
    return dict(x=x,y=y,events=events,seed=seed)
