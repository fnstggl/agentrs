"""Balance mixed commands and sensors by log predictive volume."""
import numpy as np
from . import port,search
from .records import digest


def decide(r,x,y):
    a,c,log=search.pool(x,y,10,1050,seed=453762+len(x),force=True)
    ids,c=search.shortlist(a,c)
    ids=ids[:16]
    g,b,_=search.calibrate(a[ids],x,y)
    w=r.integers(117,size=(256,8))
    # Reserve part of the menu for repeated and reversed pairs.
    for i in range(80):
        j,k=r.choice(12,2,replace=False)+1
        w[i]=9*np.array([j,k,k,j,0,j,k,0])+r.integers(9,size=8)
    z=search.simulate(a[ids],w)*g[:,None,None]+b[:,None,None]
    weight=np.exp((c[ids[0]]-c[ids])/2.)
    weight/=weight.sum()
    mean=np.einsum('ijk,i->jk',z,weight)
    centered=(z-mean)*np.sqrt(weight)[:,None,None]
    cov=np.einsum('ijk,ijl->jkl',centered,centered)
    value=np.linalg.slogdet(cov/.1024+np.eye(8))[1]
    j=int(np.argmax(value))
    return w[j].tolist(),dict(selection=j,forecast=mean[j].tolist(),gain=float(value[j]),
              menu=digest(w.tobytes()),score=digest(value.tobytes()),visits=log,
              indices=ids.tolist(),bank=[search.unpack(row)for row in a[ids]],weights=weight.tolist())


def buyer(ask):
    seed=819309
    r=np.random.default_rng(seed)
    x,y,events=[],[],[]
    # Expose each rotation once before challenging ambiguous flags.
    scans=[]
    for i in range(2,13):
        w=r.permutation(9)[:8].tolist()
        w[0]+=9*i
        scans.append(w)
    for j in range(32):
        if j<13:
            w=(port.OPEN+scans)[j].copy()
            if j:
                bias=sum(y[0][l]for l in (1,2,3,5,6))/5
                log=dict(forecast=[bias]*8)
            else:
                log=dict(forecast=[1.,0.,0.,0.,1.,0.,0.,1.])
        else:
            w,log=decide(r,x,y)
        x.append(w)
        events.append(log)
        y.append(ask(w))
    return dict(x=x,y=y,events=events,seed=seed)
