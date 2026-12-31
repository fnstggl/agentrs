"""Buy whole words. The device, capacity and future demand stay behind ask()."""
import sys
import numpy as np
from . import host,port
from .records import FIRST,archive,require,digest,canonical,eligible,measure,DESIGNS


def cycle(items):
    out=[]
    for i in range(0,12,3):
        out.extend(items[i:i+3]+items[i:i+1])
    return out


def adapt(x,y,rng):
    triples=np.array(x[3:]).reshape(-1,4)[:,:3]
    hits=(np.array(y[3:]).reshape(-1,4)[:,3].astype(int)^y[0][0])
    incidence=np.eye(20)[triples].sum(1)
    # Smooth close sums, while keeping item coverage comparable.
    gram=incidence.T@incidence+2*np.eye(20)
    center=np.linalg.solve(gram,incidence.T@(1.-2*hits))
    candidates=rng.random((2048,20)).argsort(1)[:,:12].reshape(-1,4,3)
    pred=center[candidates].sum(2)
    count=incidence.sum(0)
    value=-np.abs(pred).sum(1)-.22*count[candidates].sum((1,2))
    i=int(value.argmax())
    return cycle(candidates[i].ravel().tolist()),dict(center=center.tolist(),candidate=i,
                 forecast=pred[i].tolist(),coverage=count.tolist(),utility=float(value[i]))


def play(ask,name,seed):
    require(name in DESIGNS,'buyer')
    if name=='active':
        from .review.rival import active
        return active(ask)
    x,y,events=[],[],[]
    r=np.random.default_rng(seed if name=='browse' else 81814)
    if name=='browse':
        ordinary=host.sessions(r,(30,16)).tolist()
    for j in range(32):
        detail={}
        if j<2:
            word=port.OPEN[j]
        elif name=='browse':
            word=ordinary[j-2]
        elif j==2:
            word=port.DISTINGUISH
        elif name=='cycle' or j==3:
            word=cycle(r.permutation(20).tolist())
        else:
            word,detail=adapt(x,y,r)
        events.append(dict(before=digest(canonical([x,y,word])),proposal=detail))
        reply=ask(word.copy())
        x.append(word.copy())
        y.append(reply)
    return dict(x=x,y=y,events=events,work=dict(candidates=2048*28 if name=='adapt' else 0),
                seed=seed if name=='browse' else 81814)


def acquire(spec,h,pressure,name,seed):
    x,y=[],[]
    def ask(word):
        port.validate(word)
        j=len(x)
        require(j<32 and (j>=2 or word==port.OPEN[j]),'order')
        x.append(word.copy())
        y.append(host.response(spec,h,word,pressure[j]))
        return y[-1].copy()
    a=play(ask,name,seed)
    require(x==a['x'] and y==a['y'] and len(x)==32,'archive')
    return dict(a,sha=digest(canonical([x,y])),moves=576,replies=512,requests=512,orders=32)


def run(name):
    def do(g,k):
        a,c=measure(acquire,*host.device(g,k),host.pressures(g),name,270551+g-FIRST)
        return dict(a,g=g,k=k,cost=c,ok=eligible(c))
    archive('buy-'+name,do)


if __name__=='__main__':
    for name in sys.argv[1:]:
        run(name)
