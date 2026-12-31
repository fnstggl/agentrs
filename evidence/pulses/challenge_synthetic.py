"""Reproduce off-panel engineering fixtures without simulator dependencies."""
from hashlib import sha256
import json
from random import Random

import numpy as np
if __package__:
    from . import star as c
else:
    import star as c


def raw(kind,w,word):
    # Direct predecessor walk, independent of the solver's form builder.
    value=0
    for index,token in enumerate(word):
        current=w[token%16]*(-1 if token&16 else 1)
        previous=0
        if kind in ('Follow','Bridge'):
            for other in reversed(word[:index]):
                if ((other^token)>>5)==int(kind=='Bridge'):
                    previous=w[other%16]*(-1 if other&16 else 1)
                    break
        value+=(current-previous)**2
    return value/1024


def digest(value):
    return sha256(json.dumps(value,allow_nan=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def fixture(seed,law,anchor,n):
    # The engineering seeds, generator and draw order are independent of the pilot.
    r=Random(seed)
    hidden=[r.choice([-1,1])*r.randrange(8,33) for _ in range(16)]
    if anchor:
        hidden[0]=anchor
    zero,unit=r.uniform(30,50),r.uniform(.9,1.1)
    sign=r.choice([-1,1])
    if law in ('Plain','Invert'):
        sign=1 if law=='Plain' else -1
        hidden=[8]*8+[24]*8
    if law=='Rotate':
        hidden=np.roll([8]*8+[24]*8,-r.randrange(1,16)).tolist()
    def ask(word):
        clean=sign*(zero+unit*raw(law,hidden,word))
        return clean+r.gauss(0,.14)
    data=c.probe(ask)
    trial=dict(seed=seed,kind=law,root=hidden[0],actions=data['work']['actions'],
               tape=digest([data['x'],data['y']]),goals=n)
    ready={}
    for m in (16,32):
        x,y=data['x'][:m],data['y'][:m]
        kind,guess,bill=c.fit(x,y)
        observed=np.array([raw(kind,guess,t) for t in x])
        centered=observed-observed.mean()
        estimated_sign=1 if y[0]>=0 else -1
        slope=(centered@(np.array(y)-np.mean(y))+estimated_sign)/(1+centered@centered)
        bias=np.mean(y)-slope*observed.mean()
        ready[m]=kind,guess,bias,slope,bill
    gen=Random(seed+50000001)
    words=[[gen.randrange(64) for _ in range(gen.randrange(12,17))] for _ in range(n)]
    target=np.array([sign*(zero+unit*raw(law,hidden,t)) for t in words])
    for m,(kind,guess,bias,slope,bill) in ready.items():
        out=np.array([bias+slope*raw(kind,guess,t) for t in words])
        err=abs(out-target)
        truth=hidden if hidden[0]>0 else [-v for v in hidden]
        trial[str(m)]=dict(hits=int((err<=.75).sum()),mae=round(float(err.mean()),8),
            maximum=round(float(err.max()),8),identified=kind==law and guess==truth,
            deployed=[kind,guess],assessed=bill.get('judged',bill.get('static_fits')))
    return trial


def run():
    short=[fixture(6218119,k,None,128) for k in ('Plain','Invert','Rotate')]
    short+=[fixture(6218119+h,k,h,128) for k in c.KINDS for h in (8,12,17,23,30,32)]
    extra=[fixture(50000000+97*i,k,None,256) for i in range(15) for k in c.KINDS]
    return dict(initial=short,additional=extra)


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,allow_nan=False,separators=(',',':')))
