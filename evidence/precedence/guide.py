"""Generate candidate input-to-state bindings before full-script search."""
from functools import lru_cache
import ctypes as ct
import json
import numpy as np
from . import train,forecast,search
from .records import CACHE,require,digest,canonical,measure
from .fit import lag_control
from .compile import emit
from .port import PAIRS

KEYS=np.indices((30,30)).reshape(2,-1).T[None]
RENAME=[PAIRS.index(((u+1)%6,(v+1)%6)) for u,v in PAIRS]


@lru_cache(None)
def native():
    fn=ct.CDLL(str(CACHE/'guide.so')).propose
    fn.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p]
    fn.restype=ct.c_int
    return fn


def priors(history):
    # Reload each parameter release, verify it against the registered history.
    import gzip
    found=json.loads(gzip.decompress(train.path('practice').read_bytes()))[history]
    require(found['g']==history,'practice history')
    out={}
    for n in train.RELEASES:
        d,fee=measure(train.frozen,history,n)
        for m,theta in d.items():
            sig=train.signature(*theta)
            require(sig==found['snapshots'][str(n)][m],'weights')
            out[m,n]=theta,fee
    return out


def offer(x,y,par,kind,starts=6,steps=1024):
    inp=np.array([x])
    bits=np.array([y]) if kind!='blind' else np.zeros_like(inp)
    f=forecast.features(inp,bits,KEYS,30)[0]
    prob=forecast.forward(f,par)[2] if kind!='disabled' else np.full((900,4),.25)
    prob=np.ascontiguousarray(prob)
    require((prob>0).all(),'positive')
    proposal=np.empty((2,starts,30),np.int32)
    scores=np.empty((2,starts,2))
    rc=native()(prob.ctypes.data,69735+len(x),starts,steps,proposal.ctypes.data,scores.ctypes.data)
    require(not rc and np.all(np.sort(proposal,axis=2)==np.arange(30)),'proposals')
    return proposal,dict(logits=train.signature(prob),features=train.signature(f),
                         scores=scores.tolist(),initial=proposal.tolist(),attempts=2*starts*steps)


def infer(x,y,theta,kind,starts=6,steps=2048):
    i,errors,control=lag_control(x,y)
    if control:
        return [i,[]],dict(errors=errors)
    initial,work=offer(x,y,theta,kind,starts)
    terminal=search.solve(x,y,64483,1,starts,steps,initial)
    index=int(terminal[:,31].argmin())
    row=terminal[index].tolist()
    return [row[0],row[1:31]],dict(work,terminal=terminal.tolist(),rank=index,
                evaluations=starts*steps*2,loss=row[31],initial_model=train.signature(*theta))


def issue(spec,work,prefix,edit=''):
    m,p=spec
    if m>=2:
        if edit=='cut':
            spec=[m+2,p]
        elif edit=='sham':
            spec=[m,[RENAME[i] for i in p]]
        elif edit=='restore':
            undo=np.argsort(RENAME).tolist()
            spec=[m,[undo[RENAME[i]] for i in p]]
    return dict(emit(spec),work=work,prefix=prefix,direct=edit=='cut' and m>=2)


def release(x,y,theta,kind,starts=6,steps=2048):
    return issue(*infer(x,y,theta,kind,starts,steps),digest(canonical([x,y])))
