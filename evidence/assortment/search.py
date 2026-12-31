"""Fit a direct ranking or jointly repair an aggregate by one entire ranking per edit."""
import ctypes as ct
from functools import lru_cache
import numpy as np
from .records import CACHE,require,digest
from . import port

N=40320


@lru_cache(None)
def native():
    h=ct.CDLL(str(CACHE/'choice.so'))
    for f in (h.offers,h.gains):
        f.argtypes=[ct.c_int]+[ct.c_void_p]*3
    h.offers.restype=ct.c_int
    h.gains.restype=None
    return h


def table(x,y):
    port.check(x,y)
    require(4<=len(x)<=32,'size')
    q=np.array(x,'u1')
    a=np.empty((N,8),'u1')
    t=np.empty((2,len(q),N),'u1')
    require(native().offers(len(q),q.ctypes.data,a.ctypes.data,t.ctypes.data)==N and
            t.max()<8,'all positions')
    c=y[0].index(6)
    b=np.roll(y,-c,axis=1)
    return a,t,b,x


def support(t,residual):
    w=np.ascontiguousarray(residual>0,'u1')
    require(t.shape==(len(w),N) and t.flags.c_contiguous and t.dtype==np.uint8
            and w.shape==(len(t),8),'alignment')
    s=np.zeros(N,'u1')
    native().gains(len(t),t.ctypes.data,w.ctypes.data,s.ctypes.data)
    return s


def profiles(n,seed):
    return np.random.default_rng(seed).integers(N,size=(n,6))


def count(t,indices):
    # A separate marginal histogram at each purchase.
    v=t[:,indices]
    off=np.arange(v.size//6).reshape(*v.shape[:-1],1)*8
    return np.bincount((v+off).ravel(),minlength=off.size*8).reshape(*v.shape[:-1],8)


def bank(t,y,p):
    return np.stack([np.minimum(count(a,p),y[:,None,:]).sum((0,2)) for a in t],axis=1)


def refine(t,y,s):
    i=np.arange(len(y))
    actual=count(t,s)
    score=int(np.minimum(actual,y).sum())
    steps=[]
    for _ in range(4):
        first=score
        for j in range(6):
            if score==6*len(y):
                break
            old=int(s[j])
            actual[i,t[:,old]]-=1
            gain=support(t,y-actual)
            b=int(gain.argmax())
            if gain[b]==gain[old]:
                b=old
            score+=int(gain[b])-int(gain[old])
            s[j]=b
            actual[i,t[:,b]]+=1
            steps.append([j,old,b,score,digest(gain.tobytes())])
        if score==6*len(y) or score==first:
            break
    require(score==np.minimum(actual,y).sum(),'increment')
    return score,s,steps


def initial():
    return [0,[list(range(8)) for _ in range(6)]],dict(trials=1)


def solve(data,method):
    ranks,t,y,x=data
    n=len(y)
    direct=y[np.arange(n)[:,None],t[0]].sum(0)
    j=int(direct.argmax())
    high=int(direct[j])
    selected=[0,[ranks[j].tolist() for _ in range(6)]]
    log=dict(trials=N,direct=j,hits=high,single=digest(direct.astype('<i4').tobytes()))
    if method=='one':
        return selected,log
    require(method in ('library','random','climb'),'method')
    seed=517107+n if method=='random' else 815201
    p=profiles(2048,seed)
    v=bank(t,y,p)
    log.update(seed=seed,trials=N+v.size,votes=digest(v.astype('<i4').tobytes()))
    if method=='climb':
        log['starts']=[]
        # A law that has no feasible individual choices on a row is impossible.
        modes=[k for k,a in enumerate(t) if all(
            np.all((b==0)|(np.bincount(row,minlength=8)>0)) for b,row in zip(y,a))]
        by_last={}
        for word,b in zip(x,y):
            if 0 in modes and by_last.setdefault(word[-1],b.tolist())!=b.tolist():
                modes.remove(0)
        log['modes']=modes
        require(modes,'no supported law')
        for k in modes:
            for idx in np.argsort(-v[:,k],kind='stable')[:8]:
                m,r,steps=refine(t[k],y,p[idx].copy())
                log['starts'].append([k,int(idx),int(v[idx,k]),steps])
                log['trials']+=len(steps)*N
                if m>high:
                    high=m
                    selected=[k,ranks[r].tolist()]
    else:
        idx,k=map(int,np.unravel_index(int(v.argmax()),v.shape))
        if v[idx,k]>high:
            high=int(v[idx,k])
            selected=[k,ranks[p[idx]].tolist()]
    log['hits']=high
    return selected,log
