"""Cold likelihood, reheated search, random syntax and fixed library."""
from ctypes import CDLL,c_int,c_void_p
from functools import lru_cache
import numpy as np
from . import port
from .records import CACHE,require,digest


@lru_cache
def native():
    c=CDLL(str(CACHE/'pool.so'))
    c.pool.argtypes=[c_int,c_void_p,c_void_p]+[c_int]*4+[c_void_p]*2
    c.pool.restype=c_int
    c.simulate.argtypes=[c_int]*3+[c_void_p]*3
    c.simulate.restype=None
    return c


def pack(s):
    port.valid(s)
    m,r,d=s
    a=np.zeros(86,np.int32)
    a[0]=m
    if r:
        a[1:6 if m==1 else 81]=np.ravel(r)
    if d:
        a[81:]=d
    return a


def unpack(a):
    m=int(a[0])
    rows=[] if not m else [a[1:6].tolist()] if m==1 else a[1:81].reshape(8,10).tolist()
    s=[m,rows,a[81:].tolist() if m==3 else []]
    port.valid(s)
    return s


def simulate(models,words):
    a,w=np.asarray(models),np.asarray(words)
    require(a.ndim==2 and a.shape[1]==86 and a.dtype.kind=='i' and len(a)>0
            and a.min()>=0 and a.max()<=4 and a[:,0].max()<=3 and w.ndim==2
            and len(w)>0 and 1<=w.shape[1]<=16 and w.dtype.kind=='i' and w.min()>=0
            and w.max()<8192 and a.size+w.size+w.size*len(a)<=48000000,'rollout')
    a=np.ascontiguousarray(a,np.int32)
    w=np.ascontiguousarray(w,np.int32)
    z=np.empty((len(a),*w.shape),np.int32)
    native().simulate(len(a),*w.shape,a.ctypes.data,w.ctypes.data,z.ctypes.data)
    return z


def calibrate(a,x,y):
    z=simulate(a,x).reshape(len(a),-1)
    c=z.mean(1)
    v=np.ravel(y)
    d=z-c[:,None]
    ss=(d*d).sum(1)
    gain=(d*(v-v.mean())).sum(1)/np.where(ss,ss,1)
    b=v.mean()-gain*c
    err=(z*gain[:,None]+b[:,None]-v)**2
    return gain,b,err.sum(1)


def pool(x,y,chains,steps,style=0,seed=862491):
    port.check(x,y)
    require(1<=chains<=128 and 1<=steps<=50000 and style in (0,1,2),'limits')
    w=np.array(x,np.int32)
    h=np.array(y,np.float64)
    a=np.empty((2*chains+1,86),np.int32)
    log=np.empty((len(a),5))
    n=native().pool(len(x),w.ctypes.data,h.ctypes.data,seed,chains,steps,style,
                    a.ctypes.data,log.ctypes.data)
    require(n in (1,len(a)),'incomplete')
    a=a[:n].copy()
    a[a[:,0]==2,81:]=0
    if a[0,1:6].tolist()==list(range(5)):
        a[0]=0
    logs=log[:n].tolist()
    w=dict(chains=chains,steps=steps,seed=seed,style=style,logs=logs,
           visits=digest(a.tobytes()),evaluations=int(log[:n,2].sum()),
           orders=int(log[:n,4].sum()))
    return a,log[:n,0],w


def shortlist(a,loss):
    # One vote per canonical program. Static solutions get a complexity bonus.
    adjusted=loss-((a[:,0]<=1)*42.)+(a[:,0]==3)*4.
    idx=np.unique(a,axis=0,return_index=True)[1]
    return idx[np.argsort(adjusted[idx],kind='stable')],adjusted


def solve(x,y,chains=14,steps=5200,style=0):
    a,loss,w=pool(x,y,chains,steps,style,862491+style)
    keep,c=shortlist(a,loss)
    best=keep[0]
    ids=keep[:16]
    gain,b,_=calibrate(a[ids],x,y)
    # Central proposal on synthetic public contexts. No real goals enter.
    r=np.random.default_rng(782308)
    z=simulate(a[ids],r.integers(8192,size=(64,14))).reshape(len(ids),-1)
    forecasts=z*gain[:,None]+b[:,None]
    weights=np.exp((c[best]-c[ids])/5.)
    risk=[]
    for v in forecasts:
        err=np.minimum(8.,np.abs(forecasts-v)).mean(1)
        risk.append(float(np.average(err,weights=weights)))
    j=int(ids[np.argmin(risk)])
    return unpack(a[j]),dict(w,index=j,first=int(best),minimum=unpack(a[best]),risk=risk,
                             candidates=ids.tolist(),context=digest(z.tobytes()))


def simple(x,y,arm):
    port.check(x,y)
    if arm=='old':
        return [0,[],[]],dict(evaluations=1)
    require(arm in ('random','library'),'arm')
    fixed=arm=='library'
    a,loss,w=pool(x,y,14,2600 if fixed else 5200,2,710024 if fixed else 710025+len(x))
    keep,_=shortlist(a,loss)
    return unpack(a[keep[0]]),dict(w,index=int(keep[0]))
