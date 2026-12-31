"""Supplied thermal search of posted rotation and reference bindings."""
from ctypes import CDLL,c_int,c_void_p
from functools import lru_cache
import numpy as np
from . import port
from .records import CACHE,require,digest
from .compile import READ,MUL


@lru_cache
def native():
    c=CDLL(str(CACHE/'invert.so'))
    c.invert.argtypes=[c_int]*6+[c_void_p]*6
    c.invert.restype=c_int
    c.forecast.argtypes=[c_int]*3+[c_void_p]*5
    c.forecast.restype=None
    return c


def pack(s):
    port.valid(s)
    a=np.zeros(37,np.int32)
    a[0]=s[0]
    for j,row in enumerate(s[1:]):
        if row:
            a[1+12*j:13+12*j]=row
    return a


def unpack(a):
    m=int(a[0])
    s=[m]+[a[1+12*j:13+12*j].tolist() if j<m else [] for j in range(3)]
    port.valid(s)
    return s


def simulate(models,words):
    a,w=np.asarray(models),np.asarray(words)
    require(a.ndim==2 and a.shape[1]==37 and a.dtype.kind=='i' and len(a)>0
            and a.min()>=0 and a.max()<=23 and a[:,0].max()<=3 and a[:,13:].max()<=1
            and w.ndim==2 and len(w)>0 and 1<=w.shape[1]<=16 and w.dtype.kind=='i'
            and w.min()>=0 and w.max()<117 and a.size+w.size+w.size*len(a)<=48000000,'rollout')
    a=np.ascontiguousarray(a,np.int32)
    w=np.ascontiguousarray(w,np.int32)
    z=np.empty((len(a),*w.shape),np.int32)
    native().forecast(len(a),*w.shape,READ.ctypes.data,MUL.ctypes.data,
                      a.ctypes.data,w.ctypes.data,z.ctypes.data)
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


def pool(x,y,chains,steps,style=0,seed=741068,force=False):
    port.check(x,y)
    require(1<=chains<=128 and 4<=steps<=50000 and style in (0,1,2),'limits')
    w=np.array(x,np.int32)
    h=np.array(y,np.float64)
    a=np.empty((2*chains+1,37),np.int32)
    log=np.empty((len(a),5))
    n=native().invert(len(x),chains,steps,style,seed,int(force),READ.ctypes.data,MUL.ctypes.data,
                      w.ctypes.data,h.ctypes.data,a.ctypes.data,log.ctypes.data)
    require(n in (1,len(a)),'incomplete')
    a=a[:n].copy()
    logs=log[:n].tolist()
    w=dict(chains=chains,steps=steps,seed=seed,style=style,force=force,logs=logs,
           visits=digest(a.tobytes()),evaluations=int(log[:n,2].sum()),
           ticks=int(log[:n,4].sum()))
    return a,log[:n,0],w


def behavior(row):
    # Repeated f for central motion never changes a product.
    # If all generators commute, switches also have no effect.
    a=row.copy()
    if a[0]>=2:
        p=a[1:13]
        visible=np.any(MUL[p[:,None],p]!=MUL[p,p[:,None]],1)
        a[13:25]*=visible
        if not visible.any():
            if not p.any():
                a[0]=1
                a[25:]=0
                return a
            a[25:]=0
        if not a[25:].any():
            a[0]=2
    elif a[0]==1 and a[1:13].tolist()==list(range(1,13)):
        a[:]=0
    return a


def shortlist(a,loss):
    adjusted=loss-(a[:,0]<=1)*3.5+(a[:,0]==3)*1.25
    idx=np.unique([behavior(r) for r in a],axis=0,return_index=True)[1]
    return idx[np.argsort(adjusted[idx],kind='stable')],adjusted


def solve(x,y,chains=24,steps=4800,style=0):
    a,loss,w=pool(x,y,chains,steps,style,741068+style)
    keep,c=shortlist(a,loss)
    best=keep[0]
    ids=keep[:24]
    gain,b,_=calibrate(a[ids],x,y)
    r=np.random.default_rng(608421)
    z=simulate(a[ids],r.integers(117,size=(64,14))).reshape(len(ids),-1)
    forecasts=z*gain[:,None]+b[:,None]
    weights=np.exp((c[best]-c[ids])/.55)
    risk=[]
    for v in forecasts:
        err=np.minimum(2.,np.abs(forecasts-v)).mean(1)
        risk.append(float(np.average(err,weights=weights)))
    j=int(ids[np.argmin(risk)])
    return unpack(a[j]),dict(w,index=j,first=int(best),minimum=unpack(a[best]),risk=risk,
                             candidates=ids.tolist(),context=digest(z.tobytes()))


def simple(x,y,arm):
    port.check(x,y)
    if arm=='old':
        return [0,[],[],[]],dict(evaluations=1)
    require(arm in ('random','library'),'arm')
    fixed=arm=='library'
    a,loss,w=pool(x,y,24,1200 if fixed else 4800,2,923451 if fixed else 923452+len(x))
    keep,_=shortlist(a,loss)
    return unpack(a[keep[0]]),dict(w,index=int(keep[0]))
