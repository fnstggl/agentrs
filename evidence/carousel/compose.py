"""Rerank edits after each binding is installed. Keep full paths and every prefix."""
from ctypes import CDLL,c_int,c_void_p
from functools import lru_cache
import numpy as np
from . import edits,credit,port,train
from .records import CACHE,require,digest

MENU=np.vstack([edits.SINGLES,edits.PAIRS])
EFFECT=np.zeros((len(MENU),15),np.int8)
for idx,row in enumerate(MENU):
    for i in row:
        if i:
            EFFECT[idx,(i-1)//2]=1+(i-1)%2


@lru_cache(None)
def kernel():
    fn=CDLL(str(CACHE/'compose.so')).compose
    fn.restype=None
    fn.argtypes=[c_int]*3+[c_void_p]*4
    return fn


def simulate(rows,masks,x):
    port.valid([0,rows])
    orders=np.asarray(x)
    require(orders.dtype.kind=='i' and orders.ndim==2 and orders.shape[1] in (6,9,12) and
            0<len(orders)<=256 and (orders>=0).all() and
            (orders[:,:-1]<8).all() and (orders[:,-1]<13).all(),'words')
    require(masks.ndim==2 and 0<len(masks)<=1000 and masks.shape[1]==15 and
            masks.dtype.kind=='i' and (masks>=0).all() and (masks<=2).all(),'masked contact')
    x=np.ascontiguousarray(orders,np.int8)
    m=np.ascontiguousarray(masks,np.int8)
    t=np.array([[0]+row for row in rows],np.int8)
    z=np.empty((len(m),len(x)),np.int8)
    kernel()(len(m),len(x),x.shape[1],t.ctypes.data,m.ctypes.data,x.ctypes.data,z.ctypes.data)
    return z


def sparse(mask):
    return [2*k+int(a) for k,a in enumerate(mask) if a]


def expand(rows,y,x,current):
    masks=np.where(EFFECT,EFFECT,current)
    raw=simulate(rows,masks,x)
    heads=credit.calibration(raw[None],y[None])[0]
    pred=(raw+heads[:,None])%7
    f=credit.describe(MENU[None],pred[None],y[None])
    hits=(pred==y).sum(1)
    return masks,pred,heads,f,hits


def values(method,f,params,last):
    if method in ('paid','random'):
        return f[0,:,3]
    s=f[0]@params['single']
    if last:
        return s[:,int(method=='exchange')]
    if method=='marginal':
        return s[MENU[:,0],0]+s[MENU[:,1],0]
    return (f[0]@params['joint'])[:,int(method=='exchange')]


def path(h,method,rows,x,y,loader=train.load):
    r=np.random.default_rng([248911,len(x)])
    params=loader(h,100) if method not in ('random','paid') else None
    current=np.zeros(15,np.int8)
    seq=[[]]
    events=[]
    cumulative=[0.]
    counts=[]
    y=np.array(y)
    for step in range(8):
        last=step==7
        masks,pred,heads,f,hits=expand(rows,y,x,current)
        score=values(method,f,params,last)
        valid=(~((EFFECT>0)&(current>0)).any(1))&((EFFECT>0).sum(1)==(1 if last else 2))
        ids=np.flatnonzero(valid)
        a=int(r.choice(ids) if method=='random' else ids[np.round(score[ids],12).argmax()])
        if not step:
            counts.append(int(hits[0]))
        require(hits[0]==counts[-1],'successor')
        current=masks[a]
        counts.append(int(hits[a]))
        seq.append(sparse(current))
        cumulative.append(cumulative[-1]+float(score[a]))
        events.append(dict(candidates=len(ids),attempts=len(masks),index=a,head=int(heads[a]),
                           forecasts=digest(pred.tobytes()),score=digest(score[ids].tobytes()),
                           feature=digest(f.tobytes()),step=float(score[a])))
    return dict(programs=seq,events=events,agreements=counts,cumulative=cumulative,
                parameter=train.seal(params) if params else None,
                best=int(np.round(cumulative,12).argmax()),paid=int(np.argmax(counts)))
