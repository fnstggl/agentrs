"""Pooled fitting by the geometry of exposed contacts. Public inputs only."""
from ctypes import CDLL,c_int,c_void_p
from functools import lru_cache
import numpy as np
from . import port
from .records import require,CACHE,digest


@lru_cache
def native():
    c=CDLL(str(CACHE/'frontier.so'))
    c.search.argtypes=[c_int]*5+[c_void_p]*4
    c.search.restype=c_int
    c.roll.argtypes=[c_int]*3+[c_void_p]*3
    c.roll.restype=None
    return c


def simulate(a,x):
    z=np.asarray(a)
    w=np.asarray(x)
    require(z.dtype.kind in ('u','i') and z.ndim==3 and z.shape[1:]==(12,8) and 0<len(z)
            and z.min()>=0 and z.max()<=5 and w.dtype.kind in ('u','i') and w.ndim==2 and
            1<=w.shape[1]<=16 and 0<len(w) and w.min()>=0 and w.max()<=119 and
            z.size+w.size+len(z)*w.size<=90_000_000,'rollout')
    b=np.ascontiguousarray(z,np.uint8)
    u=np.ascontiguousarray(w,np.uint8)
    out=np.empty((len(z),*w.shape),np.uint8)
    native().roll(len(b),*w.shape,u.ctypes.data,b.ctypes.data,out.ctypes.data)
    return out


def start(x,y):
    port.check(x,y)
    offset=y[0][0]-4
    u=np.array(x,dtype='i4')
    v=np.array(y,dtype='i4')-offset
    require(-2<=offset<=2 and v.min()>=3 and v.max()<=35,'display')
    base=np.array([port.BASE]*12,dtype='u1')
    hits=int((simulate(base[None],u)==v).sum())
    return u,v,base,dict(offset=offset,base=hits,direct=hits==v.size)


def random(r,count):
    a=np.broadcast_to(port.BASE,(count*3,12,8)).astype('u1')
    a[:count,1:,3:6]=r.integers(3,6,(count,11,3)).max(axis=2,keepdims=True)
    a[count:,1:,:3]=np.array(port.BOTTOM)[r.integers(19,size=(2*count,11))]
    a[count:,1:,3:6]=r.integers(3,6,size=(2*count,11,3))
    a[2*count:,1:,6:]=r.integers(1,3,size=(count,11,2))
    return a


def simple(x,y,arm):
    u,v,h,w=start(x,y)
    if w['direct'] or arm=='old':
        return [0,[]],w
    require(arm in ('library','random'),'method')
    fixed=arm=='library'
    count=4096 if fixed else 24576
    a=random(np.random.default_rng(695152 if fixed else [695153,len(x)]),count)
    hits=(simulate(a,u)==v).sum((1,2))
    i=int(hits.argmax())
    best=[1+i//count,a[i,1:].tolist()] if hits[i]>w['base'] else [0,[]]
    return best,dict(w,index=i,hits=int(hits[i]),n=len(a),bank=digest(a.tobytes()),
                     values=digest(hits.tobytes()))


def fit(u,v,m,reps,steps):
    require(u.shape==v.shape and u.ndim==2 and u.shape[1]==6 and 1<=len(u)<=32 and
            u.min()>=0 and u.max()<120 and v.min()>=3 and v.max()<=35 and
            0<reps<=256 and 1<=steps<=128 and m in (1,2,3),'bounds')
    a=np.ascontiguousarray(u,np.uint8)
    b=np.ascontiguousarray(v,np.uint8)
    z=np.empty((reps,89),np.int32)
    stats=np.zeros(18,np.int64)
    seed=695155+m
    n=native().search(m,len(u),reps,steps,seed,a.ctypes.data,b.ctypes.data,z.ctypes.data,
                      stats.ctypes.data)
    require(n in (0,reps),'size')
    out=np.broadcast_to(port.BASE,(n,12,8)).astype('u1')
    out[:,1:]=z[:n,1:].reshape(n,11,8)
    s=stats.tolist()
    w=dict(seed=seed,reps=reps,steps=steps,counts=s[:12],tried=s[12],
           passes=s[13],intervals=s[14],pruned=s[15],terms=s[16],edits=s[17],
           loss=z[:n,0].tolist(),visits=digest(z[:n].tobytes()))
    return out,w


def pool(u,v,reps,steps):
    parts=[]
    ms=[]
    logs=[]
    for m in (1,2,3):
        a,w=fit(u,v,m,reps,steps)
        parts.append(a)
        ms.extend([m]*len(a))
        logs.append(w)
    require(ms,'all laws eliminated')
    a=np.concatenate(parts)
    pred=simulate(a,u)
    hits=(pred==v).sum((1,2))
    gap=np.abs(pred-v).sum((1,2))
    return a,ms,hits,gap,logs


def solve(x,y,reps=32,steps=16):
    u,v,h,w=start(x,y)
    if w['direct']:
        return [0,[]],dict(w,minimum=[0,[]])
    a,ms,hits,gap,logs=pool(u,v,reps,steps)
    eligible=np.flatnonzero(hits==hits.max())
    first=int(eligible[gap[eligible].argmin()])
    minimum=[ms[first],a[first,1:].tolist()]
    # Predict agreement with the empirical distribution of best visits.
    # Discard copies of identical syntactic solutions for a separate nomination.
    rows,idx=np.unique(a[eligible],axis=0,return_index=True)
    eligible=eligible[idx]
    context=np.random.default_rng(695160).integers(120,size=(80,14))
    predicted=simulate(rows,context).reshape(len(rows),-1)
    scores=[]
    for r in predicted:
        scores.append(int((r==predicted).sum()))
    j=int(eligible[np.argmax(scores)])
    best=[ms[j],a[j,1:].tolist()]
    return best,dict(w,runs=logs,minimum=minimum,index=j,first=first,equal=len(rows),
            hits=hits.tolist(),gap=gap.tolist(),agreement=scores,synthetic=digest(predicted.tobytes()))
