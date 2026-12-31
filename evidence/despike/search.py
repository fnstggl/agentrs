"""Pooled likelihood and medoid estimates on median trees."""
from ctypes import CDLL,c_int,c_void_p
from functools import lru_cache
import numpy as np
from .records import require,CACHE,digest,canonical
from . import port


@lru_cache(None)
def library():
    obj=CDLL(str(CACHE/'majority.so'))
    obj.grouped.argtypes=[c_int]*5+[c_void_p]*6
    obj.grouped.restype=None
    return obj


def simulate(specs,a):
    out=np.empty((len(specs),len(a)),np.uint8)
    for i,s in enumerate(specs):
        if len(s)==1:
            out[i]=a[:,s[0][0]]
        else:
            groups=np.asarray(s)
            m,n=groups.shape
            inside=np.partition(a.T[groups],n//2,axis=1)[:,n//2]
            out[i]=np.partition(inside,m//2,axis=0)[m//2]
    return out


def lags(a,b):
    return np.minimum((a!=b[:,None]).sum(0),(a!=7-b[:,None]).sum(0))


def generate(a,b,chains,count,kind,seed):
    require(1<=len(b)<=128 and a.shape==(len(b),32) and
            a.dtype==b.dtype==np.uint8 and b.shape==(len(a),) and
            a.flags.c_contiguous and b.flags.c_contiguous and
            a.max()<=7 and b.max()<=7 and kind in (0,1,2) and
            1<=chains<=256 and 1<=count<=100000,'native call')
    # A level unique to one position provides stronger matching evidence.
    matches=a==np.where(port.choose_sign(a[:8,0],b[:8]),7-b,b)[:,None]
    prior=np.ascontiguousarray((matches/(.25+matches.sum(1)[:,None])).sum(0))
    q=np.empty((2*chains,16),np.int32)
    e=np.empty(2*chains,np.int32)
    bill=np.zeros(6,np.uint64)
    library().grouped(len(b),chains,count,kind,seed,
                      *(t.ctypes.data for t in (a,b,prior,q,e,bill)))
    bank=[]
    for row in q:
        w=int(row[0])
        s=sorted(sorted(g)for g in row[1:].reshape(-1,w).tolist())
        port.valid(s)
        bank.append(s)
    z=simulate(bank,a)
    require(np.array_equal(np.minimum((z!=b).sum(1),(z!=7-b).sum(1)),e),'score replay')
    require(bill[0]==2*chains*count,'evaluation count')
    return bank,e.tolist(),bill.tolist()


def pool(x,y,chains=48,count=3072,kind=0,seed=93011,force=False):
    port.check(x,y)
    a,b=port.windows(x),np.asarray(y,'u1').ravel()
    loss=lags(a,b)
    best=int(loss.argmin())
    specs=[[[best]]]
    errors=[int(loss[best])]
    stop=not force and errors[0]*20<=3*len(b)
    draws=[0]*6
    if not stop:
        q,e,draws=generate(a,b,chains,count,kind,seed)
        specs.extend(q)
        errors.extend(e)
    work=dict(chains=chains,count=count,kind=kind,seed=seed,force=force,stop=stop,
              rates=draws,errors=errors,lag=best,proposals=digest(canonical(specs)),
              ticks=len(b)*(32+draws[0]+len(specs)-1))
    return specs,np.asarray(errors),work


def posterior(x,y,specs,loss,scale=1.):
    seen=set()
    idx=[]
    for j,s in enumerate(specs):
        k=tuple(map(tuple,s))
        if k not in seen:
            idx.append(j)
            seen.add(k)
    adjusted=loss.copy()
    adjusted[0]-=6
    idx=sorted(idx,key=lambda j:(adjusted[j],j))
    bank=[specs[j]for j in idx]
    z=simulate(bank,port.windows(x))
    b=np.asarray(y,'u1').ravel()
    flip=(z==7-b).sum(1)>(z==b).sum(1)
    p=np.exp((adjusted[idx[0]]-adjusted[idx])/scale)
    return bank,flip,p/p.sum(),idx


def solve(x,y,chains=48,count=3072,kind=0):
    s,t,w=pool(x,y,chains,count,kind,93011+kind)
    bank,flip,p,idx=posterior(x,y,s,t)
    r=np.random.default_rng(93016)
    u=r.integers(8,size=(512,32))
    same=r.random((256,32))<.65
    for i in range(1,32):
        u[256:,i]=np.where(same[:,i],u[256:,i-1],u[256:,i])
    z=simulate(bank,u)
    bits=np.where(flip[:,None],7-z,z)
    votes=np.stack([p@(bits==v)for v in range(8)])
    scores=votes[bits,np.arange(len(u))].mean(1)
    j=int(scores.argmax())
    return bank[j],dict(w,minimum=s[int(t.argmin())],winner=idx[j],subset=idx,
                        forecast=digest(bits.tobytes()),utility=digest(scores.tobytes()),
                        ticks=w['ticks']+len(bank)*(len(u)+len(x)*4))


def simple(x,y,method):
    port.check(x,y)
    a,b=port.windows(x),np.asarray(y,'u1').ravel()
    err=lags(a,b)
    if method in ('old','lag'):
        h=0 if method=='old' else int(err.argmin())
        return [[h]],dict(loss=err.tolist(),ticks=32*len(b))
    require(method in ('library','random'),'simple')
    fixed=method=='library'
    # Fixed members and ordering depend only on the fixed seed.
    # Random draws have a separate seed indexed by observations available.
    s,t,w=pool(x,y,1,32768 if fixed else 65536,2,93018 if fixed else 93020+len(x),True)
    t[0]-=6
    return s[int(t.argmin())],w
