"""Search over competing geometry, delayed attraction and color assignments."""
from ctypes import CDLL,c_int,c_void_p
from functools import lru_cache
import numpy as np
from . import port
from .records import CACHE,require,digest


@lru_cache
def native():
    lib=CDLL(str(CACHE/'locate.so'))
    lib.locate.argtypes=[c_int]*6+[c_void_p]*5
    lib.render.argtypes=[c_int]*3+[c_void_p]*3
    lib.render.restype=lib.locate.restype=None
    return lib


def pack(s):
    port.valid(s)
    b,c,h=s
    require(b or len(h)==8,'eight centers for native simulation')
    a=np.zeros(18,np.int32)
    a[:2]=b,c
    if h:
        a[2:10],a[10:]=np.array(h).T
    return a


def unpack(a):
    b,c=map(int,a[:2])
    s=[b,c,[] if b else np.array([a[2:10],a[10:]]).T.tolist()]
    port.valid(s)
    return s


def simulate(models,words):
    w=port.encode(words)
    a=np.asarray(models)
    require(a.ndim==2 and a.shape[1]==18 and a.dtype.kind=='i' and len(a)>0 and
            a.min()>=0 and a.max()<256 and a[:,0].max()<16 and a[:,1].max()<=16
            and a[:,10:].max()<=1 and w.size*len(a)<=50000000,'native')
    a,w=np.ascontiguousarray(a,np.int32),np.ascontiguousarray(w,np.int32)
    z=np.empty((len(a),*w.shape),'u1')
    native().render(len(a),w.size,w.shape[1],a.ctypes.data,w.ctypes.data,z.ctypes.data)
    return z


def pool(x,y,chains=32,count=1024,style=0,seed=372453,force=False):
    port.check(x,y)
    require(1<=chains<=128 and 1<=count<=20000 and style in (0,1,2),'budget')
    a=np.zeros((2*chains+1,18),'i4')
    loss=np.zeros(len(a),'i4')
    bill=np.zeros(5,'u8')
    t,u=np.asarray(x,'i4'),np.asarray(y,'i4')
    native().locate(t.size,chains,count,style,seed,int(force),
                    *(v.ctypes.data for v in (t,u,a,loss,bill)))
    tested,dividers,cases,stop,accepted=bill.tolist()
    n=1 if stop else len(a)
    require(cases==(n-1)*count and dividers==15,'ledger')
    a=a[:n]
    loss=loss[:n]
    v=simulate(a,x)
    error=(v!=u).sum((1,2))
    require(np.array_equal(loss,np.minimum(error,t.size-error)),'forecast')
    w=dict(chains=chains,count=count,style=style,seed=seed,sites=tested,accepted=accepted,
           force=force,dividers=dividers,cases=cases,stop=bool(stop),ticks=(cases+n)*t.size,
           errors=loss.tolist(),proposals=digest(a.tobytes()))
    return a,loss,w


def paths(seed=456781,n=32,length=12):
    r=np.random.default_rng(seed)
    jump=r.integers(256,size=(n,length))
    pos=r.integers(16,size=(n,2))
    q=[pos]
    for d in r.integers(-3,4,size=(length-1,n,2)):
        q.append(np.clip(q[-1]+d,0,15))
    u=np.asarray(q)
    return np.vstack([jump,(u[:,:,0]+16*u[:,:,1]).T])


def posterior(a,loss,x,y,temperature=.95):
    # Repeated optimizer endpoints do not receive repeated votes.
    ids=np.unique(a,axis=0,return_index=True)[1]
    cost=loss-4*(a[:,0]>0)
    ix=ids[np.argsort(cost[ids],kind='stable')]
    z=simulate(a[ix],x)
    polarity=(np.sum(z!=y,axis=(1,2))*2>len(x)*4).astype('u1')
    weights=np.exp((cost[ix[0]]-cost[ix])/temperature)
    return ix,polarity,weights/weights.sum()


def solve(x,y,chains=32,count=1024,style=0,force=False):
    a,loss,w=pool(x,y,chains,count,style,372453+style,force)
    ix,flip,r=posterior(a,loss,x,y)
    z=simulate(a[ix],paths()).reshape(len(ix),-1)^flip[:,None]
    freq=r@z
    risk=np.where(z!=0,1-freq,freq).mean(1)
    j=int(ix[risk.argmin()])
    return unpack(a[j]),dict(w,index=j,first=int(ix[0]),minimum=unpack(a[ix[0]]),
           candidates=ix.tolist(),risk=risk.tolist(),context=digest(np.packbits(z).tobytes()),
           forecasts=int(z.size+4*len(ix)*len(x)))


def simple(x,y,mode):
    port.check(x,y)
    if mode=='old':
        return [8,0,[]],dict(dividers=1)
    if mode=='divider':
        h=np.asarray(x).ravel()%16
        err=((h[None]>=np.arange(1,16)[:,None])!=np.ravel(y)).sum(1)
        score=np.minimum(err,len(h)-err)
        i=min(range(15),key=lambda i:(score[i],abs(i-7),-i))
        return [i+1,0,[]],dict(dividers=15,loss=score.tolist())
    require(mode in ('library','random'),'grammar')
    fixed=mode=='library'
    a,loss,w=pool(x,y,32,128 if fixed else 1024,2,13827 if fixed else 990871+len(x),True)
    ix=int((loss-4*(a[:,0]>0)).argmin())
    return unpack(a[ix]),dict(w,index=ix)
