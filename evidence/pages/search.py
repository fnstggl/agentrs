"""Public-only fitting. Assignment rows contain a rule, marker, and style classes."""
from ctypes import CDLL,c_int,c_void_p
from functools import lru_cache
import numpy as np
from .records import CACHE,require,digest
from . import port


@lru_cache(None)
def native():
    z=CDLL(str(CACHE/'exchange.so'))
    z.exchange.argtypes=[c_int]*7+[c_void_p]*5
    z.exchange.restype=None
    return z


def unpack(a):
    m,b=map(int,a[:2])
    g=sorted(np.flatnonzero(a[2:]==i).tolist()for i in range(4))if m>=2 else []
    s=[m,b,g]
    port.valid(s)
    return s


def pack(s):
    port.valid(s)
    return np.array([*s[:2],*port.assignment(s[2])],dtype='u1')


def simulate(models,words,gap=4):
    a=np.asarray(models)
    x=np.asarray(words,dtype=int)
    require(a.ndim==2 and a.shape[1]==30 and x.ndim==2 and
            x.min()>=0 and x.max()<=223 and len(a)*x.size<50000000,'simulation')
    result=np.zeros((len(a),*x.shape),'u1')
    used=np.zeros(result.shape[:2],'i2')
    held=np.zeros_like(used)
    kind=a[:,:1]
    for j,col in enumerate(x.T):
        i=col//8
        h=col%8+1
        v=a[:,2+i]
        test=((kind==1)&(i==a[:,1:2]))|((kind>=2)&(v!=held))
        z=used+h+gap*(test&(used!=0))
        new=z>12
        held=np.where(new|(used==0)|(kind==2),v,held)
        used=np.where(new,h,z)
        result[:,:,j]=new
    return result


def simple_bank(x,y):
    a=np.zeros((28,30),'u1')
    a[1:,0]=1
    a[:,1]=np.arange(28)
    t=(simulate(a,x)!=y).sum((1,2))
    loss=np.minimum(t,np.size(y)-t)
    adj=loss.copy()
    adj[0]-=2
    return a,loss,int(adj.argmin())


def grouped(x,y,chains,steps,kind,seed,size=7,gap=4):
    a,b=np.ascontiguousarray(x,'u1'),np.ascontiguousarray(y,'u1')
    require(1<=len(a)<=32 and a.shape==b.shape==(len(a),6) and 2<=size<=7 and
            1<=gap<=8 and a.max()<32*size and b.max()<=1 and 0<chains<=512 and
            1<=steps<=100000 and kind in (0,1,2),'native')
    q=np.empty((2*chains,28),'u1')
    t=np.empty(2*chains,'i4')
    bill=np.zeros(5,'u8')
    native().exchange(len(a),gap,size,chains,steps,kind,seed,
                      *(u.ctypes.data for u in (a,b,q,t,bill)))
    m=np.zeros((len(q),30),'u1')
    m[:,0]=np.repeat([2,3],chains)
    # Quotient arbitrary group names by first appearance.
    v=q[:,:4*size]
    ix=np.stack([(v==i).argmax(1)for i in range(4)],axis=1)
    m[:,2:2+4*size]=np.take_along_axis(ix.argsort(1).argsort(1),v,axis=1)
    require(all(np.all((v==j).sum(1)==size)for j in range(4)) and
            int(bill[0])==2*chains*steps,'allocation')
    errors=(simulate(m,a,gap)!=b).sum((1,2))
    require(np.array_equal(t,np.minimum(errors,b.size-errors)),'matched loss')
    return m,t,bill.tolist()


def pool(x,y,chains=48,steps=1536,kind=0,seed=33082,force=False):
    port.check(x,y)
    a,t,best=simple_bank(x,y)
    stop=not force and int(t[best])*100<12*np.size(y)
    bill=[0]*5
    if not stop:
        q,z,bill=grouped(x,y,chains,steps,kind,seed)
        a=np.vstack((a,q))
        t=np.r_[t,z]
    w=dict(chains=chains,steps=steps,kind=kind,seed=seed,force=force,stop=stop,
           simple=best,rates=bill,ticks=int(np.size(y)*(len(a)+bill[0])),
           proposals=digest(a.tobytes()),errors=t.tolist())
    return a,t,w


def posterior(a,t,x,y,temperature=.8):
    idx=np.unique(a,axis=0,return_index=True)[1]
    adj=t.copy()
    adj[0]-=2
    adj[:28]-=7
    idx=idx[np.argsort(adj[idx],kind='stable')]
    z=simulate(a[idx],x)
    flip=(z!=y).sum((1,2))*2>np.size(y)
    weight=np.exp((adj[idx[0]]-adj[idx])/temperature)
    return idx,flip,weight/weight.sum()


def synthetic(n=64,length=12):
    r=np.random.default_rng(33084)
    q=r.integers(224,size=(n,length))
    u=r.random((n//2,length))<.60
    v=q[:n//2]
    for j in range(1,length):
        v[u[:,j],j]=8*(v[u[:,j],j-1]//8)+v[u[:,j],j]%8
    return q


def solve(x,y,chains=48,steps=1536,kind=0):
    bank,t,w=pool(x,y,chains,steps,kind,33082+kind)
    idx,f,p=posterior(bank,t,x,y)
    z=simulate(bank[idx],synthetic())[:,:,1:].reshape(len(idx),-1)^f[:,None]
    a=z*2.-1.
    value=a@(p@a)
    j=int(idx[value.argmax()])
    return unpack(bank[j]),dict(w,minimum=unpack(bank[int(t.argmin())]),winner=j,
            subset=idx.tolist(),flip=f.tolist(),forecast=digest(z.tobytes()),
            utility=digest(value.tobytes()),ticks=int(w['ticks']+len(idx)*(np.size(y)+64*12)))


def simple(x,y,method):
    port.check(x,y)
    a,t,j=simple_bank(x,y)
    if method in ('old','simple'):
        return unpack(a[0 if method=='old'else j]),dict(loss=t.tolist(),ticks=int(np.size(y)*28))
    require(method in ('library','random'),'simple')
    fixed=method=='library'
    steps=32768 if fixed else 65536
    seed=33085 if fixed else 33086+len(x)
    bank,cost,w=pool(x,y,1,steps,2,seed,True)
    cost[0]-=2
    cost[:28]-=7
    return unpack(bank[cost.argmin()]),w
