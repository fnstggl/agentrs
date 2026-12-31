"""Public-only fitting. Assignment rows contain a rule, waiver, and route groups."""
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
    z.evaluate.argtypes=[c_int]*4+[c_void_p]*3
    z.evaluate.restype=None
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


def simulate(models,words,gap=3):
    a=np.ascontiguousarray(models,'u1')
    x=np.ascontiguousarray(words,'u1')
    require(a.ndim==2 and a.shape[1]==26 and x.ndim==2 and a[:,2:].max()<=3 and
            1<=gap<=4 and x.max()<96 and 1<=x.shape[1]<=32 and
            len(a)*x.size<50000000,'simulation')
    out=np.empty((len(a),len(x)),'u1')
    native().evaluate(len(a),*x.shape,gap,a.ctypes.data,x.ctypes.data,out.ctypes.data)
    return out


def simple_bank(x,y):
    a=np.zeros((24,26),'u1')
    a[1:,0]=1
    a[:,1]=np.arange(24)
    loss=(simulate(a,x)!=np.abs(y)).sum(1)
    adj=loss.copy()
    adj[0]-=1
    return a,loss,int(adj.argmin())


def grouped(x,y,chains,steps,kind,seed,size=6,gap=3):
    a,b=np.ascontiguousarray(x,'u1'),np.ascontiguousarray(np.abs(y),'u1')
    require(1<=len(a)<=32 and a.shape==(len(a),8) and b.shape==(len(a),) and 2<=size<=6 and
            1<=gap<=4 and a.max()<16*size and b.max()<=8 and 0<chains<=512 and
            1<=steps<=100000 and kind in (0,1,2),'native')
    q=np.empty((2*chains,24),'u1')
    t=np.empty(2*chains,'i4')
    bill=np.zeros(5,'u8')
    native().exchange(len(a),gap,size,chains,steps,kind,seed,
                      *(u.ctypes.data for u in (a,b,q,t,bill)))
    m=np.zeros((len(q),26),'u1')
    m[:,0]=np.repeat([2,3],chains)
    # Quotient arbitrary group names by first appearance.
    v=q[:,:4*size]
    ix=np.stack([(v==i).argmax(1)for i in range(4)],axis=1)
    m[:,2:2+4*size]=np.take_along_axis(ix.argsort(1).argsort(1),v,axis=1)
    require(all(np.all((v==j).sum(1)==size)for j in range(4)) and
            int(bill[0])==2*chains*steps,'allocation')
    errors=(simulate(m,a,gap)!=b).sum(1)
    require(np.array_equal(t,errors),'matched loss')
    return m,t,bill.tolist()


def pool(x,y,chains=48,steps=1536,kind=0,seed=63182,force=False):
    port.check(x,y)
    a,t,best=simple_bank(x,y)
    stop=not force and int(t[best])*100<=16*np.size(y)
    bill=[0]*5
    if not stop:
        q,z,bill=grouped(x,y,chains,steps,kind,seed)
        a=np.vstack((a,q))
        t=np.r_[t,z]
    w=dict(chains=chains,steps=steps,kind=kind,seed=seed,force=force,stop=stop,
           simple=best,rates=bill,ticks=int(np.size(x)*(len(a)+bill[0]+4*chains*int(not stop))),
           proposals=digest(a.tobytes()),errors=t.tolist())
    return a,t,w


def posterior(a,t,temperature=.8):
    idx=np.unique(a,axis=0,return_index=True)[1]
    adj=t.copy()
    adj[0]-=1
    adj[:24]-=4
    idx=idx[np.argsort(adj[idx],kind='stable')]
    weight=np.exp((adj[idx[0]]-adj[idx])/temperature)
    return idx,weight/weight.sum()


def synthetic(n=96):
    r=np.random.default_rng(63184)
    x=r.integers(96,size=(n,12))
    j=r.integers(24,size=(n,16))
    d=r.integers(3,size=j.shape)
    same=r.random(j.shape)<.4
    for i in range(1,16):
        j[same[:,i],i]=j[same[:,i],i-1]
    return x,4*j+d


def neighbors(q):
    if q[0]<2:
        return q[None]
    i,j=np.triu_indices(24,1)
    i,j=i+2,j+2
    take=q[i]!=q[j]
    i,j=i[take],j[take]
    a=np.tile(q,(len(i)+1,1))
    rows=np.arange(len(i))
    a[rows,i],a[rows,j]=q[j],q[i]
    a[-1,0]=5-a[-1,0]
    return a


def project(bank,idx,p,w):
    paths=synthetic()
    tallies=[]
    def predict(z):
        w['ticks']+=sum(q.size for q in paths)*len(z)
        return np.hstack([simulate(z,q)for q in paths])
    z=predict(bank[idx])
    w.update(subset=idx.tolist(),mass=p.tolist(),forecast=digest(z.tobytes()))
    r=np.arange(z.shape[1])
    dist=np.bincount((z+17*r).ravel(),np.repeat(p,len(r)),minlength=17*len(r))
    reward=np.maximum(4-np.abs(np.subtract.outer(np.arange(17),np.arange(17))),0)
    price=dist.reshape(-1,17)@reward
    def gain(q):
        return price[r,q].sum(1)
    value=gain(z)
    j=int(value.argmax())
    winner,high=bank[idx[j]],value[j]
    w.update(medoid=unpack(winner),winner=int(idx[j]),utility=digest(value.tobytes()))
    for a in dict.fromkeys([j,0]):
        model,current=bank[idx[a]],value[a]
        trace=[]
        for _ in range(3):
            cand=neighbors(model)
            if len(cand)==1:
                break
            v=gain(predict(cand))
            k=int(v.argmax())
            trace.append([k,float(v[k]),digest(v.tobytes())])
            if v[k]<=current+1e-9:
                break
            current,model=v[k],cand[k]
        if current>high+1e-9:
            winner,high=model,current
        tallies.append([a,trace])
    return unpack(winner),dict(w,edits=tallies,expected=float(high/(4*len(r))))


def solve(x,y,chains=48,steps=1536,kind=0):
    bank,t,w=pool(x,y,chains,steps,kind,63182+kind)
    idx,p=posterior(bank,t)
    w.update(minimum=unpack(bank[t.argmin()]))
    return project(bank,idx,p,w)


def simple(x,y,method):
    port.check(x,y)
    a,t,j=simple_bank(x,y)
    if method in ('old','simple'):
        return unpack(a[0 if method=='old'else j]),dict(loss=t.tolist(),ticks=int(np.size(x)*24))
    require(method in ('library','random'),'simple')
    fixed=method=='library'
    steps=32768 if fixed else 65536
    seed=63185 if fixed else 63186+len(x)
    bank,cost,w=pool(x,y,1,steps,2,seed,True)
    cost[0]-=1
    cost[:24]-=4
    return unpack(bank[cost.argmin()]),w
