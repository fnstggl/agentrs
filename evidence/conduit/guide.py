"""Induce ordered connections under a supplied layered grammar."""
from functools import lru_cache
import ctypes as ct
import numpy as np
from .effects import evidence,offers,predict
from .branch import I,J
from .fit import single
from .compile import emit
from .records import CACHE,require,digest,canonical
from intensity.train import signature

SEED=71469


@lru_cache(None)
def native():
    ptr=ct.POINTER(ct.c_int)
    real=ct.POINTER(ct.c_double)
    c=ct.CDLL(str(CACHE/'guide.so'))
    c.guide.argtypes=[ptr,ptr,real,real]+[ct.c_int]*5+[ct.c_double,ptr,ptr,real]
    c.guide.restype=None
    return c


def affinity(x,y,par,rule='guided'):
    m=1 if np.any(np.asarray(y)[:,0]^y[0][0]) else 2
    s=np.zeros(60)
    a=np.zeros((60,60))
    if par is not None:
        f=offers(evidence(np.array([x]),np.array([y]),30),I[None],J[None])
        _,v,t=predict(f,par)
        b=t[0]
        if rule=='product':
            b=v[0,I]*v[0,J]
        if rule=='permute':
            r=np.random.default_rng(80875)
            order=r.permutation(30)
            order=np.r_[order,order+30]
            v=v[:,order]
            a[I,J]=a[J,I]=b
            b=a[order[I],order[J]]
        def standard(z):
            return np.clip((z-z.mean())/max(z.std(),1e-6),-3,3)
        s=standard(v[0]) if m==2 else s
        a[I,J]=a[J,I]=standard(b)
    return m,s,a


def feature(p,m,s,a):
    q=np.array(p)
    if m==2:
        q[:12]+=30
    total=sum(float(s[t]) for t in q)
    for k in range(0,24,6):
        for j in range(0,6,2):
            u,v=q[k+j],q[k+(j+5)%6]
            l,r=q[k+6+j:k+8+j]
            total+=.5*float(a[u,l]+a[u,r]+a[v,l]+a[v,r])
    return total


def search(x,y,m,s,a,chains=64,period=8192,seed=SEED,reward=.24):
    require(1<=len(x)<=32 and m in (1,2) and 0<chains<=512 and 2<=period<=65536,'fit')
    X=np.asarray(x)
    Y=np.asarray(y)
    require(X.shape==Y.shape==(len(x),8) and X.min()>=0 and X.max()<1<<30 and
            Y.min()>=0 and Y.max()<=1 and s.shape==(60,) and a.shape==(60,60),'frame')
    doubles=lambda z:(ct.c_double*z.size)(*z.ravel())
    integers=lambda z:(ct.c_int*z.size)(*z.ravel())
    p=(ct.c_int*(30*chains))()
    w=(ct.c_int*(3*chains))()
    u=(ct.c_double*chains)()
    native().guide(integers(X),integers(Y),doubles(s),doubles(a),len(x),m,chains,period,
                   seed,reward,p,w,u)
    bank=[dict(p=p[i*30:i*30+30],miss=w[i*3],improved=w[i*3+1],accept=w[i*3+2],score=u[i])
          for i in range(chains)]
    idx=min(range(chains),key=lambda i:(bank[i]['miss'],-bank[i]['score']))
    require(abs(feature(bank[idx]['p'],m,s,a)-u[idx])<1e-8,'objective')
    return bank[idx]['p'],dict(bank=bank,index=idx,seed=seed,chains=chains,period=period,reward=reward,
                               trials=chains*period,weights=signature(s,a),error=bank[idx]['miss'])


def target(p,m,s,a):
    # High-scoring departures at two different middle junctions.
    q=np.array(p)
    if m==2:
        q[:12]+=30
    def score(j):
        i=j//2*2-6
        left,right=q[i],q[i-1 if i!=6 else 11]
        return a[left,q[j]]+a[right,q[j]]
    order=sorted(range(12,18),key=lambda j:-score(j))
    u=order[0]
    v=next(j for j in order if j//2!=u//2)
    return [u,v]


def propose(x,y,param,rule='guided',**kw):
    p,w=single(x,y)
    if not w['error']:
        return p,w
    m,s,a=affinity(x,y,param,rule)
    if rule=='broad':
        kw=dict(chains=128,period=4096,seed=681149)
    wiring,detail=search(x,y,m,s,a,**kw)
    return [m,wiring],dict(detail,singles=30,target=target(wiring,m,s,a))


def change(spec,work,edit):
    m,p=spec
    q=p.copy()
    if m and edit in ('sham','cut'):
        u,v=work['target'] if edit=='cut' else [0,5]
        q[u],q[v]=q[v],q[u]
    return [m,q]


def release(x,y,param,rule='guided'):
    spec,w=propose(x,y,param,rule)
    return dict(emit(spec),work=w,prefix=digest(canonical([x,y])),
                prior=signature(*param) if param is not None else None)
