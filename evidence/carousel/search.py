"""Reconstruct from public endpoint counts alone. No evaluator dependency."""
from ctypes import CDLL,c_int,c_void_p
from functools import lru_cache
import numpy as np
from .port import BASE,check
from .records import CACHE,require,digest


@lru_cache(None)
def engine():
    f=CDLL(str(CACHE/'motion.so')).observe
    f.argtypes=[c_int]*3+[c_void_p]*3
    f.restype=None
    return f


def simulate(a,x):
    b=np.asarray(a)
    u=np.asarray(x)
    require(b.dtype.kind=='i' and b.ndim==2 and b.shape[1]==43 and
            0<len(b)<=100000 and (b[:,0]>=0).all() and (b[:,0]<=2).all() and
            (b[:,1:]>=-1).all() and (b[:,1:]<=1).all(),'candidate')
    require(u.dtype.kind=='i' and u.ndim==2 and 0<len(u)<=4096 and
            u.shape[1] in (6,9,12) and (u>=0).all() and
            (u[:,:-1]<8).all() and (u[:,-1]<13).all(),'order')
    b=np.ascontiguousarray(b,np.int8)
    u=np.ascontiguousarray(u,np.int8)
    ans=np.empty((len(b),len(u)),np.int8)
    engine()(len(b),len(u),u.shape[1],b.ctypes.data,u.ctypes.data,ans.ctypes.data)
    return ans


def model(row):
    return [int(row[0]),row[1:].reshape(6,7).tolist()]


def initial():
    return np.array([0]+BASE*6,np.int8)


def bank(r,count):
    a=np.empty((3*count,43),np.int8)
    a[:,0]=np.repeat(np.arange(3),count)
    a[:,1:]=r.integers(-1,2,size=(3*count,42),dtype=np.int8)
    return a


def loss(a,x,y):
    z=np.abs(simulate(a,x)-y)
    return (4*(z!=0)+z).sum(1,dtype=np.int32)


def start(x,y):
    check(x,y)
    off=(y[0]-2)%7
    u=np.array(x,np.int8)
    v=(np.array(y,np.int8)-off)%7
    h=initial()
    cost=int(loss(h[None],u,v)[0])
    return u,v,h,dict(base=cost,offset=off,direct=(off<2 and cost==0))


def simple(x,y,m):
    u,v,h,z=start(x,y)
    if m=='old' or z['direct']:
        return model(h),z
    require(m in ('library','random'),'method')
    a=bank(np.random.default_rng(401105 if m=='library' else [401106,len(x)]),
           2048 if m=='library' else 23040)
    err=loss(a,u,v)
    j=int(err.argmin())
    score=min(z['base'],int(err[j]))
    use=j if score<z['base'] else -1
    return model(h if use<0 else a[j]),dict(z,n=len(a),best=score,index=use,
        proposals=digest(a.tobytes()),loss=digest(err.tobytes()))


def mutate(r,a,two):
    n=len(a)
    out=a.copy()
    indices=r.integers(1,43,n)
    slots=[indices]
    if two:
        slots.append(1+(indices-1+r.integers(1,42,n))%42)
    for j in slots:
        data=out[np.arange(n),j]
        out[np.arange(n),j]=(data+r.integers(2,4,n))%3-1
    return out


def resample(r,err,gap,count):
    logw=-.25*gap*err.reshape(3,count)
    w=np.exp(logw-logw.max(1,keepdims=True))
    weight=logw.max(1)+np.log(w.mean(1))
    cm=w.cumsum(1)
    points=((np.arange(count)+r.random((3,1)))/count)*cm[:,-1:]
    ids=np.concatenate([np.searchsorted(cm[i],points[i],side='right')+i*count
                        for i in range(3)])
    return ids,weight


def scenarios():
    r=np.random.default_rng(401108)
    return [np.column_stack([r.integers(8,size=(64,n)),r.integers(13,size=64)])for n in (8,11)]


def forecast(a,mode):
    val=np.concatenate([simulate(a,w) for w in scenarios()],axis=1)
    weights=np.exp(mode-mode.max())
    weights/=weights.sum()
    count=(len(a)-1)//3
    counts=np.stack([(val[1:].reshape(3,count,-1)==b).sum(1)for b in range(7)])
    prob=(counts*weights[None,:,None]).sum(1)/count
    scores=prob[val,np.arange(128)].sum(1)
    # Compare expected agreements rounded only to avoid floating ties.
    j=int(np.round(scores,12).argmax())
    return j,dict(choice=j,agreement=float(scores[j]),mode=weights.tolist(),
                  synthetic=digest(val.tobytes()),values=digest(scores.tobytes()))


def solve(x,y):
    u,v,h,z=start(x,y)
    if z['direct']:
        return model(h),dict(z,minimum=model(h))
    r=np.random.default_rng([401107,len(x)])
    n=256
    best=z['base']
    record=[]
    def inspect(a):
        nonlocal h,best
        err=loss(a,u,v)
        j=int(err.argmin())
        if err[j]<best:
            h,best=a[j].copy(),int(err[j])
        record.append(digest(a.tobytes()+err.tobytes()))
        return err
    a=bank(r,n)
    e=inspect(a)
    weight=np.zeros(3)
    prev=0
    steps=[]
    for beta in (.25,.5,1.,2.,4.,8.,16.):
        idx,addition=resample(r,e,beta-prev,n)
        a,e=a[idx],e[idx]
        prev=beta
        weight+=addition
        accept=np.zeros(3,np.int32)
        for j in range(12):
            move=mutate(r,a,j>=10)
            score=inspect(move)
            use=np.log(r.random(3*n))<.25*beta*(e-score)
            accept+=use.reshape(3,n).sum(1).astype(np.int32)
            a[use],e[use]=move[use],score[use]
        steps.append(dict(beta=beta,accepted=accept.tolist(),minima=e.reshape(3,n).min(1).tolist(),
            distinct=[len(np.unique(b,axis=0)) for b in np.split(a,3)],weights=weight.tolist()))
    inspect(bank(r,1280))
    candidates=np.vstack([h,a])
    j,info=forecast(candidates,weight)
    return model(candidates[j]),dict(z,n=3*23040,minimum=model(h),best=best,
        trace=digest(''.join(record).encode()),steps=steps,final=digest(a.tobytes()),forecast=info)
