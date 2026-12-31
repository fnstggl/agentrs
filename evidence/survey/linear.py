"""Conventional component orientation, sign covariance and changed-path reconstruction."""
from functools import lru_cache
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from .links import ROW,COL,DIST,forecast,infer,pairs,summary,simple
from .records import digest,require
from .port import model

METHODS=('random','nearest','linear','multiple','deep')


@lru_cache(1)
def covariance():
    w=np.zeros(24)
    i=np.arange(-6,7)
    w[i]=np.exp(-.5*(i/1.5)**2)
    c=np.array([w@np.roll(w,j)/(w@w) for j in range(24)])
    r=c[ROW[:,None]-ROW]*c[COL[:,None]-COL]
    return 2/np.pi*np.arcsin(np.clip(r,-1,1))


def basis(z):
    ix=np.flatnonzero(z['label'])
    mat=np.eye(len(z['sizes']))[z['comp'][ix]]*z['label'][ix,None]
    return ix,mat


def optimize(energy,rng,restarts):
    n=len(energy)
    v=rng.choice([-1.,1.],(restarts,n))
    if restarts>1:
        v[0]=1
        v[1]=np.where(np.linalg.eigh(energy)[1][:,0]<0,-1,1)
    changed=0
    cycles=0
    for i in range(24 if restarts>1 else 0):
        anychange=False
        cycles+=1
        for j in rng.permutation(n):
            p=v@energy[:,j]-energy[j,j]*v[:,j]
            mask=p*v[:,j]>1.e-10
            if mask.any():
                v[mask,j]*=-1
                changed+=int(mask.sum())
                anychange=True
        if not anychange:
            break
    v*=v[:,:1]
    scores=(v*(v@energy)).sum(1)
    return v[int(scores.argmin())],dict(cycles=cycles,changes=changed,energies=scores.tolist(),
                  starts=restarts,distinct=len(np.unique(v,axis=0)))


def candidate(z,law,rng,method):
    ix,mat=basis(z)
    rank=0.
    if method=='random':
        orient=rng.choice([-1.,1.],mat.shape[1])
        pred=rng.choice([-1.,1.],576)
        pred[ix]=mat@orient
        info={}
    else:
        c=covariance()
        factor=cho_factor(c[np.ix_(ix,ix)])
        weights=cho_solve(factor,mat)
        energy=mat.T@weights
        count=dict(nearest=32,linear=1,multiple=32,deep=512)[method]
        orient,info=optimize(energy,rng,count)
        pred=c[:,ix]@(weights@orient)
        require(np.allclose(pred[ix],mat@orient),'observed sites')
        if method=='nearest':
            pred=(mat@orient)[DIST[:,ix].argmin(1)]
        rank=float(min(info['energies']))
    field=(pred>0).astype(int).tolist()
    return model(law,field),dict(info,orient=orient.astype(int).tolist(),
                  evidence=rank,estimate=digest(pred.tobytes()))


def solve(x,y,method,force=None):
    require(method in METHODS,'unknown rule')
    trivial=simple(x,y)
    if trivial and not force:
        return trivial,dict(control=trivial)
    states=infer(x,y)
    offers=[]
    logs={}
    for k,z in states.items():
        if force and force!=k:
            continue
        rng=np.random.default_rng(46500+len(x)*3+int(k=='run'))
        spec,info=candidate(z,k,rng,method)
        require(np.array_equal(forecast(spec,x),np.abs(y)),'paid')
        logs[k]=info
        offers.append((info['evidence'],k,spec))
    _,k,spec=min(offers)
    return spec,dict(laws=summary(states),pick=k,steps=logs)


@lru_cache(1)
def library():
    pool=[]
    for w in (1,2,3,4,6,8,12):
        for j in range(w):
            a,b=(ROW+j)//w%2,(COL+j)//w%2
            pool.extend([a,b,a^b])
    return np.array(pool,np.int8)


def fixed(x,y):
    v=library()
    target=np.abs(y)
    loss=[int(np.count_nonzero(target!=1))]
    for j in range(4):
        loss.append(int(np.count_nonzero(target!=1+(np.asarray(x)[:,1:]==j))))
    for law in ('lag','run'):
        a,b=pairs(x,law)
        loss.extend((1+(v[:,a]!=v[:,b])!=target).sum((1,2)).tolist())
    ix=int(np.argmin(loss))
    if ix<5:
        spec=model('flat') if ix==0 else model('key',direction=ix-1)
    else:
        kind,p=divmod(ix-5,len(v))
        spec=model(('lag','run')[kind],v[p].tolist())
    return spec,dict(loss=loss,pick=ix)
