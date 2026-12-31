"""Generate complete profiles once per procedure and vary only the choice rule."""
import ctypes as ct
from functools import lru_cache
import sys
import numpy as np
from . import port,proposal as p,learn
from .fit import package
from .records import read,measure,canonical,digest,archive,total,require,FIRST,CACHE

METHODS=('learned','ratio','swap','zero','first','mean','medoid')


@lru_cache(None)
def native():
    lib=ct.CDLL(str(CACHE/'covers.so'))
    lib.collect.argtypes=[ct.c_int]*2+[ct.c_void_p]*4
    lib.collect.restype=ct.c_int
    return lib


def candidates(x,y):
    d=p.shared(x,y)
    ranks,t,z,k,direct,b,goal=d
    if direct is not None:
        return dict(d=d,log=dict(common=True))
    out=np.empty((1024,6),'<u2')
    cost=np.zeros(32,np.uint64)
    words=np.ascontiguousarray(x,'u1')
    obs=np.ascontiguousarray(z,'u1')
    ret=native().collect(k,len(x),*(a.ctypes.data for a in (words,obs,cost,out)))
    require(ret==0 and out.max()<len(ranks),'profile sampler')
    choices=t[:,out]
    offsets=8*np.arange(len(t)*len(out)).reshape(len(t),len(out),1)
    actual=np.bincount((choices+offsets).ravel(),minlength=offsets.size*8).reshape(len(t),len(out),8)
    hits=np.minimum(actual,z[:,None]).sum((0,2))
    if cost[6] or cost[15]:
        require(hits.min()==6*len(t),'support')
    top=learn.grammar()[1]
    a=p.forecasts(top,goal,k,out.ravel()).reshape(len(goal),len(out),6)
    offsets=8*np.arange(len(goal)*len(out)).reshape(len(goal),len(out),1)
    pred=np.bincount((a+offsets).ravel(),minlength=8*offsets.size).reshape(len(goal),len(out),8)
    log=dict(common=False,work=cost.tolist(),exhausted=bool(cost[6]),
             bank=digest(out.tobytes()),paid=digest(hits.astype('<u2').tobytes()),
             peak=int(hits.max()),exact=int((hits==6*len(t)).sum()),
             distinct=len({tuple(sorted(q)) for q in out}),
             synthetic=digest(pred.astype('u1').tobytes()))
    return dict(d=d,bank=out,pred=pred,hits=hits,log=log)


def decide(h,m,a):
    ranks,t,y,k,direct,b,goal=a['d']
    log=a['log'].copy()
    if direct is not None:
        return direct,log
    z=a['pred']
    hits=a['hits']
    if m=='first':
        loss=np.zeros(len(hits),int)
    elif m=='mean':
        loss=np.abs(z*len(hits)-z.sum(1,keepdims=True)).sum((0,2))
    elif m=='medoid':
        # One unit of absolute loss for every threshold that two counts straddle.
        loss=np.zeros(len(hits),int)
        for j in range(6):
            above=z>j
            size=above.sum(1,keepdims=True)
            loss+=np.where(above,len(hits)-size,size).sum((0,2))
    else:
        prob,correction=p.probability(h,m,t,y,b)
        _,extra,seed=p.draw(prob,len(t))
        votes=p.forecasts(learn.grammar()[1],goal,k,extra)
        expected=6*np.stack([np.bincount(q,minlength=8)for q in votes])
        loss=np.abs(512*z-expected[:,None]).sum((0,2))
        log.update(correction=correction,tape=seed,
                   estimate=digest(expected.astype('<i4').tobytes()))
    i=int(np.where(hits==hits.max(),loss,2**50).argmin())
    log.update(choice=i,best=int(loss[i]),loss=digest(loss.astype('<i8').tobytes()))
    return [k,ranks[a['bank'][i]].tolist()],log


def fit(x,y,h):
    port.check(x,y)
    prefix=digest(canonical([x,y]))
    out={}
    d,shared=measure(candidates,x,y)
    for m in METHODS+('identity',):
        if m=='identity':
            d,shared=measure(candidates,x,y)
        (s,w),c=measure(decide,h,m,d)
        w.update(generator=shared,selection=c)
        out[m]=package(s,w,total(shared,c),prefix)
    a,b=out['learned'],out['identity']
    require(a['raw']==b['raw'] and all(a['work'][j]==b['work'][j]for j in a['work']
           if j not in ('generator','selection')),'audit')
    return out


def unit(t):
    require(t['sha']==digest(canonical([t['x'],t['y']])),'tape')
    arms={}
    for n,tag in ((16,''),(32,'-cold')):
        f=fit(t['x'][:n],t['y'][:n],t['g']-FIRST)
        arms.update({k+tag:v for k,v in f.items()})
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms,audit='learned')


if __name__=='__main__':
    for name in sys.argv[1:]:
        t=read('buy-'+name)
        archive('joint-'+name,lambda g,k:unit(t[g,k]))
