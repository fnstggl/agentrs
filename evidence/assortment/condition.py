"""Hold two initial proposals fixed while proposing a conditional explanation for four."""
import sys
import numpy as np
from . import port,proposal as p,learn,train
from .fit import package
from .records import read,measure,canonical,digest,archive,total,require,FIRST

METHODS=('local','full','damped','uniform','identity')


def anchors(data,menu):
    _,t,y,_,_,_,_=data
    offered,_,_=p.propose(t,y,menu[:2])
    residual=np.broadcast_to(y,(p.WIDTH,len(t),8)).copy()
    for j in range(2):
        residual[np.arange(p.WIDTH)[:,None],np.arange(len(t)),t[:,offered[:,j]].T]-=1
    return residual,offered[:,:2]


def reassign(h,method,data,menu):
    _,t,y,_,_,b,_=data
    rem,head=anchors(data,menu)
    real_residual=np.maximum(rem[:,2:],0)
    u=real_residual/real_residual.sum(2,keepdims=True)
    if method=='full':
        u=np.broadcast_to(y[None,2:]/6,u.shape)
    viable=np.flatnonzero(b)
    ids=np.random.default_rng([40871,len(t)]).choice(viable,(p.WIDTH,512),replace=True)
    steps=0 if method=='uniform' else learn.K
    theta=p.weights(h,'ratio' if method=='damped' else 'learned')
    # Treat each pair of anchors as its own experiment.
    i=learn.index(t[2:,ids].transpose(1,0,2).copy())
    q,trace=learn.update(theta,i,u,steps)
    cdf=np.cumsum(q,axis=1)
    cdf[:,-1]=1.
    a=np.random.default_rng([664891,len(t)]).random(menu.shape)
    for j in range(p.WIDTH):
        menu[2:6,j]=ids[j,np.searchsorted(cdf[j],a[2:6,j],side='right')]
    return dict(overdraw=int((rem<0).any((1,2)).sum()),anchors=head.tolist(),
                samples=digest(ids.astype('<u2').tobytes()),conditional=train.signature(q),
                corrections=[train.signature(z[1])for z in trace])


def generate(h,m,d):
    _,t,y,k,direct,b,goal=d
    if direct is not None:
        return dict(direct=direct,log=dict(common=True))
    dist,log=p.probability(h,'learned',t,y,b)
    menu,extra,stream=p.draw(dist,len(t))
    log.update(reassign(h,m,d,menu))
    bank,hits,record=p.propose(t,y,menu)
    z=p.forecasts(learn.grammar()[1],goal,k,extra)
    expected=6*np.stack([np.bincount(q,minlength=8)for q in z])
    log.update(common=False,quantiles=stream,updates=record,
               offers=bank.astype('<u2').tobytes().hex(),hits=hits.tolist(),
               unique=len({tuple(sorted(r))for r in bank}),tried=menu.size,
               issued=menu.size+menu[2:6].size,conditional_bank=p.WIDTH*512,
               sampled=digest(extra.astype('<u2').tobytes()),
               estimate=digest(expected.astype('<i4').tobytes()))
    return dict(direct=None,log=log,bank=bank,hits=hits,expected=expected)


def fit(x,y,h):
    port.check(x,y)
    prefix=digest(canonical([x,y]))
    d,a=measure(p.shared,x,y)
    out={}
    for m in METHODS:
        own,b=measure(generate,h,m,d)
        for control,tag in [('forecast',''),('paid','-paid')]:
            if m=='identity' and tag:
                continue
            (s,w),c=measure(p.decide,d,own,own,control)
            w.update(shared=a,proposal=b,selection=c)
            out[m+tag]=package(s,w,total(a,b,c),prefix)
    u,v=(out[m]for m in ('local','identity'))
    require(u['raw']==v['raw'] and all(u['work'][j]==v['work'][j]
        for j in u['work'] if j not in ('proposal','selection')),'replay')
    return out


def unit(t):
    require(digest(canonical([t['x'],t['y']]))==t['sha'],'paid')
    arms={}
    for n,tag in ((16,''),(32,'-cold')):
        f=fit(t['x'][:n],t['y'][:n],t['g']-FIRST)
        arms.update({k+tag:v for k,v in f.items()})
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms,audit='local')


if __name__=='__main__':
    for name in sys.argv[1:]:
        t=read('buy-'+name)
        archive('condition-'+name,lambda g,k:unit(t[g,k]))
