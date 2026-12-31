"""Translate anonymous feedback into whole rankings. Seal the bank before fresh scoring."""
import sys
import numpy as np
from . import port,search,learn,train
from .review.rival import _law
from .fit import package
from .records import (read,measure,canonical,digest,archive,total,require,FIRST)

METHODS=('flat','ratio','zero','early','middle','learned','swap','identity')
POINTS={'early':5,'middle':50,'learned':500,'swap':500,'identity':500}
WIDTH=128
TRIALS=8


def scenarios():
    r=np.random.default_rng(773182)
    def choice():
        return sum(1<<int(i) for i in r.choice(8,int(r.integers(2,5)),replace=False))
    return np.array([[choice()for _ in range(6)]for _ in range(48)]
                    +r.integers(1,256,size=(48,6)).tolist(),'u1')


def forecasts(top,x,k,w):
    u=top[x[:,0,None],w[None]]
    for mask in x[:,1:].T:
        u=np.where(k & (mask[:,None]>>u),u,top[mask[:,None],w[None]])
    return u


def shared(x,y):
    ranks,t,v,raw=search.table(x,y)
    k=_law(x,v.tolist())
    direct=None
    if k==0 and (v.max(1)==6).all():
        match=(t[0]==v.argmax(1)[:,None]).all(0)
        if match.any():
            idx=int(match.argmax())
            direct=[0,[ranks[idx].tolist() for _ in range(6)]]
    u=t[k]
    b=v[np.arange(len(x))[:,None],u].min(0)>0
    require(b.any(),'feasibility')
    return ranks,u,v,k,direct,b,scenarios()


def weights(h,m):
    if m in ('flat','ratio'):
        return np.zeros_like(learn.initial(h))
    if m=='zero':
        return learn.initial(h)
    return train.load(h,POINTS[m])['swap' if m=='swap' else 'real'][0]


def probability(h,m,t,y,b):
    theta=weights(h,m)
    i=learn.index(t[None,2:])
    z,trace=learn.update(theta,i,y[None,2:]/6,steps=0 if m=='flat' else learn.K)
    z=z[0]*b
    z=z/z.sum()
    require(np.isfinite(z).all(),'mass')
    return z,dict(eligible=int(b.sum()),parameters=train.signature(theta),
                  forecast=[train.signature(row[1])for row in trace],
                  mass=train.signature(z),effective=1/float(z@z))


def draw(p,n):
    cdf=np.cumsum(p)
    cdf[-1]=1.
    rng=np.random.default_rng([664891,n])
    stream=rng.random((12,WIDTH,TRIALS))
    queries=rng.random(512)
    return (np.searchsorted(cdf,stream,side='right'),np.searchsorted(cdf,queries,side='right'),
            digest(stream.astype('<f8').tobytes()+queries.astype('<f8').tobytes()))


def propose(t,y,choices):
    # Match a contributor's entire vector of paid choices from the same ranking.
    current=np.zeros((WIDTH,6),int)
    missing=np.broadcast_to(y[:,None],(len(y),WIDTH,8)).copy()
    rows=np.arange(len(t))[:,None]
    columns=np.arange(WIDTH)
    log=[]
    for turn,menu in enumerate(choices):
        j=turn%6
        old=current[:,j]
        if turn>=6:
            prev=t[:,old]
            missing[rows,columns,prev]+=1
            hold=(missing[rows,columns,prev]>0).sum(0)
        pay=(missing[rows[:,:,None],columns[:,None],t[:,menu]]>0).sum(0)
        win=pay.argmax(1)
        pick=menu[columns,win]
        if turn>=6:
            pick=np.where(pay[columns,win]>hold,pick,old)
        current[:,j]=pick
        missing[rows,columns,t[:,pick]]-=1
        log.append([digest(menu.astype('<u2').tobytes()),digest(pay.astype('u1').tobytes()),
                    digest(pick.astype('<u2').tobytes())])
    score=len(y)*6-np.maximum(0,missing).sum((0,2))
    return current,score,log


def select(bank,hits,expected,goal,k,top):
    a=forecasts(top,goal,k,bank.ravel()).reshape(len(goal),WIDTH,6)
    offsets=8*np.arange(len(goal)*WIDTH).reshape(len(goal),WIDTH,1)
    z=np.bincount((a+offsets).ravel(),minlength=8*WIDTH*len(goal)).reshape(len(goal),WIDTH,8)
    loss=np.abs(512*z-expected[:,None]).sum((0,2))
    winner=int(np.where(hits==hits.max(),loss,2**50).argmin())
    return winner,digest(loss.astype('<i8').tobytes())


def make(h,m,data):
    ranks,t,y,k,direct,b,goal=data
    if direct is not None:
        return dict(direct=direct,log=dict(common=True))
    p,log=probability(h,m,t,y,b)
    menu,extra,stream=draw(p,len(t))
    bank,hits,record=propose(t,y,menu)
    top=learn.grammar()[1]
    z=forecasts(top,goal,k,extra)
    expected=6*np.stack([np.bincount(q,minlength=8)for q in z])
    log.update(common=False,quantiles=stream,updates=record,
               offers=bank.astype('<u2').tobytes().hex(),hits=hits.tolist(),
               unique=len({tuple(sorted(r))for r in bank}),
               tried=menu.size,sampled=digest(extra.astype('<u2').tobytes()),
               estimate=digest(expected.astype('<i4').tobytes()))
    return dict(direct=None,log=log,bank=bank,hits=hits,expected=expected)


def decide(data,own,source,how):
    ranks,t,y,k,direct,b,goal=data
    if direct is not None:
        return direct,dict(common=True)
    log=own['log'].copy()
    if how=='paid':
        i=int(own['hits'].argmax())
        scores=None
    else:
        i,scores=select(own['bank'],own['hits'],source['expected'],goal,k,learn.grammar()[1])
    log.update(choice=i,rule=how,gain=scores,forecast_source=source['log']['estimate'])
    return [k,ranks[own['bank'][i]].tolist()],log


def fit(x,y,h):
    port.check(x,y)
    prefix=digest(canonical([x,y]))
    d,a=measure(shared,x,y)
    offers={}
    results={}
    for m in METHODS:
        offers[m]=measure(make,h,m,d)
    def release(name,m,ref,rule):
        own,b=offers[m]
        other,c=offers[ref]
        (s,w),t=measure(decide,d,own,other,rule)
        bill=total(a,b,t) if m==ref else total(a,b,c,t)
        w.update(shared=a,proposal=b,selection=t)
        if m!=ref:
            w['extra']=c
        results[name]=package(s,w,bill,prefix)
    for m in METHODS:
        release(m,m,m,'forecast')
        if m!='identity':
            release(m+'-paid',m,m,'paid')
    release('learned-fixed','learned','ratio','forecast')
    release('fixed-learned','ratio','learned','forecast')
    u,v=(results[k]for k in ('learned','identity'))
    require(u['raw']==v['raw'] and offers['learned'][0]['log']==offers['identity'][0]['log'],
            'program replay')
    return results


def unit(t):
    require(digest(canonical([t['x'],t['y']]))==t['sha'],'paid')
    arms={}
    for n,tag in ((16,''),(32,'-cold')):
        f=fit(t['x'][:n],t['y'][:n],t['g']-FIRST)
        arms.update({k+tag:v for k,v in f.items()})
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms,audit='learned')


if __name__=='__main__':
    for name in sys.argv[1:]:
        t=read('buy-'+name)
        archive('proposal-'+name,lambda g,k:unit(t[g,k]))
