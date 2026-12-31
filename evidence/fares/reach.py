"""Rebuild each paid bank and locate lost grouping and reference decisions."""
import sys
import numpy as np
from . import search,host
from .records import read,archive,digest,measure,require


def probe(t,v,spec,goals,n,kind):
    steps,chains=((1536,48),(3072,80))[kind]
    x,y=t['x'][:n],t['y'][:n]
    a,loss,w=search.pool(x,y,chains,steps,kind,63182+kind)
    require(all(v['work'][k]==u for k,u in w.items()if k!='ticks'),'replay')
    ix,p=search.posterior(a,loss)
    require(ix.tolist()==v['work']['subset'] and p.tolist()==v['work']['mass'],'weights')
    b=a[ix]
    at=int(np.flatnonzero(ix==v['work']['winner'])[0])
    require(search.unpack(b[at])==v['work']['medoid'],'selected')
    target=search.pack(spec)
    exact=np.all(b==target,axis=1)
    same=(b[:,0]>=2)&np.all(b[:,2:]==target[2:],axis=1)if spec[0]>=2 else exact
    costs=loss[ix]
    models=np.vstack([b,search.pack(v['s'])])
    train=search.simulate(models,x).astype(int)
    plus=np.minimum(abs(train-y),4).sum(1)
    minus=np.minimum(abs(train+y),4).sum(1)
    sign=np.where(minus<plus,-1,1)
    current=np.hstack([search.simulate(models,u)for u,_ in goals])
    truth=np.hstack([q for _,q in goals])
    hits=(4-np.minimum(abs(sign[:,None]*current-truth),4)).sum(1)
    best=(4-np.minimum(abs(current.astype(int)-abs(truth)),4)).sum(1)
    target_z=search.simulate(target[None],x)[0]
    e=int(np.count_nonzero(target_z!=np.abs(y)))
    return dict(bank=w['proposals'],unique=len(ix),loss=costs.tolist(),truth=e,
                exact=np.flatnonzero(exact).tolist(),group=np.flatnonzero(same).tolist(),
                index=at,hits=hits[:-1].tolist(),position=sign.tolist(),actual=int(hits[-1]),
                minimum=int(hits[:-1][costs==costs.min()].max()),medoid=int(hits[at]),
                upper=int(best.max()),attainable=int(hits[:-1].max()),
                clean=digest(current.tobytes()),ticks=int(len(models)*(np.size(x)+sum(
                    np.size(q)for q,_ in goals))+np.size(x)))


def unit(t,b,g):
    goals=host.goals(*g)
    spec=host.device(*g)[0]
    out={}
    for n in (16,32):
        for kind,m in enumerate(('consensus','whole')):
            key=m+('-cold'if n==32 else '')
            z,c=measure(probe,t,b['arms'][key],spec,goals,n,kind)
            out[key]=dict(z,cost=c)
    return dict(g=g[0],k=g[1],sha=t['sha'],checks=out)


if __name__=='__main__':
    for name in sys.argv[1:]:
        v=read('buy-'+name)
        z=read('base-'+name)
        archive('reach-'+name,lambda g,k:unit(v[g,k],z[g,k],(g,k)))
