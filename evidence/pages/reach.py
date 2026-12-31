"""Rebuild each paid bank and locate lost grouping and reference decisions."""
import sys
import numpy as np
from . import search,host
from .records import read,archive,digest,measure,require


def probe(t,v,spec,goals,n,kind):
    steps,chains=((1536,48),(3072,80))[kind]
    x,y=t['x'][:n],t['y'][:n]
    a,loss,w=search.pool(x,y,chains,steps,kind,33082+kind)
    require(all(v['work'][k]==u for k,u in w.items()if k!='ticks'),'replay')
    ix,f,p=search.posterior(a,loss,x,y)
    require(ix.tolist()==v['work']['subset']and f.tolist()==v['work']['flip'],'sign')
    b=a[ix]
    at=int(np.flatnonzero(ix==v['work']['winner'])[0])
    require(search.unpack(b[at])==v['s'],'selected')
    target=search.pack(spec)
    exact=np.all(b==target,axis=1)
    same=(b[:,0]>=2)&np.all(b[:,2:]==target[2:],axis=1)if spec[0]>=2 else exact
    costs=loss[ix]
    current=np.concatenate([search.simulate(b,u)[:,:,1:].reshape(len(ix),-1) for u,_ in goals],axis=1)
    truth=np.concatenate([np.asarray(q)[:,1:].ravel()for _,q in goals])
    hits=((current^f[:,None])==truth).sum(1)
    alternative=5888-hits
    target_z=search.simulate(target[None],x)[0]
    e=int(np.count_nonzero(target_z!=y))
    ids=np.flatnonzero(exact).tolist()
    eq=np.flatnonzero(same).tolist()
    selected=int(hits[at])
    return dict(bank=w['proposals'],unique=len(ix),loss=costs.tolist(),truth=min(e,len(x)*6-e),
                exact=ids,group=eq,index=at,hits=hits.tolist(),position=f.tolist(),
                minimum=int(hits[costs==costs.min()].max()),actual=selected,
                upper=int(np.maximum(hits,alternative).max()),attainable=int(hits.max()),
                clean=digest(np.packbits(current).tobytes()),ticks=int(current.size+target_z.size))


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
