"""Build a timed network from the complete ordered prefix, with a fixed transferable prior."""
import numpy as np
from .records import canonical,digest,require
from .effects import evidence,offers,predict,signs
from .fit import single
from .branch import I,J,quantize,build,logit
from intensity.train import signature


def components(x,y,param,rule):
    a=np.array([x])
    b=np.array([y])
    context=evidence(a,b,30)
    if rule=='empirical':
        z=signs(a,30)[0]
        v=2*(b[0,:,1:]^b[0,0,0]).reshape(-1)-1
        main=(z*v[:,None]).mean(0)
        pair=(z.T@(z*v[:,None]))[I,J]/len(v)
        return float(v.mean()),main,pair
    if rule=='ridge':
        z=signs(a,30)[0]
        v=2*(b[0,:,1:]^b[0,0,0]).reshape(-1)-1
        p=z[:,I]*z[:,J]
        kernel=.25+(z@z.T)/60+(p@p.T)/1770
        weights=np.linalg.solve(kernel+.8*np.eye(len(z)),v)
        return float(weights.sum()*.25),z.T@weights/60,p.T@weights/1770
    f=offers(context,I[None],J[None])
    bias,main,pair=predict(f,param)
    return float(bias[0,0]),main[0]/np.sqrt(30),pair[0]/30


def generate(x,y,param,rule='live',edit='intact',ports=None):
    spec,w=single(x,y)
    if not w['error']:
        return spec,dict(singles=30,pairs=0,scale=1.)
    reset=not np.any(np.asarray(y)[:,0]^y[0][0])
    bias,main,pair=components(x,y,param,rule)
    raw=signature(np.array([bias]),main,pair)
    if rule=='pool':
        # Recompute the prior on disjoint supports, shrink deviations from their consensus.
        parts=[]
        for i in (0,1):
            parts.append(components(x[:2]+x[2+i::2],y[:2]+y[2+i::2],param,'live'))
        bias,main,pair=[.5*a+.25*(b+c) for a,b,c in zip((bias,main,pair),*parts)]
    if rule=='recent':
        x1=x[:2]+x[2:]+x[len(x)//2:]
        y1=y[:2]+y[2:]+y[len(y)//2:]
        bias,main,pair=components(x1,y1,param,'live')
    if rule=='random':
        # Random semantics at identical learned coefficient magnitudes, preserving age.
        r=np.random.default_rng(413711)
        main=main.reshape(2,30)[:,r.permutation(30)].ravel()
        pair=pair[r.permutation(len(I))]
    index=np.argsort(-abs(pair),kind='stable')[:24]
    if ports is not None:
        index=np.asarray(ports,int)
    spec,scale=quantize(reset,bias,main,pair,index,edit)
    work=dict(singles=30,pairs=len(I),scale=scale,raw=raw,offers=signature(np.array([bias]),main,pair),
              order=index.tolist(),discarded=len(I)-len(index),nonzero=sum(bool(v) for _,_,v in spec[1][3]))
    return spec,work


def online(x,y,param):
    # The next setting is already public before looking at its reply.
    rows=[]
    for j in range(2,len(x)):
        spec,w=generate(x[:j],y[:j],param)
        val=logit(spec,[x[j]])[0]
        p=np.clip((val/w['scale']+1)*.5,.01,.99)
        if y[0][0]:
            p=1-p
        z=dict(n=j,state=digest(canonical([x[:j],y[:j]])),offer=w.get('offers'),selected=spec,
               order=x[j],scale=w['scale'],forecast=p.tolist())
        q=np.asarray(y[j])
        z.update(reply=y[j],brier=float(np.mean((q-p)**2)))
        rows.append(z)
    return rows


def release(x,y,param,rule='live',edit='intact',trace=False,ports=None):
    log=online(x,y,param) if trace else []
    spec,w=generate(x,y,param,rule,edit,ports)
    return dict(build(spec),work=w,prefix=digest(canonical([x,y])),events=log,
                prior=signature(*param) if param is not None else None)
