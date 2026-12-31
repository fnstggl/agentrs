"""Fixed and random libraries, pair exchanges and mixed rearrangements."""
import sys
import numpy as np
from . import search
from .records import digest,canonical,measure,require,archive,read
from .compile import emit

METHODS=('old','both','library','random','anneal','cool')
SEARCH={'library':(91643,-1,1,4096),'random':(143882,0,1,49152),
        'anneal':(662411,1,8,6144),'cool':(84621,2,16,3072)}


def lags(x,y):
    a=np.asarray(x)
    scores=[]
    for k in (1,2):
        f=np.zeros_like(a)
        f[:,k:]=a[:,k:]==a[:,:-k]
        errors=int(np.count_nonzero(f!=y))
        scores.append(min(errors,a.size-errors))
    return scores


def lag_control(x,y):
    # All true order models give constant clean displays on the first two scripts.
    # Lag controls resemble a constant reversed display. Fit them only if the
    # remainder also agrees at roughly the noise rate.
    loss=lags(x,y)
    return int(np.argmin(loss)),loss,min(loss)<=.19*24*len(x)


def infer(x,y,m):
    if m=='rival':
        from .review.rival import solve
        return solve(x,y)
    if m=='old':
        return [0,[]],dict(proposals=1)
    i,loss,control=lag_control(x,y)
    if control or m=='both':
        return [i,[]],dict(errors=loss)
    args=SEARCH[m]
    out=search.solve(x,y,*args)
    pick=int(out[:,31].argmin())
    row=out[pick].tolist()
    return [row[0],row[1:31]],dict(errors=loss,terminal=out.tolist(),selected=pick,
                                  cost=row[31],proposals=2*args[2]*args[3])


def release(x,y,m):
    spec,work=infer(x,y,m)
    return dict(emit(spec),work=work,prefix=digest(canonical([x,y])))


def unit(t,methods):
    require(t['sha']==digest(canonical([t['x'],t['y']])),'purchase')
    arms={}
    for m in methods:
        for n,key in ((16,m),(32,m+'-cold')):
            z,c=measure(release,t['x'][:n],t['y'][:n],m)
            arms[key]=dict(z,cost=c)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms)


def run(name,methods=METHODS,stage='fit'):
    t=read('buy-'+name)
    archive(stage+'-'+name,lambda g,k:unit(t[g,k],methods))


if __name__=='__main__':
    for name in sys.argv[1:]:
        run(name)
