"""Live proposal and ordered acquisition. No task key, RNG from host, or grader."""
from functools import lru_cache
from hashlib import sha256
from random import Random
import numpy as np
from .graph import check
from .path_memory import design,STATIC,compile_graph
from .path_baseline import fit_sparse,admissible,normalize,vector
from .path_learn import distill,uncertainty


@lru_cache(None)
def public():
    rng=Random(837293)
    words=[[[rng.randrange(25),rng.randrange(1,4)] for _ in range(n)]
            for n in (10,14) for j in range(64)]
    return design(words)


def data(rows):
    return design([w for w,_ in rows]),normalize(rows)


def analytic(x,y):
    # Prior covariance of a weighted average of 8 iid atoms. Gaussian
    # conditional mean with positive projection and regularized likelihood.
    masses=[]
    costs=[]
    for z in (x[:,:468],x[:,468:STATIC]):
        d=z.shape[1]
        mu=z.mean(1)
        u=z-mu[:,None]
        k=(u@u.T)/d+.001*np.eye(len(z))
        resid=y-mu
        v=np.linalg.solve(k,resid)
        costs.append(6.4*float(resid@v)+np.linalg.slogdet(k)[1])
        p=np.maximum(1+u.T@v,.0001)
        masses.append(p/p.sum())
    f=np.exp(-.5*(costs-np.min(costs)))
    a,b=f/f.sum()
    return np.r_[a*masses[0],b*masses[1],0.]


def project(x,y,p,variant='live'):
    if admissible(x,y)=='static':
        return [(STATIC,1.)]
    a=public()
    if variant=='pooled':
        # Optimized pooled restart. Try multiple active sets with the same
        # learned prior. Choose by fit to measurements and predictive mean.
        candidates=[distill(x,y,p,a,r) for r in (1.,4.,16.)]
        candidates.extend(fit_sparse(x,y,ids,scale=True,reg=.0001,prior=.05+p)
                          for ids in (np.arange(468),np.arange(468,STATIC)))
        def risk(c):
            v=vector(c)
            return float(12*((x@v-y)**2).mean()+((a@(v-p))**2).mean())
        return min(candidates,key=risk)
    if variant=='mass':
        selected=np.argsort(-p,kind='stable')[:16]
        return fit_sparse(x,y,selected,scale=True)
    return distill(x,y,p,a)


def bind(spec):
    # Register with largest mean predicted change when the previous
    # state is zero. Selection uses only the declared public design.
    lookup=vector(spec)
    ids=np.flatnonzero(lookup[:STATIC])
    if not len(ids):
        return None
    rng=Random(837293)
    words=[[[rng.randrange(25),rng.randrange(1,4)] for _ in range(n)]
            for n in (10,14) for j in range(64)]
    blank=design([[w[-1]] for w in words])
    weight=(abs(public()-blank)*lookup).mean(0)
    return int(ids[weight[ids].argmax()])


def investigate(initial,offers,ask,model):
    rows=list(initial)
    trace=[]
    x,y=data(rows)
    cost=x.size+public().size
    for step,m in enumerate(offers):
        z=design(m)
        p=model.infer(x,y)
        candidate=project(x,y,p)
        values=uncertainty(x,p,z,public())
        check(np.isfinite(values).all())
        idx=int(values.argmax())
        word=m[idx]
        raw=compile_graph(candidate)
        # Cache atom values. Charge full forecasts on all offers for the
        # continuous estimate, its projection, and up to 48 pursuit steps.
        cost+=z.size+2*len(m)+48*(len(x)+len(public()))+5*len(x)
        trace.append(dict(choice=idx,cost=cost,candidate=candidate,
             program=sha256(raw.encode()).hexdigest(),posterior=sha256(p.tobytes()).hexdigest(),
             value=float(values[idx]),pred=[float(z[idx]@p),float(z[idx]@vector(candidate))]))
        value=ask(word)
        rows.append([word,value])
        x=np.vstack([x,z[idx]])
        y=normalize(rows)
    return rows,trace
