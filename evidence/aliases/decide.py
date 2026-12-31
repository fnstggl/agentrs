"""Cold induction on an ordered paid prefix. No scoring imports."""
import numpy as np
from . import pooled, simple
from lab.aliases import build
from work.route import digest, canonical


def graph(model):
    k,rule = model
    return build(k,rule or [],always=rule is None).dump()


def induce(x,y):
    # Each invocation reconstructs every likelihood from the beginning.
    blind,rwork = simple.blind(x,y)
    p = pooled.Posterior()
    for w,z in zip(x,y,strict=True):
        p.update(pooled.form(w),z)
    posture = p.representatives()
    err = (pooled.displayed(posture,pooled.packed(x))!=y).sum(1)
    scores = np.minimum(err,len(y)-err)
    best = int(scores.argmin())
    profile = pooled.unpack(posture[best])
    model,work = pooled.select(p,x,y)
    proposals = dict(blind,profile=profile,posterior=model,full=work['best_full'])
    work.update(cond_rules=len(y)*pooled.N,raw_errors=2*len(y)*pooled.N,
                minima=scores.tolist(),profile=int(scores[best]),blind=rwork)
    exported = {a:graph(proposal) for a,proposal in proposals.items()}
    return dict(prefix=digest(canonical([x,y])),models=proposals,raw=exported,
                programs={k:digest(v.encode()) for k,v in exported.items()},work=work)
