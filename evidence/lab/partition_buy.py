"""D09. Choose probes to separate predictive functions within remaining capacity."""
from random import Random
import numpy as np
from .latch import ALL,predict,narrow,simple,signature,GRAPHS,choose,weights
from .policy import investigate,STOP
from .schema import Goal,View


def information(outcomes,probes,p):
    """Expected variance removed on future outputs by observing one binary test.
    Rows of outcomes and probes are words. Columns are hypotheses.
    For each future output Z, Var(E[Z | reply]) = Cov(Z,reply)^2/Var(reply).
    """
    means=probes@p
    cov=(probes-means[:,None])*p
    cross=cov@outcomes.T
    return (cross**2).mean(axis=1)/np.maximum(1.e-14,means*(1-means))


def valuations(mode,Y,H,p,remaining):
    q=Y.mean(axis=1)
    belief=Y@p
    if mode in ('ordinary','bank'):
        a=q if mode=='ordinary' else belief
        return 2*a*(1-a)
    if mode!='protect':
        raise ValueError(mode)
    # Keep both outcomes within future identification capacity if possible.
    # If impossible allow one survivor above the most balanced available split.
    c=Y.sum(axis=1)
    worst=np.maximum(c,len(p)-c)
    limit=max(2**(remaining-1),worst.min()+1)
    # Score plausible future prediction errors under both prior assumptions.
    v=np.minimum(information(H,Y,p),information(H,Y,np.full(len(p),1/len(p))))
    # Use the direct split if every unlabeled anchor happens to agree.
    if np.max(v[worst<=limit])<=1e-12:
        v=q*(1-q)
    return np.where(worst<=limit,v,-1.)


class Utility:
    def value(self,x):
        return x


def buyer(initial,ask,anchor,key,parts,mode):
    prior=weights(parts)
    if simple(initial):
        return [],dict(steps=0,forecasts=0,eligible=1,shortcut=True)
    ids,steps=narrow(ALL,initial)
    receipts=[]
    forecasts=0
    for t in range(8):
        if len(ids)<2:
            break
        rng=Random(f'offers/{key}/{t}')
        words=tuple(tuple(rng.randrange(16) for j in range(6)) for i in range(48))
        Y=np.array([predict(ids,w) for w in words],dtype=float)
        H=np.array([predict(ids,w) for w in anchor],dtype=float)
        forecasts+=len(ids)*(48*6+sum(map(len,anchor)))
        p=prior[ids]/prior[ids].sum()
        # Evaluate every scoring formula, even for the controls.
        pooled={a:valuations(a,Y,H,p,8-t) for a in ('ordinary','bank','protect')}
        scores=pooled[mode]
        # Fixed evidence experiment. Stop only when no probe has positive value.
        view=View(tuple(enumerate(words)),Goal(0,0),tuple((2,(j,)) for j in range(48))+
                  (STOP,),(0,)*49,8-t)
        out=investigate(Utility(),scores,view,lambda s,v,a:float(s[a[1][0]]))
        act=max(out,key=lambda a:(out[a],a==STOP))
        if act==STOP:
            break
        j=act[1][0]
        w=list(words[j])
        rec=dict(word=w,position=j,n=len(ids),ones=int(Y[j].sum()),
                 posterior=float(Y[j]@p),value=float(scores[j]),
                 commitment=signature([words,Y.sum(axis=1).tolist(),(Y@p).tolist(),scores.tolist()]))
        reply=ask(w)
        receipts.append(rec)
        ids,k=narrow(ids,[(w,reply)])
        steps+=k
    return receipts,dict(steps=steps,forecasts=forecasts,eligible=len(ids),shortcut=False)
