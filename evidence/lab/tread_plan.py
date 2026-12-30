"""Intervene on uncertainty about equivalence under later commands."""
import numpy as np
from .tread import Belief


def gains(t):
    p,c,f=t.panel()
    mean=p@f
    # If K is the binary vector of responses to 'is translation u
    # a loop?', the expected reduction in squared prediction error
    # after a bit y is ||Cov(K,y)||^2 / Var(y).
    null=t.b.null[t.ids].astype(float)
    covariance=(null.T*p)@(f-mean)
    variance=mean*(1-mean)
    score=(covariance**2).sum(axis=0)/np.maximum(variance,1e-12)
    score[variance<1e-12]=0
    coverage=p@(c==-1)
    score[[a for a,y in t.rows]]=-np.inf
    return score,mean,coverage


def forecast(t,x,y):
    s=Belief(t.b)
    s.rows=list(t.rows)
    s.ids=t.ids.copy()
    s.obs=t.obs.copy()
    s.add(x,y)
    return s


def prevent(t):
    score,mean,coverage=gains(t)
    # Count one unit for reducing expected squared loop error by one.
    # Value newly visited output cells at one tenth that amount.
    value=score+.10*coverage
    # A route may teach little in isolation but enable a useful contrast.
    # Include two routes chosen for coverage alone alongside the best six.
    live=np.isfinite(score)
    shortlist=list(map(int,np.argsort(-value,kind='stable')[:6]))
    shortlist+=list(map(int,np.argsort(-np.where(live,coverage,-1),kind='stable')[:2]))
    if len(t.rows)<15 and len(t.ids)>1:
        options=[]
        for a in dict.fromkeys(shortlist):
            total=value[a]
            branches=[]
            for y,prob in enumerate([1-mean[a],mean[a]]):
                if prob>1e-12:
                    next_score,_,visits=gains(forecast(t,a,y))
                    next_value=next_score+.10*visits
                    b=int(next_value.argmax())
                    total+=prob*next_value[b]
                    branches.append([y,b,float(next_value[b])])
            options.append((float(total),a,branches))
        total,a,branches=max(options,key=lambda u:u[0])
    else:
        a=shortlist[0]
        total=float(value[a])
        branches=[]
    p,c,_=t.panel()
    return a,dict(count=len(p),mean=float(mean[a]),gain=float(score[a]),
                  votes=[float(p[c[:,a]==j].sum()) for j in (-1,0,1)],
                  coverage=float(coverage[a]),value=total,branches=branches)
