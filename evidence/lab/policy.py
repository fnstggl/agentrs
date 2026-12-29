"""Fit realized continuation value in excess of stopping, less current fee at use."""
from collections import Counter
import numpy as np
from .rollout import Agent
from .schema import Decision
STOP=(1,())


def features(first,v,a):
    # Exchangeable evidence for each item. No pair identities or action meanings.
    old=dict(first.items)
    goal=old[first.goal.handle][1:-1]
    context=a[0],v.remaining
    out=[context]
    for h,z in v.items:
        u=old[h]
        counts=tuple(sorted(Counter(zip(u[1:-1],goal)).items()))
        out.append(context+(h in a[1],z[0],counts,u[-1],z[-1]))
    return tuple(sorted(out))


class Margins:
    def __init__(self):
        self.w={}

    def fit(self,rows,ridge=2.):
        vocab={}
        ids=np.array([[vocab.setdefault(k,len(vocab)) for k in x] for x,y in rows])
        X=np.zeros((len(rows),len(vocab)))
        np.add.at(X,(np.arange(len(X))[:,None],ids),1.)
        w=np.linalg.solve(X.T@X+ridge*np.eye(X.shape[1]),X.T@np.array([y for x,y in rows]))
        self.w={k:float(w[i]) for k,i in vocab.items()}
        return self

    def value(self,x):
        return sum(self.w.get(k,0.) for k in x)


def investigate(est,first,v,encode=features):
    return {a:(est.value(encode(first,v,a))-p/1000 if a!=STOP else 0.)
            for a,p in zip(v.legal,v.prices)}


class Buyer(Agent):
    def __init__(self,w,est):
        super().__init__(w)
        self.est=est

    def begin(self,v):
        super().begin(v)
        self.first=v

    def choose(self,v):
        proposal,p=super().choose(v)
        values=investigate(self.est,self.first,v)
        a=max(values,key=lambda a:(values[a],a==STOP,p[v.legal.index(a)]))
        i=v.legal.index(a)
        self.last=np.eye(9,dtype=np.float32)[[i]]
        return Decision(a,proposal.forecasts),[float(j==i) for j in range(len(v.legal))]
