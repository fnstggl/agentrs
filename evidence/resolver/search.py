"""Exact finite posterior and bounded deterministic projections."""
import numpy as np
from .population import INDEX,votes,decode,gram,posterior
from .interface import check
from work.route import require


def refine(start,q,g):
    # One coordinate of the six-vote population squared error at a time.
    v = list(start)
    used = 0
    for _ in range(10):
        changes = 0
        for i,old in enumerate(v):
            y = v[:i]+v[i+1:]
            scores = np.diag(g)+2*g[y].sum(0)-12*q
            new = int(scores.argmin())
            used+=len(scores)
            if scores[new]<scores[old]-1.e-12:
                v[i] = new
                changes+=1
        if not changes:
            break
    return v,used


def projection(mass,second,best,random,static):
    g = gram()
    q = mass@g[INDEX]
    pop = float(mass@q[INDEX])
    oracle = float((second*g[np.ix_(INDEX,INDEX)]).sum())
    def excess(v):
        return float(g[np.ix_(v,v)].mean()-2*q[v].mean()+pop)
    small = int(INDEX[:121][np.argmin(g.diagonal()[INDEX[:121]]-2*q[INDEX[:121]])])
    plans = dict(base=[1023]*6,static=static,fixed=[small]*6,random=random,map=best)
    greedy = []
    for j in range(1,7):
        score = g.diagonal()+2*g[greedy].sum(0)-2*j*q
        greedy.append(int(score.argmin()))
    plans['greedy'] = greedy
    init = [greedy,best,[small]*6,random]
    rounds = [refine(t,q,g) for t in init]
    plans['project'] = min([v for v,c in rounds],key=excess)
    bill = dict(variance=oracle-pop,loss={k:excess(v) for k,v in plans.items()},
                rounds=[dict(v=v,scored=c,error=excess(v)) for v,c in rounds],
                greedy=6*len(g),static=121)
    require(min(bill['loss'].values())>=-1.e-9 and bill['variance']>=-1.e-9,'projection')
    return plans,bill


def random_plan(z,labels):
    r = np.random.default_rng(940011+len(z))
    idx = np.vstack([r.integers(1,121,size=(2048,3))+law*120 for law in range(2)])
    compatible = (z==labels[:,None]).astype(int)
    hits = compatible[:,idx].sum(2)
    cost = np.square(3-hits).sum(0)
    i = int(cost.argmin())
    return INDEX[idx[i]].tolist()*2,dict(tries=len(idx),errors=int(cost[i]),index=i)


def fit(x,y):
    check(x,y)
    z = votes(x)
    labels = np.array(y)^y[0]
    m,c,t = posterior(z,labels)
    random,r = random_plan(z,labels)
    static = int(INDEX[((z[:,:121]!=labels[:,None]).sum(0)).argmin()])
    plans,p = projection(m,c,INDEX[t['best']].tolist()*2,random,[static]*6)
    rules = {name:[decode(a) for a in v] for name,v in plans.items()}
    rules['base'] = [['Plain',[]]]*6
    return rules,dict(prior=t,marginal=m.tolist(),projection=p,random=r)
