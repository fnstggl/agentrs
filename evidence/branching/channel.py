"""Exact expected majority utility under a supplied symmetric label channel.
Inputs restricted to ternary-output D01 components. No solver in deployment.
"""
from functools import lru_cache
from itertools import combinations
from collections import Counter
import numpy as np
from packing import check,partitions,reply,join

def distribution(signal,hit):
    return np.where(np.arange(3)==np.asarray(signal)[...,None],hit,(1-hit)*.5)

def counts(cats):
    return tuple(np.bincount(cats,minlength=3).tolist())

@lru_cache(maxsize=5000)
def histogram(nominal,hit):
    # Distribution of three future vote counts, grouped by nominal category.
    probs={(0,0,0):1.}
    for tag,n in enumerate(nominal):
        row=distribution(tag,hit)
        for _ in range(n):
            nxt=Counter()
            for key,prob in probs.items():
                for j,p in enumerate(row):
                    k=list(key)
                    k[j]+=1
                    nxt[tuple(k)]+=float(p*prob)
            probs=nxt
    return np.array(list(probs)),np.array(list(probs.values()))

@lru_cache(maxsize=32000)
def winners(nominal,prior,hit):
    outcomes,probs=histogram(nominal,hit)
    return np.bincount((outcomes+prior).argmax(1),weights=probs,minlength=3)

def plan(bank,rows,goals,later,offers,fee,hit=.7):
    check(0<=fee<=1 and 1/3<hit<1 and 1<=len(bank)<=6 and goals and rows)
    bill=Counter()
    allwords=[w for w,_ in rows]+list(goals)+list(later)+list(offers)
    ps=[]
    sig=[]
    for p in bank:
        values=[reply(p,w) for w in allwords]
        bill['steps']+=sum(map(len,allwords))
        if values in sig:
            bill['duplicate']+=1
            continue
        sig.append(values)
        ps.append(p)
    f=np.array(sig)
    r=len(rows)
    labels=np.array([y for w,y in rows],dtype=int)
    check(labels.min()>=0 and labels.max()<=2)
    nq=len(goals)
    past=(f[:,:r]==labels).sum(1)
    # Compatibility weights, not calibrated posteriors after adaptive search.
    prior=(2*hit/(1-hit))**(past-past.max()).astype(float)
    prior/=prior.sum()
    start=r+nq
    ask=start+len(later)
    q=f[:,r:start]
    future=f[:,start:ask]
    options=[]
    for t,w in enumerate([None,*offers]):
        mat=np.ones((len(ps),1)) if not t else distribution(f[:,ask+t-1],hit)
        options.append(dict(w=w,branches=[dict(y=None if not t else y,
            mass=float(p.sum()),posterior=(p/p.sum()).tolist(),value=-1.)
            for y,p in enumerate((prior[:,None]*mat).T)]))
    @lru_cache(maxsize=None)
    def leaf(mask):
        # Base row is stop. The other three rows add a single paid vote.
        inside=np.frombuffer(mask,dtype=np.uint8).astype(bool)
        fixed=np.bincount(labels[inside[:r]],minlength=3)
        votes=np.vstack((fixed,fixed+np.eye(3,dtype=int)))
        early=np.eye(3)[votes.argmax(1)]
        rates=np.zeros((4,len(ps)))
        for j in range(len(ps)):
            positions=inside[r:start]
            if not np.any(positions):continue
            goal=distribution(q[j,positions],hit).sum(0)
            nominal=counts(future[j,inside[start:ask]])
            late=np.stack([winners(nominal,tuple(x.tolist()),hit) for x in votes])
            rates[:,j]=(early+late)@goal/(2*nq)
        return rates
    for d in (1,2):
        for group in combinations(range(len(ps)),d):
            programs=[ps[i] for i in group]
            try:join(programs,{})
            except ValueError:
                bill['overflow']+=1
                continue
            fields=list(zip(*(sig[i] for i in group)))
            classes=sorted(set(fields))
            indices=np.array([classes.index(t) for t in fields])
            splits=np.array(list(partitions(len(classes))))
            bill['partitions']+=len(splits)
            slots=splits[:,indices]
            values=np.zeros((len(slots),4,len(ps)))
            changes=np.zeros((len(slots),len(offers),3,len(ps)))
            for slot in range(3):
                masks=slots==slot
                # Pool equal subproblems across assignments.
                v=np.stack([leaf(m.tobytes()) for m in masks])
                values[:,0]+=v[:,0]
                changes+=masks[:,ask:,None,None]*(v[:,None,1:]-v[:,None,:1])
            for t,option in enumerate(options):
                for b in option['branches']:
                    score=values[:,0]
                    if t:score=score+changes[:,t-1,b['y']]
                    u=score@np.array(b['posterior'])
                    j=int(u.argmax())
                    if float(u[j])>b['value']+1.e-12:
                        b.update(value=float(u[j]),fields=group,
                                 mapping=list(zip(classes,splits[j].tolist())))
    bill['distinct_masks']=leaf.cache_info().misses
    for t,o in enumerate(options):
        for b in o['branches']:
            check(b['value']>=0)
            b['lock']=join([ps[j] for j in b['fields']],dict(b['mapping']))
        o['score']=sum(b['mass']*b['value'] for b in o['branches'])
        o['net']=o['score']-fee*(t!=0)
    return dict(options=options,choice=max(range(len(options)),key=lambda k:options[k]['net']),
                bill=dict(bill),prior=prior.tolist())
