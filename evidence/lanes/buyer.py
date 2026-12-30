"""Condition a complete version space and request interventions, without host access."""
from itertools import combinations
from time import process_time
import numpy as np
from lab.graph import check
from work.route import digest,canonical
from . import inverse,equivalence,design,local

BUYERS=('repeat','passive','paired','active')
MASS=6*1680**4


def sha(value):
    return digest(canonical(value))


def normalize(rows):
    zero=[0]*8
    check(len(rows)>0 and rows[0][:2]==[zero,zero])
    reverse=rows[0][2]==[7]*8
    check(reverse or rows[0][2]==zero)
    return [[a,b,[7-v for v in y] if reverse else y] for a,b,y in rows],int(reverse)


def fits(g,observations):
    return bool(np.array_equal(local.predict(g,[q[:2] for q in observations]),
                               [q[2] for q in observations]))


def distribution(candidates,weight):
    groups={}
    for g,w in zip(candidates,weight,strict=True):
        sig=equivalence.signature(g)
        old=groups.setdefault(sig,[g,0])
        old[1]+=w
    ordered=sorted(groups.items(),key=lambda t:-t[1][1])
    return [a for a,b in ordered],[b[0] for a,b in ordered],[b[1] for a,b in ordered]


def intervention(menu,candidates,weight):
    keys,graphs,w=distribution(candidates,weight)
    k=min(8,len(keys))
    probes=menu.copy()
    if k>=2:
        for i,j in combinations(range(k),2):
            probes.append(equivalence.separate(keys[i],keys[j],rich=True))
        rich,distance=design.maximize(keys[:k],w[:k])
        probes.append(rich)
    else:
        distance=0
    # Whole-vector disagreement. All arithmetic stays integer, including
    # the high-mass unchanged atom. Equal outputs share a single bin.
    v=inverse.predict(graphs,probes)
    y=v.reshape(len(w),len(probes),8).copy().view('<u8')[:,:,0]
    total=sum(w)
    values=[]
    for answers in y.T:
        hist={}
        for bit,p in zip(answers.tolist(),w):
            hist[bit]=hist.get(bit,0)+p
        values.append(total**2-sum(p*p for p in hist.values()))
    choice=max(range(len(values)),key=values.__getitem__)
    check(len(keys)==1 or values[choice]>0)
    record=dict(bank=sha(graphs),weights=sha(w),classes=len(w),mass=total,
              options=sha(probes),forecast=digest(v.tobytes()),count=v.shape[0]*v.shape[1],
              gains=values,absolute=distance,pick=choice)
    return probes[choice],record


def buy(buyer,opening,offers,repeat,read):
    tick=process_time()
    paid=[[a,b,read(a,b)] for a,b in opening]
    norm,flip=normalize(paid)
    active=buyer=='active'
    bank=[]
    weights=[]
    initial=None
    if active and not flip:
        bank,initial=inverse.bank(norm)
        weights=initial['weights']
    keep=fits(local.ORIGINAL,norm)
    schedule=design.paired(opening,offers[-1][0])
    log=[]
    for i,q in enumerate(offers):
        if active:
            candidates=bank+([local.ORIGINAL] if keep else [])
            masses=weights+([MASS] if keep else [])
            if candidates:
                order,info=intervention([*q,schedule[i]],candidates,masses)
            else:
                order=q[0]
                info=dict(missing=True,count=0)
        else:
            order={'passive':q[0],'repeat':repeat[i],'paired':schedule[i]}[buyer]
            info=dict(forecast=local.predict(local.ORIGINAL,[order])[0].tolist(),count=1)
        record=dict(prefix=sha(paid),query=order,decision=info)
        seal=sha(record)
        a,b=order
        observed=read(a,b)
        paid.append([a,b,observed])
        normalized=[7-x for x in observed] if flip else observed
        if active and bank:
            mask=np.all(inverse.predict(bank,[order])[:,0]==normalized,axis=1)
            bank=[g for g,u in zip(bank,mask) if u]
            weights=[w for w,u in zip(weights,mask) if u]
        if keep:
            keep=fits(local.ORIGINAL,[[a,b,normalized]])
        log.append(dict(record,seal=seal,after=len(bank),unchanged=keep))
    check(len(paid)==16)
    return paid,dict(log=log,initial=initial,cpu=process_time()-tick),bank,weights
