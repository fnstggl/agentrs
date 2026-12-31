"""Deterministic public-transcript buyer for the reservation study."""
from random import Random


def distinct(word):
    return list(dict.fromkeys(c for c in word if c))


def plan(x,y):
    if len(x)==2:
        return 'initial',True,list(range(1,11))
    sign=y[0][0]
    answer=[v^sign for v in y[2]]
    if answer[1]:
        return 'double',True,[]
    group=distinct(x[2])
    e=next((i for i in group if not answer[x[2].index(i)]),None)
    if e is None:
        return 'single',False,[]
    basis=group[:group.index(e)]
    if len(x)==3:
        return 'exchange',False,[e]+basis
    failures=[v for v,f in zip(x[3][1:1+len(basis)],y[3][1:1+len(basis)]) if f==sign]
    if len(failures)!=1 or x[3][:len(basis)+1]!=[e]+basis:
        raise ValueError('expected an exchange under this buyer')
    b=failures[0]
    if len(x)==4:
        return 'check',False,[e,b]
    if x[4][:2]!=[e,b]:
        raise ValueError('expected a direct comparison')
    return ('forest' if y[4][1]!=sign else 'single'),False,[]


def buy(x,y):
    n=len(x)
    if n!=len(y) or not 2<=n<32:
        raise ValueError('purchases')
    step,doubled,forced=plan(x,y)
    early,total=(4,10) if doubled else (8,14)
    count,front=[0]*25,[0]*25
    pairs=[[0]*25 for _ in range(25)]
    only=[[0]*25 for _ in range(25)]
    tally=scored=0
    for past in x[2:]:
        chosen=distinct(past)
        k=4 if len(chosen)==10 else 8
        for i,a in enumerate(chosen):
            count[a]+=1
            front[a]+=int(i<k)
            for b in chosen[:i]:
                pairs[a][b]+=1
                pairs[b][a]+=1
                if i<k:
                    only[a][b]+=2
                    only[b][a]+=2
                tally+=1
    rng=Random(923701+n)
    best=None
    rounds=0 if n==2 else 64
    selected=forced[:]
    for j in range(rounds):
        available=[a for a in rng.sample(range(1,25),24) if a not in forced]
        included=set(sorted(available,key=count.__getitem__)[:total-len(forced)])
        ordered=[a for a in available if a in included]
        start=sorted(ordered,key=front.__getitem__)[:max(0,early-len(forced))]
        cand=forced+start+[a for a in ordered if a not in start]
        expense=0
        for i,a in enumerate(cand):
            for b in cand[:i]:
                expense+=pairs[a][b]+(only[a][b] if i<early else 0)
                scored+=1
        if best is None or expense<best:
            best=expense
            selected=cand
    word=([c for c in selected[:4] for _ in range(2)]+selected[4:] if doubled else selected)
    return word,dict(n=n,step=step,forced=forced,candidates=rounds,penalty=best,
                     history_pairs=tally,scored_pairs=scored,actions=16,requests=1,resets=1,
                     tokens=14,fields=14,replies=14)
