"""Interrogate unobserved connections. Uses the device only via measure.
No source fault tables. A mutation is eligible only if it has no past witness.
"""
from collections import deque
from random import Random
import numpy as np
from .chamber import PLAIN,ALL,learner,senses,localize,say,responses,grade,choose
from .pressure_live import proposals

def variants(model,X):
    G,i,(g,y)=model
    if i<0:return
    covered=set()
    for row in senses(G[i],np.array(X)):
        s=0
        for e in row:
            covered.add((s,e))
            s=g[s][e]
    for s,row in enumerate(g):
        for e,q in enumerate(row):
            if (s,e) in covered:continue
            for r in range(len(g)):
                if r!=q:
                    h=list(g)
                    h[s]=row[:e]+(r,)+row[e+1:]
                    yield (G,i,(tuple(h),y))

def exhaustive_word():
    # Euler cycle on length-two suffixes. All length-three words occur.
    free={(i,j):[0,1,2] for i in range(3) for j in range(3)}
    def extend(i,j):
        while free[i,j]:
            k=free[i,j].pop()
            yield from extend(j,k)
            yield k
    return [0,0]+list(extend(0,0))[::-1]

def shortest(f,h):
    # Separating continuation from current candidate states.
    g,y=f
    t,v=h
    seen={(0,0)}
    todo=deque([(0,0,[])])
    while todo:
        a,b,p=todo.popleft()
        for i in range(3):
            u,w=g[a][i],t[b][i]
            if y[u]!=v[w]:return p+[i]
            if (u,w) not in seen:
                seen.add((u,w))
                todo.append((u,w,p+[i]))
    return []

def generate(panel,offers,seed,q):
    # Multiple ambiguous explanations can need the same physical experiment.
    r=Random(seed*233+q)
    prefixes=set()
    programs={}
    comparisons=0
    for G,i,x in panel:
        if i<0:continue
        a,b=G[i]
        quiet=b&-b
        if (quiet&a)==a:continue
        s=(quiet,ALL,0)
        if (G,i) in programs:
            p=shortest(programs[G,i],x)
            comparisons+=1
            if p:prefixes.add(tuple(s[e] for e in p))
        else:
            programs[G,i]=x
            prefixes.add(tuple(s[e] for e in exhaustive_word()))
    # Include suffixes for every identifiable local input alphabet.
    ordered=list(sorted(prefixes,key=lambda p:(-len(p),p)))
    items=offers.copy()
    for j in range(28):
        if not ordered:break
        p=list(ordered[j%len(ordered)])
        if len(p)>32:continue
        wires,locus=r.choice(list(programs))
        quiet=wires[locus][1]&-wires[locus][1]
        p+=r.choices((quiet,ALL,0),k=32-len(p))
        items[j]=p
    return items,comparisons

def decide(panel,offers,past):
    # Rank by the number of *pairs of graphs* that a single reply
    # separates. Repeated disagreements of the same pair count only once.
    if not panel:return 0,[],0,0
    sample=panel[::max(1,(len(panel)+95)//96)]
    if all(m[1]<0 for m in sample):
        pred=responses([m[0] for m in sample],offers)
    else:
        pred=np.stack([say(m,offers) for m in sample])
    best=(-1,-1)
    for i,row in enumerate(offers):
        if row in past:continue
        _,sizes=np.unique(pred[:,i,:],axis=0,return_counts=True)
        score=len(sample)**2-int(sizes@sizes)
        if score>best[0]:best=(score,i)
    v,i=best
    if i<0:raise ValueError('duplicate offer set')
    h=pred[:,i,:]
    return i,[h[0].tolist(),h[np.argmax((h!=h[0]).sum(1))].tolist()],v,int(pred.size)

def planned(seed,b,measure,prefix,mutate=True,script=False,blind=None):
    X=prefix.copy()
    Y=list(map(measure,X))
    work=[0]*3
    pool,z,flip=learner(b,X,Y,work)
    live=[(g,-1,PLAIN) for g in pool]
    ev=[]
    for q in range(8):
        offers=proposals(seed,q)
        panel=live
        pairs=0
        if q>=3 and not script and blind is None:
            if mutate:
                panel=list(dict.fromkeys(live+[a for m in live[:64] for a in variants(m,X)]))
            offers,pairs=generate(panel,offers,seed,q)
        if blind is not None:
            i,pred,val,n=blind[q],[],0,0
        elif script:
            if q>=3:
                # Hand-designed open-loop diagnostic covers short words.
                # Unknown neutral switch: cycle through disjoint bit groups.
                g=Random(seed+q*137)
                w=g.sample(range(16),16)
                if q==3:neutral=0x5555
                elif q==4:neutral=0xAAAA
                else:neutral=sum(1<<i for i in w[:8])
                offers[0]=[(neutral,ALL,0)[e] for e in exhaustive_word()]+offers[0][-3:]
            i,pred,val,n=0,[],0,0
        else:i,pred,val,n=decide(panel,offers,X)
        # If all models agree on a previously executed row, never buy it twice.
        x=offers[i]
        X.append(x)
        Y.append(measure(x))
        z=grade(Y,b,X,flip)
        tried=[0]*3
        if q<3:
            p=responses(pool,[x])[:,0]
            pool=[g for g,k in zip(pool,(p==z[-1]).all(1)) if k]
            survivors=[(g,-1,PLAIN) for g in pool]
        else:survivors=[m for m in panel if np.array_equal(say(m,[x])[0],z[-1])]
        kept=len(survivors)
        if not kept and q>=3:
            survivors,tried=localize(pool,X,z,budget=50000*(q-2)-sum(t[7][2] for t in ev))
        ev.append([i,len(live),len(panel)-len(live),0,val,n,kept,tried,len(survivors),pred,pairs])
        live=survivors
    live.sort(key=lambda m:len(m[2][0]))
    return (live[0] if live else ((),-1,PLAIN)),X,Y,ev,work
