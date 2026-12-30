"""Separate gauge verifier. Compute the reachable output automaton and
its minimal state count. Compare an arbitrary synthesized model by product BFS.
"""
from collections import deque
from functools import lru_cache
from itertools import product
import numpy as np
from .graph import check

@lru_cache(maxsize=512)
def representatives(signals):
    # The common 16-bit alphabet can be quotiented by the events of all
    # components of both machines. Keep one actual command per event tuple.
    w=np.arange(65536,dtype=np.int64)
    tag=w*0
    for a,b in signals:
        check(a&b)
        tag=3*tag+np.where((w&a)==a,1,2*((w&b)==0))
    return tuple(int(w[j]) for j in np.unique(tag,return_index=True)[1])

def event(pair,w):
    a,b=pair
    return 2 if not w&b else 1 if w&a==a else 0

def real_step(G,fault,kind,state,w):
    # States 0 idle, 1 pressurized, 2 exhausted. For confirmation,
    # 3 holds the first pulse. For retry, 3 holds a refused pulse
    # and 4 waits for a new attempt.
    next_=[]
    for i,(p,s) in enumerate(zip(G,state)):
        e=event(p,w)
        if i!=fault or kind not in ('confirm','retry'):
            q=(s,1,0)[e]
        elif kind=='confirm':
            q=((0,1,0),(1,1,2),(2,3,2),(2,1,2))[s][e]
        else:
            q=((0,1,0),(1,1,2),(2,3,2),(4,3,4),(4,1,4))[s][e]
        next_.append(q)
    return tuple(next_),next_.count(1)

def guess_step(m,state,w):
    G,j,(g,b)=m
    result=[]
    y=0
    for i,(p,s) in enumerate(zip(G,state)):
        e=event(p,w)
        t=g[s][e] if i==j else (s,1,0)[e]
        result.append(t)
        y+=b[t] if i==j else t
    return tuple(result),y

def minimal(G,fault,kind):
    # Donor is a single passthrough switch and consumes no memory.
    reps=representatives(tuple(G))
    start=(0,)*len(G)
    ids={start:0}
    pending=deque([start])
    transitions=[]
    while pending:
        s=pending.popleft()
        tr=[]
        for w in reps:
            t,y=real_step(G,fault,kind,s,w)
            if t not in ids:
                ids[t]=len(ids)
                pending.append(t)
            tr.append((ids[t],y))
        transitions.append(tr)
    colors=[0]*len(ids)
    while True:
        classes={}
        new=[]
        for tr in transitions:
            key=tuple((colors[q],y) for q,y in tr)
            new.append(classes.setdefault(key,len(classes)))
        if new==colors:return len(ids),len(classes)
        colors=new

def counter(G,fault,kind,m,head,donor):
    reps=representatives(tuple(sorted(set(G+list(m[0])+list(donor)))))
    start=(tuple(0 for _ in G),tuple(0 for _ in m[0]))
    known={start}
    todo=deque([(start,[])])
    while todo:
        (a,b),prefix=todo.popleft()
        for w in reps:
            u,i=real_step(G,fault,kind,a,w)
            v,j=guess_step(m,b,w)
            z=int(bool(donor[0][0]&w))
            ref=len(G)+1-i-z if kind=='reverse' else i+z
            if head[j+z]!=ref:return prefix+[w]
            if (u,v) not in known:
                known.add((u,v))
                todo.append(((u,v),prefix+[w]))
    return None
