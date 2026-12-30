"""Conventional inverse for a public transition graph. Does not import the generator."""
from collections import deque
from functools import lru_cache
from random import Random
from hashlib import sha256
import numpy as np
from .graph import check


@lru_cache(None)
def product_indices(n):
    # First edit has four possible keys. The new destination cannot
    # be the predecessor itself. More exclusions depend on the board.
    return np.indices((4*n,n,4*n,4,n),dtype=np.int16).reshape(5,-1)


def candidates(base):
    g=np.array(base['graph'],dtype=np.int16)
    lamps=np.array(base['labels'],dtype=np.int16)
    n=len(g)
    check(6<=n<=8 and g.shape==(n,4))
    flat=g.flatten()
    e,v,z,j,t=product_indices(n)
    ok=((v!=e//4)&(v!=flat[e])&(e//4!=z//4)&(lamps[t]!=lamps[g[v,j]]))
    i,v,k,a,d=(r[ok] for r in (e,v,z,j,t))
    # Two redirected incoming edges, copied row with changed exit.
    expanded=np.empty((len(i),4*(n+1)+1),np.uint8)
    expanded[:,:4*n]=flat
    expanded[:,4*n:4*n+4]=g[v]
    rows=np.arange(len(i))
    expanded[rows,i]=n
    expanded[rows,k]=n
    expanded[rows,4*n+a]=d
    expanded[:,-1]=lamps[v]
    # Two consecutive redirects. The final byte encodes absence of a copy.
    i,v,a,d=np.indices((4*n,n,4,n),dtype=np.int16).reshape(4,-1)
    valid=(v!=i//4)&(v!=flat[i])&(d!=g[v,a])
    i,v,a,d=(r[valid] for r in (i,v,a,d))
    short=np.zeros((len(i),4*(n+1)+1),np.uint8)
    short[:,:4*n]=flat
    rows=np.arange(len(i))
    short[rows,i]=v
    short[rows,4*v+a]=d
    short[:,-1]=4
    return np.vstack([short,expanded])


def screen(base,bank,paid):
    lamps=np.array(base['labels']+[0],np.uint8)
    n=len(lamps)-1
    steps=0
    remaining=np.arange(len(bank))
    for word,ys in paid:
        check(len(word)+1==len(ys))
        if ys[0]!=lamps[0] or not len(remaining):
            remaining=remaining[:0]
            break
        state=np.zeros(len(remaining),np.int16)
        for a,y in zip(word,ys[1:]):
            steps+=len(remaining)
            state=bank[remaining,4*state+a]
            signal=np.where(state<n,lamps[state],bank[remaining,-1])
            keep=(signal==y)
            if not keep.all():
                remaining=remaining[keep]
                state=state[keep]
                if not len(remaining):
                    break
    return bank[remaining],steps


def base_fit(base,paid):
    labels={}
    for word,ys in paid:
        s=0
        for j,y in enumerate(ys):
            if j:
                s=base['graph'][s][word[j-1]]
            if labels.setdefault(s,y)!=y:
                return None
    return [labels.get(j,0) for j in range(len(base['graph']))]


def solve(base,paid,bank,gen):
    # Rectangular padding has no incoming links on shorter machines.
    n=len(base['graph'])
    kept=np.unique(bank[:,:-1],axis=0)
    labels=base_fit(base,paid)
    if labels is not None:
        first=np.array(sum(base['graph'],[])+[0]*4,np.uint8)
        kept=np.vstack([first,kept])
    check(len(kept)>0)
    matrices=kept.reshape(len(kept),n+1,4)
    lens=np.where((kept==n).any(1),n+1,n)
    rows=np.arange(len(matrices))
    counts=np.zeros((len(rows),n+1,4),np.int16)
    for w,ys in paid:
        state=np.zeros(len(rows),np.uint8)
        counts[:,0,ys[0]]+=1
        for a,y in zip(w,ys[1:]):
            state=matrices[rows,state,a]
            counts[rows,state,y]+=1
    check(np.all(counts.max(2).sum(1)==sum(len(y) for w,y in paid)))
    fitted=counts.argmax(2).astype(np.uint8)
    # Streaming estimate of average pairwise agreement. No hidden labels.
    rng=Random(41673091)
    values=np.zeros(len(rows),np.int64)
    for j in range(256):
        state=np.zeros(len(rows),np.uint8)
        for _ in range(9):
            state=matrices[rows,state,rng.randrange(4)]
        pred=fitted[rows,state]
        values+=np.bincount(pred,minlength=4)[pred]
    best=int(values.argmax())
    selected=0 if labels is not None else best
    def graph(i):
        return matrices[i,:lens[i]].tolist()
    info=dict(scripts=gen,consistent=len(bank),survivors=len(rows),
        base=labels is not None,short=int((lens==n).sum()),index=selected,best=best,
        zeros=int((counts.max(2)[selected,:lens[selected]]==0).sum()),
        bank=sha256(kept.tobytes()).hexdigest(),votes=int(values[selected]),
        ranking_steps=int(len(rows)*(256*9+sum(len(w) for w,y in paid))))
    return dict(main=graph(selected),vote=graph(best),first=graph(0)),info,kept


def contains(bank,target):
    padded=np.zeros(bank.shape[1],np.uint8)
    padded[:4*len(target)]=sum(target,[])
    return bool(np.any(np.all(bank==padded,axis=1)))


def split(left,right):
    # Shortest differing observation along any input history.
    q=deque([(0,0,[])])
    visited={(0,0)}
    while q:
        a,b,word=q.popleft()
        if left['labels'][a]!=right['labels'][b]:
            return word
        for i,pair in enumerate(zip(left['graph'][a],right['graph'][b])):
            if pair not in visited:
                visited.add(pair)
                q.append((*pair,word+[i]))
    return None
