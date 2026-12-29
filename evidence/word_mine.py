"""Acquire state machines by comparing futures of action histories.
Only run() is visible during discovery. Never inspect device internals.
"""
from itertools import product,permutations
from random import Random
import numpy as np


def canonical(table,perm=range(4)):
    ids={0:0}
    queue=[0]
    rows=[]
    for s in queue:
        row=[]
        for a in perm:
            t=table[s][a]
            if t not in ids:
                ids[t]=len(queue)
                queue.append(t)
            row.append(ids[t])
        rows.append(tuple(row))
    return tuple(rows)


def explore(run,seed):
    """Reset experiments determine which prefixes have identical probe
    continuations. Expand signatures on failure. Reject unconfirmed machines.
    """
    cache={}
    def ask(w):
        if w not in cache:cache[w]=run(w)
        return cache[w][-1]
    r=Random(seed)
    held=[tuple(r.randrange(4) for _ in range(10)) for _ in range(16)]
    def induce(d):
        tails=[w for i in range(d+1) for w in product(range(4),repeat=i)]
        signatures={}
        access=[]
        def identify(p):
            sig=tuple(ask(p+t) for t in tails)
            if sig not in signatures:
                signatures[sig]=len(access)
                access.append(p)
            return signatures[sig]
        identify(())
        table=[]
        for u in access:
            table.append(tuple(identify(u+(a,)) for a in range(4)))
            if len(access)>10:return None
        labels=[ask(w) for w in access]
        for w in held:ask(w)
        for w,obs in cache.items():
            s=0
            for j,a in enumerate(w):
                s=table[s][a]
                if labels[s]!=obs[j+1]:return None
        return tuple(table)
    for d in range(3):
        t=induce(d)
        if t is not None:break
    return t,dict(depth=d,actions=sum(map(len,cache)),resets=len(cache),accepted=t is not None)


def memory(worlds,seed):
    bank=set()
    records=[]
    for i,run in enumerate(worlds):
        t,log=explore(run,seed+i)
        if t:
            for order in permutations(range(4)):
                bank.add(canonical(t,order))
        records.append(dict(**log,retained=len(bank)))
    return sorted(bank),records


def combine(t,u,stop=None):
    """Synchronous execution of two discovered programs. Remove unreachable states."""
    pairs=[(0,0)]
    index={pairs[0]:0}
    table=[]
    for i,j in pairs:
        row=[]
        for p in zip(t[i],u[j] if i!=stop else [j]*4):
            if p not in index:
                index[p]=len(pairs)
                pairs.append(p)
            row.append(index[p])
        table.append(tuple(row))
    return tuple(table)


def library(bank,mode="compose",remember=()):
    """Foundational graph edit. Recombine anonymous transition graphs,
    deduplicate by BFS numbering and keep a one-graph alternative.
    """
    bank=sorted(set(bank))
    if mode=="scramble":
        r=Random(389)
        bank=sorted({canonical([r.sample(row,4) for row in t]) for t in bank})
    seen=set(bank)
    depth=[1]*len(bank)
    graphs=list(bank)
    if mode!="single":
        for i,t in enumerate(bank):
            for u in bank[:i]:
                q=combine(t,u)
                if q not in seen:
                    graphs.append(q)
                    depth.append(2)
                    seen.add(q)
    if mode in ("gate","scramble"):
        # Programmer-supplied context edit, including all possible
        # controlling states and both orders of the two programs.
        for t in bank:
            for u in bank:
                for s in range(len(t)):
                    q=combine(t,u,s)
                    if q not in seen:
                        graphs.append(q)
                        depth.append(3)
                        seen.add(q)
    for t in remember:
        if t not in seen:
            seen.add(t)
            graphs.append(t)
            depth.append(4)
    width=max(map(len,graphs))
    T=np.zeros((len(graphs),width,4),dtype=np.int16)
    for i,g in enumerate(graphs):T[i,:len(g)]=g
    # Put equal initial mass on each available operator class.
    dep=np.array(depth)
    prior=1/np.bincount(dep)[dep]
    return T,prior/prior.sum(),dep,np.array(list(map(len,graphs)))
