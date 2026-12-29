"""Identify a finite model, then extend the model's description language
when no topological rewrite works. No device imports or family information.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import product, permutations
from random import Random
import numpy as np
from grow_model import access,codes,normalize,encode,rules,rewrite


def acquire(run,seed):
    # Observation table refined by witnesses. A test that separated one
    # false merge becomes part of every state's signature.
    rng=Random(seed)
    cache={}
    moves=0
    def query(w):
        nonlocal moves
        if w not in cache:
            reply=run(w)
            moves+=len(w)
            for i,lamp in enumerate(reply):
                cache[w[:i]]=lamp
        return cache[w]

    suffixes=[()]
    # Grow the held-out challenge pool without seeing the answers.
    probes=[tuple(rng.choices(range(4),k=10)) for _ in range(12)]
    for iteration in range(12):
        reps=[]
        signatures={}
        def identify(w):
            s=tuple(query(w+t) for t in suffixes)
            if s not in signatures:
                signatures[s]=len(reps)
                reps.append(w)
            return signatures[s]
        identify(())
        T=[]
        for w in reps:
            T.append(tuple(identify(w+(a,)) for a in range(4)))
            if len(reps)>10:return None,moves
        def walk(w):
            i=0
            for a in w:i=T[i][a]
            return i
        for w in probes:query(w)
        violation=next((w for w,y in list(cache.items()) if query(reps[walk(w)])!=y),None)
        if violation is None and access(T) is None:
            # If a representation fails, check the equivalence of the
            # merged successors on further continuations before giving up.
            for s in product(range(4),repeat=2):
                for i,w in enumerate(reps):
                    for a,t in enumerate(T[i]):
                        if query(w+(a,)+s)!=query(reps[t]+s):
                            violation=w+(a,)+s
                            break
                    if violation:break
                if violation:break
        if violation is None:
            return (tuple(T),tuple(query(w) for w in reps)),moves
        # Locate a misidentified successor. The full suffix witnesses its
        # distinction even if the first differing output was many moves later.
        w=violation
        for j in range(1,len(w)+1):
            if query(reps[walk(w[:j])]+w[j:])!=query(w):
                assert w[j:] and w[j:] not in suffixes
                suffixes.append(w[j:])
                break
    return None,moves


@lru_cache(None)
def induce(T,lamps):
    res=access(T)
    if not res:return None
    alpha,n,paths=res
    k=len(alpha)
    if k>3:return None
    obs=tuple(p for p in product(range(3),range(4))
              if normalize(encode(x,n,p) for x in paths)==normalize(lamps))
    if not obs:return None
    actions=[]
    for j in range(4):
        expected=[paths[row[j]] for row in T]
        direct=[]
        repaired=[]
        for p in rules(k,n):
            phi={}
            for x,y in zip(paths,expected):
                u=rewrite(x,k,n,p)
                if len(u)!=len(y) or any(phi.setdefault(a,b)!=b for a,b in zip(u,y)):
                    break
            else:
                f=tuple(phi.get(i,i) for i in range(k))
                if all(a==b for a,b in phi.items()):direct.append((p,f))
                elif len(phi)==k:repaired.append((p,f))
        expr=tuple(direct or repaired)
        if not expr:return None
        # Group exchangeable operations by whether they introduce, consume
        # or preserve state length. No command identity survives compilation.
        role=sum(len(v)-len(x) for x,v in zip(paths,expected))
        actions.append((role,expr))
    return (k,n,tuple(sorted(actions)),obs)


def practice(runs,seed):
    h=set()
    records=[]
    for i,f in enumerate(runs):
        t,cost=acquire(f,seed+11*i)
        fit=induce(*t) if t else None
        if fit:h.add(fit)
        records.append((cost,fit is not None))
    return tuple(sorted(h)),records


def mix(history,link=True,repair=True):
    bins=defaultdict(list)
    for k,n,acts,obs in history:
        if not repair and any(any(j!=v for j,v in enumerate(a[1])) for _,ex in acts for a in ex):
            continue
        bins[k,n,tuple(r for r,e in acts)].append((acts,obs))
    out=set()
    for (k,n,roles),examples in bins.items():
        if not link:
            out.update((k,a,o) for a,o in examples)
            continue
        options=[]
        for r in sorted(set(roles)):
            options.append(sorted({tuple(x for x in a if x[0]==r) for a,o in examples}))
        for groups in product(*options):
            for obs in set(o for a,o in examples):
                out.add((k,sum(groups,()),obs))
    return tuple(sorted(out))


@lru_cache(None)
def extend(k,n,act):
    paths=codes(k,n)
    idx={x:i for i,x in enumerate(paths)}
    return sorted({tuple(idx[tuple(f[a] for a in rewrite(x,k,n,p))] for x in paths) for p,f in act})


@lru_cache(12)
def compile_list(forms,depths=(2,3,4,5)):
    blocks=[]
    for n in depths:
        models=set()
        for k,act,obs in forms:
            options=[extend(k,n,a) for r,a in act]
            outputs={normalize(encode(w,n,p) for w in codes(k,n)) for p in obs}
            for cols in product(*options):
                for perm in permutations(cols):
                    for y in outputs:models.add((perm,y))
        if models:blocks.append(sorted(models))
    if not blocks:return None
    width=max(len(y) for b in blocks for _,y in b)
    N=sum(map(len,blocks))
    g=np.zeros((N,width,4),np.int16)
    color=np.zeros((N,width),np.int8)
    pri=np.zeros(N)
    size=np.zeros(N,int)
    i=0
    for b in blocks:
        for cols,y in b:
            size[i]=n=len(y)
            g[i,:n]=np.asarray(cols).T
            color[i,:n]=y
            pri[i]=1/len(b)
            i+=1
    return g,color,size,pri/pri.sum()
